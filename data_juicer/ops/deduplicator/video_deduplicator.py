import hashlib
from collections import Counter
from io import BytesIO

from data_juicer.utils.constant import Fields, HashKeys
from data_juicer.utils.mm_utils import av, close_video, load_video

from ..base_op import OPERATORS, Deduplicator
from ..op_fusion import LOADED_VIDEOS
from .document_deduplicator import DocumentDeduplicator
from .image_deduplicator import _load_media_slots, _media_hash_dispatch

OP_NAME = "video_deduplicator"


def _hash_videos(sample, context, op, loader):
    def open_video(source):
        return av.open(BytesIO(source)) if isinstance(source, bytes) else loader(source)

    with _load_media_slots(sample, context, sample[op.video_key], op.video_bytes_key, open_video, close_video) as (
        slots,
        videos,
    ):
        hashes = {}
        for key, video in videos.items():
            if context and key in sample[Fields.context]:
                # An upstream operator may have consumed the container.
                video.seek(0)
            digest = hashlib.md5()
            try:
                for packet in video.demux():
                    if packet.stream.type == "video":
                        digest.update(bytes(packet))
            finally:
                if context:
                    video.seek(0)
            hashes[key] = digest.hexdigest()

        # Separate video boundaries without changing the single-video digest.
        return ":".join(hashes[key] for key in slots)


@OPERATORS.register_module(OP_NAME)
@LOADED_VIDEOS.register_module(OP_NAME)
class VideoDeduplicator(Deduplicator):
    """Deduplicates samples at the document level using exact matching of videos.

    This operator computes a hash for each video in the sample and uses it to identify and
    remove duplicate documents. If `consider_text` is set to True, it also considers the
    text hash alongside the video hash for deduplication. The video hash is computed by
    hashing all video streams in each container and joining the per-video digests in
    slot order, preserving repeated videos. The operator
    supports sampling and tracing of duplicate pairs when the `show_num` parameter is
    greater than 0. Important fields used for caching include 'videohash' and optionally
    'hash' if text is considered."""

    def __init__(self, consider_text: bool = False, *args, **kwargs):
        """
        Initialization.

        :param consider_text: whether to consider text hash together with video
            hash when applying deduplication.
        :param video_bytes_key: optional column of per-slot video bytes (default: "video_bytes").
        :param args: extra args
        :param kwargs: extra args
        """
        super().__init__(*args, **kwargs)
        self.compute_hash = _media_hash_dispatch(self, self.video_key)
        self.video_bytes_key = kwargs.get("video_bytes_key", "video_bytes")
        self.consider_text = consider_text
        self.text_dedup_op = None
        if self.consider_text:
            self.text_dedup_op = DocumentDeduplicator(**kwargs)

    def compute_hash(self, sample, context=False):
        # get hash of text first
        if self.consider_text:
            sample = self.text_dedup_op.compute_hash(sample)
        # check if it's computed already
        if HashKeys.videohash in sample:
            return sample

        # there is no video in this sample
        sample[HashKeys.videohash] = ""
        if self.video_key not in sample or not sample[self.video_key]:
            return sample

        sample[HashKeys.videohash] = _hash_videos(sample, context, self, load_video)
        return sample

    def process(self, dataset, show_num=0):
        """
        For doc-level, dataset --> dataset.

        :param dataset: input dataset
        :param show_num: number of traced samples used when tracer is
            open.
        :return: deduplicated dataset and the sampled duplicate pairs.
        """
        # no need to deduplicate because too few samples
        if len(dataset) <= 1:
            return dataset, {}

        # read the hash columns once: iterating dataset[column] decodes it
        # row by row
        if self.consider_text:
            sample_hashes = list(zip(dataset[HashKeys.videohash][:], dataset[HashKeys.hash][:]))
        else:
            sample_hashes = dataset[HashKeys.videohash][:]

        dup_hashes = None
        if show_num > 0:
            # Rank trace groups by frequency without retaining every row ID.
            # most_common preserves first-seen order for equal counts.
            counts = Counter(hash_val for hash_val in sample_hashes if hash_val)
            dup_hashes = {hash_val for hash_val, count in counts.most_common(show_num) if count > 1}

        # keep the first sample of each hash, and every sample without one;
        # the kept indices are computed from the hash columns alone, so the
        # other columns are never decoded
        hashes = set()
        dup_pairs = {hash_v: [] for hash_v in dup_hashes} if dup_hashes else {}
        keep = []
        for idx, hash in enumerate(sample_hashes):
            if not hash:
                keep.append(idx)
                continue
            if show_num > 0 and hash in dup_hashes and len(dup_pairs[hash]) < 2:
                # tracer is open and not enough duplicate sample pairs
                dup_pairs[hash].append(dataset[idx])
            if hash not in hashes:
                hashes.add(hash)
                keep.append(idx)
        dataset = dataset.select(keep)
        return dataset, dup_pairs
