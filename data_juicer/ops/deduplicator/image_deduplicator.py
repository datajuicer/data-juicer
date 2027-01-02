from collections import Counter
from contextlib import ExitStack, closing, contextmanager
from functools import wraps

import numpy as np

from data_juicer.utils.constant import Fields, HashKeys
from data_juicer.utils.lazy_loader import LazyLoader
from data_juicer.utils.mm_utils import load_image, load_mm_bytes_from_sample

from ..base_op import OPERATORS, Deduplicator
from ..op_fusion import LOADED_IMAGES
from .document_deduplicator import DocumentDeduplicator

imgdedup_methods = LazyLoader("imagededup.methods")

OP_NAME = "image_deduplicator"

HASH_METHOD = {"phash", "dhash", "whash", "ahash"}


def get_hash_method(method_name):
    mapping = {
        "phash": imgdedup_methods.PHash,
        "dhash": imgdedup_methods.DHash,
        "whash": imgdedup_methods.WHash,
        "ahash": imgdedup_methods.AHash,
    }

    return mapping[method_name]


def _media_hash_dispatch(op, media_key):
    mapped = op.compute_hash

    @wraps(mapped)
    def compute_hash(sample, *args, **kwargs):
        # The generic single-map wrapper treats equal-length list columns as
        # a batch. A media-only row has flat slots, a batch has nested slots.
        paths = sample.get(media_key) if isinstance(sample, dict) else None
        if (
            isinstance(paths, list)
            and (not paths or isinstance(paths[0], (str, bytes)))
            and all(isinstance(value, list) and len(value) == len(paths) for value in sample.values())
        ):
            return op._compute_hash(sample.copy(), *args, **kwargs)
        return mapped(sample, *args, **kwargs)

    return compute_hash


def _media_sources(sample, paths, bytes_key):
    for index, path in enumerate(paths):
        payload = load_mm_bytes_from_sample(sample, index, bytes_key)
        # A path can be a placeholder shared by unrelated byte payloads.
        if payload is None:
            yield path, path
        else:
            yield (bytes_key, payload), payload


@contextmanager
def _load_media_slots(sample, context, paths, bytes_key, load, close):
    """Preserve slot order while loading each distinct source once."""
    cache = sample.setdefault(Fields.context, {}) if context else {}
    slots = []
    media = {}
    with ExitStack() as cleanup:
        for key, source in _media_sources(sample, paths, bytes_key):
            slots.append(key)
            if key in media:
                continue
            item = cache.get(key)
            if item is None:
                item = load(source)
                cleanup.callback(close, item)
            media[key] = item

        yield slots, media
        # Transfer ownership only after hashing succeeds. A failed load or
        # hash must release new handles without closing borrowed ones.
        if context:
            cache.update(media)
            cleanup.pop_all()


def _encode_image(hasher, image):
    # Avoid full-resolution NumPy copies when the encoder downsizes.
    # Use imagededup's own RGB resize and leave grayscale conversion to it.
    size = getattr(hasher, "target_size", None)
    if size and image.width * image.height > size[0] * size[1]:
        from imagededup.utils.image_utils import preprocess_image

        return hasher.encode_image(image_array=preprocess_image(image, target_size=size))
    return hasher.encode_image(image_array=np.asarray(image))


def _hash_uncached_images(sample, op, loader):
    """Keep only the digests, releasing each decoded image before the next load."""
    hashes = {}
    slots = []

    def unique_images():
        for key, source in _media_sources(sample, sample[op.image_key], op.image_bytes_key):
            slots.append(key)
            if key not in hashes:
                hashes[key] = None
                yield key, loader(source)

    images = unique_images()
    try:
        for key, image in images:
            with closing(image):
                hashes[key] = _encode_image(op.hasher, image)
    except Exception:
        # Previously all loads preceded encoding. A later load error
        # still takes precedence over an earlier encoding failure.
        for _, image in images:
            image.close()
        raise
    return "".join(hashes[key] for key in slots)


def _hash_images(sample, context, op, loader):
    if not context:
        return _hash_uncached_images(sample, op, loader)

    with _load_media_slots(
        sample, context, sample[op.image_key], op.image_bytes_key, loader, lambda img: img.close()
    ) as (slots, images):
        hashes = {key: op.hasher.encode_image(image_array=np.array(image)) for key, image in images.items()}
        # Each image digest has a fixed width of 16 hex characters.
        return "".join(hashes[key] for key in slots)


@OPERATORS.register_module(OP_NAME)
@LOADED_IMAGES.register_module(OP_NAME)
class ImageDeduplicator(Deduplicator):
    """Deduplicates samples at the document level by exact matching of images.

    This operator compares images across documents to identify and remove duplicates.
    - It uses a specified hash method (default is 'phash') to compute image hashes.
    - If `consider_text` is set, it also considers text content for deduplication,
    using a text deduplicator in conjunction with the image hashes.
    - The key metric, `imagehash`, is computed for each sample. If `consider_text`
    is enabled, an additional `hash` field is used.
    - Duplicates are identified by comparing these hash values. Samples with
    identical hashes are considered duplicates. Image order and repetitions are significant.
    - When `show_num` is greater than 0, the operator also returns a subset of
    duplicate pairs for tracing purposes.
    - The operator caches the `imagehash` and, if applicable, the `hash` fields."""

    def __init__(self, method: str = "phash", consider_text: bool = False, *args, **kwargs):
        """
        Initialization method.

        :param method: hash method for image
        :param consider_text: whether to consider text hash together with image
            hash when applying deduplication.
        :param args: extra args
        :param kwargs: extra args
        """
        super().__init__(*args, **kwargs)
        if method not in HASH_METHOD:
            raise ValueError(f"Keep strategy [{method}] is not supported. " f"Can only be one of {HASH_METHOD}.")
        self.hasher = get_hash_method(method)()
        self.compute_hash = _media_hash_dispatch(self, self.image_key)
        self.consider_text = consider_text
        self.text_dedup_op = None
        if self.consider_text:
            self.text_dedup_op = DocumentDeduplicator(**kwargs)

    def compute_hash(self, sample, context=False):
        # get hash of text first
        if self.consider_text:
            sample = self.text_dedup_op.compute_hash(sample)
        # check if it's computed already
        if HashKeys.imagehash in sample:
            return sample

        # there is no image in this sample
        sample[HashKeys.imagehash] = ""
        if self.image_key not in sample or not sample[self.image_key]:
            return sample

        sample[HashKeys.imagehash] = _hash_images(sample, context, self, load_image)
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
            sample_hashes = list(zip(dataset[HashKeys.imagehash][:], dataset[HashKeys.hash][:]))
        else:
            sample_hashes = dataset[HashKeys.imagehash][:]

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
