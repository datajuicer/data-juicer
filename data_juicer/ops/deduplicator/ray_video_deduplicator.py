from data_juicer.utils.mm_utils import load_video

from ..base_op import OPERATORS
from ..op_fusion import LOADED_VIDEOS
from .ray_basic_deduplicator import RayBasicDeduplicator
from .video_deduplicator import _hash_videos

OP_NAME = "ray_video_deduplicator"


@OPERATORS.register_module(OP_NAME)
@LOADED_VIDEOS.register_module(OP_NAME)
class RayVideoDeduplicator(RayBasicDeduplicator):
    """Deduplicates samples at document-level using exact matching of videos in Ray distributed mode.

    This operator computes the MD5 hash of video streams in each sample and compares them to
    identify duplicates. It uses Ray distributed mode for parallel processing. The hash is
    computed by demuxing the video streams and updating the MD5 hash with each video packet.
    Per-video digests are joined in slot order, preserving repeated videos.
    If a sample does not contain a valid video, it is always kept. The
    operator supports 'ray_actor' or 'redis' backends for deduplication."""

    def __init__(self, backend: str = "ray_actor", redis_address: str = "redis://localhost:6379", *args, **kwargs):
        """
        Initialization.
        :param backend: the backend for dedup, either 'ray_actor' or 'redis'
        :param redis_address: the address of redis server
        :param video_bytes_key: optional column of per-slot video bytes (default: "video_bytes").
        :param args: extra args
        :param kwargs: extra args
        """
        # Keep batched backend calls without bundling 1,000 rows of inline media.
        kwargs.setdefault("batch_size", 64)
        super().__init__(backend=backend, redis_address=redis_address, *args, **kwargs)
        self.video_bytes_key = kwargs.get("video_bytes_key", "video_bytes")

    def calculate_hash(self, sample, context=False):
        # a sample without videos is never a duplicate, as in video_deduplicator
        if self.video_key not in sample or not sample[self.video_key]:
            return None

        return _hash_videos(sample, context, self, load_video)
