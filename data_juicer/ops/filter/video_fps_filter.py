import math
import sys

from data_juicer.utils.constant import Fields, StatsKeys
from data_juicer.utils.video_utils import create_video_reader

from ..base_op import OPERATORS, Filter


@OPERATORS.register_module("video_fps_filter")
class VideoFpsFilter(Filter):
    """Filter samples by each video's reported average frame rate.

    Read stream metadata without decoding frames. Store frame rates in frames per
    second in the sample's ``video_fps`` statistics, in video input order. The
    ``any`` strategy keeps a sample if at least one video matches and ``all``
    requires every video to match. Unknown or zero rates do not match. Samples
    without videos pass through. For variable-frame-rate video, this filter uses
    the reported stream average, not the instantaneous frame cadence.
    """

    def __init__(
        self,
        min_fps: float = 0.0,
        max_fps: float = sys.maxsize,
        any_or_all: str = "any",
        video_backend: str = "ffmpeg",
        *args,
        **kwargs,
    ):
        """
        :param min_fps: Minimum frame rate to keep, in frames per second.
        :param max_fps: Maximum frame rate to keep, in frames per second.
        :param any_or_all: Require any or all videos in the sample to match.
        :param video_backend: Video metadata backend, either ``ffmpeg`` or ``av``.
        :param args: Extra positional arguments.
        :param kwargs: Extra keyword arguments.
        """
        super().__init__(*args, **kwargs)
        if not (0 <= min_fps <= max_fps and math.isfinite(max_fps)):
            raise ValueError("Expected finite bounds with 0 <= min_fps <= max_fps")
        if any_or_all not in ("any", "all"):
            raise ValueError("any_or_all must be 'any' or 'all'")
        if video_backend not in ("ffmpeg", "av"):
            raise ValueError("video_backend must be 'ffmpeg' or 'av'")
        self.min_fps = min_fps
        self.max_fps = max_fps
        self.match = any if any_or_all == "any" else all
        self.video_backend = video_backend

    def compute_stats_single(self, sample, context=False):
        stats = sample[Fields.stats]
        if stats.get(StatsKeys.video_fps) is not None:
            return sample

        video_keys = sample.get(self.video_key) or []
        rates = {}
        for video_key in dict.fromkeys(video_keys):
            with create_video_reader(video_key, backend=self.video_backend) as reader:
                fps = reader.metadata.fps
                rates[video_key] = fps if math.isfinite(fps) and fps > 0 else 0.0
        stats[StatsKeys.video_fps] = [rates[key] for key in video_keys]
        return sample

    def process_single(self, sample):
        rates = sample[Fields.stats][StatsKeys.video_fps]
        if len(rates) == 0:
            return True
        return self.match(
            rate is not None
            and math.isfinite(rate)
            and rate > 0
            and self.get_keep_boolean(rate, self.min_fps, self.max_fps)
            for rate in rates
        )
