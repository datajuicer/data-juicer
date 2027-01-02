from contextlib import nullcontext
import sys
from typing import Optional

import numpy as np

from data_juicer.utils.constant import Fields, StatsKeys
from data_juicer.utils.video_utils import create_video_reader

from ..base_op import OPERATORS, Filter

OP_NAME = "video_duration_filter"


@OPERATORS.register_module(OP_NAME)
class VideoDurationFilter(Filter):
    """Keep data samples whose videos' durations are within a specified range.

    This operator filters data samples based on the duration of their associated videos. It
    keeps samples where the video durations fall within a specified minimum and maximum
    range. The filtering strategy can be set to 'any' or 'all':
    - 'any': Keep the sample if any of its videos meet the duration criteria.
    - 'all': Keep the sample only if all of its videos meet the duration criteria.
    The video durations are computed and stored in the 'video_duration' field of the
    sample's stats. If no videos are present, an empty array is stored."""

    def __init__(
        self,
        min_duration: float = 0,
        max_duration: float = sys.maxsize,
        any_or_all: str = "any",
        video_backend: str = "ffmpeg",
        *args,
        s3_endpoint_url: Optional[str] = None,
        **kwargs,
    ):
        """
        Initialization method.

        :param min_duration: The min video duration to keep samples in seconds.
            It's 0 by default.
        :param max_duration: The max video duration to keep samples in seconds.
            It's sys.maxsize by default.
        :param any_or_all: keep this sample with 'any' or 'all' strategy of
            all videos. 'any': keep this sample if any videos meet the
            condition. 'all': keep this sample only if all videos meet the
            condition.
        :param video_backend: video backend, can be `ffmpeg`, `av`.
        :param s3_endpoint_url: Optional endpoint for S3 video inputs with the `av` backend.
        :param args: extra args
        :param kwargs: extra args
        """
        super().__init__(*args, **kwargs)
        self.min_duration = min_duration
        self.max_duration = max_duration
        if any_or_all not in ["any", "all"]:
            raise ValueError(f"Keep strategy [{any_or_all}] is not supported. " f'Can only be one of ["any", "all"].')
        self.any = any_or_all == "any"
        self.video_backend = video_backend
        assert self.video_backend in ["ffmpeg", "av"]
        if s3_endpoint_url is not None and self.video_backend != "av":
            raise ValueError("s3_endpoint_url requires video_backend='av'")
        self.s3_endpoint_url = s3_endpoint_url

    def compute_stats_single(self, sample, context=False):
        # check if it's computed already
        if StatsKeys.video_duration in sample[Fields.stats]:
            return sample

        # there is no video in this sample
        if self.video_key not in sample or not sample[self.video_key]:
            sample[Fields.stats][StatsKeys.video_duration] = np.array([], dtype=np.float64)
            return sample

        # load videos
        loaded_video_keys = sample[self.video_key]

        # VideoReader wrappers are incompatible with the PyAV container cache.
        video_durations = {}
        s3_filesystem = None
        for video_key in dict.fromkeys(loaded_video_keys):
            if self.video_backend == "av" and isinstance(video_key, str) and video_key.lower().startswith("s3://"):
                if s3_filesystem is None:
                    from data_juicer.utils.s3_utils import create_pyarrow_s3_filesystem

                    options = {"endpoint_url": self.s3_endpoint_url} if self.s3_endpoint_url else {}
                    s3_filesystem = create_pyarrow_s3_filesystem(options)
                source = s3_filesystem.open_input_file(video_key[5:])
            else:
                source = nullcontext(video_key)
            with source as video_source:
                video = create_video_reader(video_source, backend=self.video_backend)
                try:
                    video_durations[video_key] = video.metadata.duration
                finally:
                    video.close()

        # get video durations
        sample[Fields.stats][StatsKeys.video_duration] = [
            video_durations[video_key] for video_key in sample[self.video_key]
        ]

        return sample

    def process_single(self, sample):
        video_durations = sample[Fields.stats][StatsKeys.video_duration]
        keep_bools = np.array(
            [self.get_keep_boolean(duration, self.min_duration, self.max_duration) for duration in video_durations]
        )
        if len(keep_bools) <= 0:
            return True

        # different strategies
        if self.any:
            return keep_bools.any()
        else:
            return keep_bools.all()
