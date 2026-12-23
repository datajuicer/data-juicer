from typing import Optional

import numpy as np
from loguru import logger
from pydantic import PositiveInt

from data_juicer.utils.constant import Fields, StatsKeys
from data_juicer.utils.lazy_loader import LazyLoader
from data_juicer.utils.mm_utils import (
    close_video,
    extract_key_frames,
    extract_video_frames_uniformly,
    load_data_with_context,
    load_image,
    load_video,
)

from ...utils.model_utils import get_model, prepare_model
from ..base_op import OPERATORS, Filter
from ..op_fusion import INTER_SAMPLED_FRAMES, LOADED_VIDEOS

torch = LazyLoader("torch")

OP_NAME = "video_aesthetics_filter"


@OPERATORS.register_module(OP_NAME)
@LOADED_VIDEOS.register_module(OP_NAME)
@INTER_SAMPLED_FRAMES.register_module(OP_NAME)
class VideoAestheticsFilter(Filter):
    """Filter to keep data samples with aesthetics scores for specified frames in the videos
    within a specific range.

    This operator evaluates the aesthetic quality of video frames using a Hugging Face
    model. It keeps samples where the aesthetics scores of the specified frames fall within
    a given range. The key metric, 'video_frames_aesthetics_score', is computed by
    averaging, taking the max, or min of the frame scores, depending on the reduce mode.
    Frame sampling can be done uniformly or by extracting all keyframes. The filter applies
    a 'any' or 'all' strategy to decide if a sample should be kept based on the scores of
    multiple videos."""

    _accelerator = "cuda"

    def __init__(
        self,
        hf_scorer_model: str = "",
        trust_remote_code: bool = False,
        min_score: float = 0.4,
        max_score: float = 1.0,
        frame_field: Optional[str] = None,
        frame_sampling_method: str = "uniform",
        frame_num: PositiveInt = 3,
        any_or_all: str = "any",
        reduce_mode: str = "avg",
        *args,
        **kwargs,
    ):
        """
        Initialization method.

        :param hf_scorer_model: Huggingface model name for the aesthetics
            predictor. By default, we will use
            'shunk031/aesthetics-predictor-v2-sac-logos-ava1-l14-linearMSE',
            refer to pypi.org/project/simple-aesthetics-predictor
        :param trust_remote_code: whether to trust the remote code of HF models.
        :param min_score: Min score for the predicted aesthetics in a video.
        :param max_score: Max score for the predicted aesthetics in a video.
        :param frame_field: the field name of video frames to calculate the aesthetic score.
            If frame_field is None, extract frames from the video field.
        :param frame_sampling_method: sampling method of extracting frame
            images from the videos.
            Should be one of ["all_keyframes", "uniform"].
            The former one extracts all key frames and the latter one extract
            specified number of frames uniformly from the video.
            Default: "uniform" with frame_num=3, considering that the number of
            keyframes can be large while their difference is usually small
            in terms of their aesthetics.
        :param frame_num: the number of frames to be extracted uniformly from
            the video. Only works when frame_sampling_method is "uniform" or "frame_field" is given.
            If it's 1, only the middle frame will be extracted. If it's 2, only
            the first and the last frames will be extracted. If it's larger
            than 2, in addition to the first and the last frames, other frames
            will be extracted uniformly within the video duration.
        :param any_or_all: Keep this sample with 'any' or 'all' strategy of
            all videos. 'any': keep this sample if any videos meet the
            condition. 'all': keep this sample only if all videos meet the
            condition.
        :param reduce_mode: reduce mode when one sample corresponds to
            multiple frames, must be one of ['avg','max', 'min'].
            'avg': Take the average of multiple values
            'max': Take the max of multiple values
            'min': Take the min of multiple values
        :param args: Extra positional arguments.
        :param kwargs: Extra keyword arguments.
        """
        kwargs["memory"] = "1500MB" if kwargs.get("memory", 0) == 0 else kwargs["memory"]
        super().__init__(*args, **kwargs)
        if hf_scorer_model == "":
            hf_scorer_model = "shunk031/aesthetics-predictor-v2-sac-logos-ava1-l14-linearMSE"
        self.min_score = min_score
        self.max_score = max_score
        self.frame_field = frame_field

        if frame_sampling_method not in ["all_keyframes", "uniform"]:
            raise ValueError(
                f"Frame sampling method "
                f"[{frame_sampling_method}] is not supported. "
                f'Can only be one of ["all_keyframes", "uniform"].'
            )

        if any_or_all not in ["any", "all"]:
            raise ValueError(f"Keep strategy [{any_or_all}] is not supported. " f'Can only be one of ["any", "all"].')
        if reduce_mode not in ["avg", "max", "min"]:
            raise ValueError(
                f"Reduce mode [{reduce_mode}] is not supported. " f'Can only be one of ["avg", "max", "min"].'
            )
        self.any = any_or_all == "any"
        self.reduce_mode = reduce_mode

        self.model_key = prepare_model(
            model_type="simple_aesthetics",
            pretrained_model_name_or_path=hf_scorer_model,
            trust_remote_code=trust_remote_code,
        )
        # the original score predicted by laion-ai's scorer is within [0, 10]
        self.need_normalized_by_ten = "aesthetics-predictor" in hf_scorer_model
        self.frame_sampling_method = frame_sampling_method
        self.frame_num = frame_num

        self.sampled_frames_key_suffix = f"-{frame_sampling_method}" + (
            "" if frame_sampling_method == "all_keyframes" else f"-{frame_num}"
        )

    def _calculate_score(self, frame_images, model, processor):
        if len(frame_images) > 0:
            # compute aesthetics_scores
            inputs = processor(images=frame_images, return_tensors="pt").to(model.device)
            with torch.no_grad():
                outputs = model(**inputs)
            if self.need_normalized_by_ten:
                aesthetics_score = outputs.logits / 10.0
            else:
                aesthetics_score = outputs.logits

            if self.reduce_mode == "avg":
                aesthetics_score = float(aesthetics_score.mean())
            elif self.reduce_mode == "max":
                aesthetics_score = float(aesthetics_score.max())
            else:
                aesthetics_score = float(aesthetics_score.min())
        else:
            aesthetics_score = 0.0

        return float(aesthetics_score)

    def compute_stats_single(self, sample, rank=None, context=False):
        # check if it's computed already
        if StatsKeys.video_frames_aesthetics_score in sample[Fields.stats]:
            return sample

        # priority to get frames from frame_field
        if self.frame_field and self.frame_field in sample:
            videos_frames_path_list = sample[self.frame_field]
        else:
            # there is no video in this sample
            if self.video_key not in sample or not sample[self.video_key]:
                sample[Fields.stats][StatsKeys.video_frames_aesthetics_score] = np.array([], dtype=np.float64)
                return sample

        model, processor = get_model(self.model_key, rank=rank, use_cuda=self.use_cuda())
        aesthetics_scores = []

        if self.frame_field and self.frame_field in sample:
            for frames_path in videos_frames_path_list:
                if self.frame_num < len(frames_path):
                    indices = np.linspace(0, len(frames_path) - 1, self.frame_num, dtype=int)
                    frames_path = [frames_path[i] for i in indices]

                frame_images = [load_image(frame_path) for frame_path in frames_path]
                aesthetics_score = self._calculate_score(frame_images, model, processor)
                aesthetics_scores.append(aesthetics_score)
        else:
            # extract frames from videos
            # load videos
            loaded_video_keys = sample[self.video_key]
            sample, videos = load_data_with_context(sample, context, loaded_video_keys, load_video)

            key_to_score = {}
            for key, video in videos.items():
                sampled_frames_key = key + self.sampled_frames_key_suffix
                if video is None:
                    continue
                elif context and sampled_frames_key in sample[Fields.context]:
                    # sampled frames can be found in the context
                    frames = sample[Fields.context][sampled_frames_key]
                else:
                    # extract frame images
                    if self.frame_sampling_method == "all_keyframes":
                        frames = extract_key_frames(video)
                    elif self.frame_sampling_method == "uniform":
                        frames = extract_video_frames_uniformly(video, self.frame_num)
                    else:
                        frames = []

                    # store the sampled frames in the context
                    if context:
                        sample[Fields.context][sampled_frames_key] = frames
                frame_images = [frame.to_image() for frame in frames]
                key_to_score[key] = self._calculate_score(frame_images, model, processor)

            # map scores back to the original video order, including repeated paths
            aesthetics_scores = [key_to_score[key] for key in loaded_video_keys if key in key_to_score]

            if not context:
                for vid_key in videos:
                    close_video(videos[vid_key])

        logger.debug(f"aesthetics_score: {aesthetics_scores}")

        sample[Fields.stats][StatsKeys.video_frames_aesthetics_score] = aesthetics_scores

        return sample

    def process_single(self, sample):
        aesthetics_scores = (sample)[Fields.stats][StatsKeys.video_frames_aesthetics_score]
        if len(aesthetics_scores) <= 0:
            return True

        keep_bools = np.array(
            [
                self.get_keep_boolean(aesthetics_score, self.min_score, self.max_score)
                for aesthetics_score in aesthetics_scores
            ]
        )

        # different strategies
        if self.any:
            return keep_bools.any()
        else:
            return keep_bools.all()
