import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from data_juicer.ops.filter.video_aesthetics_filter import VideoAestheticsFilter
from data_juicer.ops.filter.video_nsfw_filter import VideoNSFWFilter
from data_juicer.ops.filter.video_watermark_filter import VideoWatermarkFilter
from data_juicer.utils.constant import Fields, StatsKeys

LOW, HIGH = 0.2, 0.8
SCORES = {'a.mp4': LOW, 'b.mp4': HIGH}


def _frames(video, *args, **kwargs):
    name = getattr(video, 'container', video)
    return [SimpleNamespace(to_image=lambda name=name: name)]


def _loader(videos_factory):
    def load(sample, context, keys, loader, **kwargs):
        # like load_data_with_context: one entry per unique path
        return sample, {k: videos_factory(k) for k in dict.fromkeys(keys)}
    return load


class _Base:
    MODULE = None
    OP = None
    STAT = None
    wrap = staticmethod(lambda k: k)
    extra = {}

    def make_patches(self):
        return {}

    def setUp(self):
        patches = patch.multiple(
            self.MODULE,
            prepare_model=Mock(return_value='stub'),
            load_data_with_context=_loader(self.wrap),
            extract_video_frames_uniformly=Mock(side_effect=_frames),
            **self.make_patches())
        patches.start()
        self.addCleanup(patches.stop)
        self.op = self.OP(frame_sampling_method='uniform', **self.extra)

    def stats(self, paths):
        sample = {'videos': paths, Fields.stats: {}}
        return self.op.compute_stats_single(sample)[Fields.stats][self.STAT]

    def test_repeated_path(self):
        self.assertEqual(self.stats(['a.mp4', 'b.mp4', 'a.mp4']),
                         [LOW, HIGH, LOW])

    def test_leading_duplicate(self):
        self.assertEqual(self.stats(['a.mp4', 'a.mp4', 'b.mp4']),
                         [LOW, LOW, HIGH])

    def test_all_duplicates(self):
        self.assertEqual(self.stats(['a.mp4'] * 3), [LOW] * 3)

    def test_no_duplicates(self):
        self.assertEqual(self.stats(['b.mp4', 'a.mp4']), [HIGH, LOW])


class _ScoreBase(_Base):
    """Ops that score frames through ``_calculate_score``."""

    def setUp(self):
        super().setUp()
        patcher = patch.object(
            self.OP, '_calculate_score',
            side_effect=lambda frames, model, processor: SCORES[frames[0]])
        patcher.start()
        self.addCleanup(patcher.stop)

    def make_patches(self):
        return dict(get_model=Mock(return_value=(Mock(), Mock())))


class VideoAestheticsDuplicatePathTest(_ScoreBase, unittest.TestCase):
    MODULE = 'data_juicer.ops.filter.video_aesthetics_filter'
    OP = VideoAestheticsFilter
    STAT = StatsKeys.video_frames_aesthetics_score
    extra = {'hf_scorer_model': 'aesthetics-predictor-stub'}

    def make_patches(self):
        return dict(get_model=Mock(return_value=(Mock(), Mock())),
                    close_video=Mock())


class VideoNSFWDuplicatePathTest(_ScoreBase, unittest.TestCase):
    MODULE = 'data_juicer.ops.filter.video_nsfw_filter'
    OP = VideoNSFWFilter
    STAT = StatsKeys.video_nsfw_score
    wrap = staticmethod(lambda k: SimpleNamespace(container=k, close=Mock()))
    extra = {'hf_nsfw_model': 'nsfw-stub'}

    def setUp(self):
        super().setUp()
        patcher = patch(self.MODULE + '.create_video_reader', Mock())
        patcher.start()
        self.addCleanup(patcher.stop)


class VideoWatermarkDuplicatePathTest(_Base, unittest.TestCase):
    MODULE = 'data_juicer.ops.filter.video_watermark_filter'
    OP = VideoWatermarkFilter
    STAT = StatsKeys.video_watermark_prob
    extra = {'hf_watermark_model': 'wm-stub'}

    def make_patches(self):
        logits = {n: [1 - p, p] for n, p in
                  ((k, v) for k, v in SCORES.items())}

        def process_images(images, return_tensors):
            batch = Mock()
            batch.to.return_value = {'images': list(images)}
            return batch

        def predict(images):
            return Mock(logits=torch.log(torch.tensor(
                [logits[i] for i in images])))

        model = Mock(device='cpu', side_effect=predict)
        processor = Mock(side_effect=process_images)
        return dict(get_model=Mock(return_value=(model, processor)),
                    close_video=Mock())

    def stats(self, paths):
        return [round(p, 4) for p in super().stats(paths)]


if __name__ == '__main__':
    unittest.main()
