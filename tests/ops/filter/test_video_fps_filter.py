from fractions import Fraction
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from data_juicer.core.data import NestedDataset
from data_juicer.ops.filter.video_fps_filter import VideoFpsFilter
from data_juicer.utils.constant import Fields, StatsKeys
from data_juicer.utils.video_utils import create_video_reader


class VideoFpsFilterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import av
        import numpy as np

        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.paths = {}
        for name, rate, extension in (
            ('slow', 24, 'mp4'), ('fractional', Fraction(30000, 1001), 'mp4'),
            ('fast', 60, 'mp4'), ('mkv', 25, 'mkv'),
        ):
            path = Path(directory.name) / f'{name}.{extension}'
            with av.open(str(path), 'w') as container:
                stream = container.add_stream('mpeg4', rate=rate)
                stream.width = stream.height = 32
                stream.pix_fmt = 'yuv420p'
                for value in range(12):
                    frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), value, dtype=np.uint8), format='rgb24')
                    for packet in stream.encode(frame):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
            cls.paths[name] = str(path)

    def assert_filter_results(self, backend):
        clips = self.paths
        dataset = NestedDataset.from_list([
            {'id': 0, 'clips': []},
            {'id': 1, 'clips': [clips['slow']]},
            {'id': 2, 'clips': [clips['fractional']]},
            {'id': 3, 'clips': [clips['fast'], clips['slow'], clips['fast']]},
            {'id': 4, 'clips': [clips['fast']]},
            {'id': 5, 'clips': [clips['mkv']]},
        ])
        for strategy, ids in [('any', [0, 1, 2, 3, 5]), ('all', [0, 1, 2, 5])]:
            with self.subTest(strategy=strategy):
                op = VideoFpsFilter(min_fps=24, max_fps=30000 / 1001, any_or_all=strategy,
                                    video_key='clips', video_backend=backend, num_proc=2)
                result = op.run(dataset).to_list()
                self.assertEqual([row['id'] for row in result], ids)
                rates = {}
                for row in result:
                    stats = row[Fields.stats]
                    if isinstance(stats, str):
                        stats = json.loads(stats)
                    rates[row['id']] = stats[StatsKeys.video_fps]
                self.assertEqual(rates[0], [])
                self.assertEqual(rates[1], [24.0])
                self.assertAlmostEqual(rates[2][0], 30000 / 1001)
                self.assertEqual(rates[5], [25.0])
                if strategy == 'any':
                    self.assertEqual(rates[3], [60.0, 24.0, 60.0])

    def test_pyav_metadata(self):
        self.assert_filter_results('av')

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'requires ffmpeg and ffprobe')
    def test_ffmpeg_metadata(self):
        self.assert_filter_results('ffmpeg')

    def test_one_probe_per_distinct_clip_and_reuses_stats(self):
        op = VideoFpsFilter(video_backend='av')
        sample = {'videos': [self.paths['slow'], self.paths['fast'], self.paths['slow']], Fields.stats: {}}
        with patch('data_juicer.ops.filter.video_fps_filter.create_video_reader', wraps=create_video_reader) as probe:
            self.assertEqual(op.compute_stats_single(sample)[Fields.stats][StatsKeys.video_fps], [24.0, 60.0, 24.0])
            self.assertEqual(op.compute_stats_single(sample)[Fields.stats][StatsKeys.video_fps], [24.0, 60.0, 24.0])
        self.assertEqual(probe.call_count, 2)

    def test_unknown_rates_do_not_match_reversed_range(self):
        op = VideoFpsFilter(min_fps=24, max_fps=30, reversed_range=True)
        sample = {Fields.stats: {StatsKeys.video_fps: [None, 0.0, float('nan')]}}
        self.assertFalse(op.process_single(sample))


if __name__ == '__main__':
    unittest.main()
