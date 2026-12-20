import unittest
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from data_juicer.core.data import NestedDataset
from data_juicer.ops import load_ops
from data_juicer.ops.mapper import VideoPredictionWindowMapper
from data_juicer.utils.mm_utils import av


class VideoPredictionWindowMapperTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.video = cls._write_video(Path(directory.name) / "video.mkv", range(9))
        cls.short = cls._write_video(Path(directory.name) / "short.mkv", [0, 1])
        cls.irregular = cls._write_video(Path(directory.name) / "irregular.mkv", [0, 1, 2, 3, 8, 9])

    @staticmethod
    def _write_video(path, timestamps):
        with av.open(str(path), "w") as container:
            stream = container.add_stream("ffv1", rate=10)
            stream.width = stream.height = 16
            stream.pix_fmt = "yuv420p"
            for index, timestamp in enumerate(timestamps):
                image = np.full((16, 16, 3), index * 20, dtype=np.uint8)
                frame = av.VideoFrame.from_ndarray(image, format="rgb24")
                frame.pts = timestamp
                frame.time_base = Fraction(1, 10)
                container.mux(stream.encode(frame))
            container.mux(stream.encode())
        return str(path)

    @staticmethod
    def _indices(windows):
        return [
            (
                window["video_index"],
                [frame["frame_index"] for frame in window["history_frames"]],
                [frame["frame_index"] for frame in window["future_frames"]],
            )
            for window in windows
        ]

    def test_history_future_stride_and_video_boundaries(self):
        mapper = VideoPredictionWindowMapper(history_length=2, prediction_length=2, frame_step=2, stride=2)
        sample = {"videos": [self.video, self.short, self.video], "id": "original"}

        result = mapper.process_single(sample.copy())
        windows = result["video_prediction_windows"]

        self.assertEqual(result["id"], sample["id"])
        self.assertEqual(result["videos"], sample["videos"])
        self.assertEqual(
            self._indices(windows),
            [(0, [0, 2], [4, 6]), (0, [2, 4], [6, 8]), (2, [0, 2], [4, 6]), (2, [2, 4], [6, 8])],
        )
        self.assertEqual([frame["timestamp_seconds"] for frame in windows[0]["future_frames"]], [0.4, 0.6])

    def test_bytes_and_inclusive_timestamp_gap(self):
        mapper = VideoPredictionWindowMapper(
            history_length=1, prediction_length=1, stride=1, max_gap_seconds=0.1, output_field="windows"
        )
        video_bytes = Path(self.irregular).read_bytes()
        path_windows = mapper.process_single({"videos": [self.irregular]})["windows"]
        bytes_windows = mapper.process_single({"videos": [video_bytes]})["windows"]

        self.assertEqual(bytes_windows, path_windows)
        self.assertEqual(self._indices(bytes_windows), [(0, [0], [1]), (0, [1], [2]), (0, [2], [3]), (0, [4], [5])])
        self.assertEqual(bytes_windows[-1]["future_frames"], [{"frame_index": 5, "timestamp_seconds": 0.9}])

    def test_missing_short_and_invalid_inputs(self):
        mapper = VideoPredictionWindowMapper()
        for sample in ({}, {"videos": None}, {"videos": []}, {"videos": [self.short, self.short]}):
            self.assertEqual(mapper.process_single(sample)["video_prediction_windows"], [])
        with self.assertRaisesRegex(ValueError, "list of video"):
            mapper.process_single({"videos": self.video})
        with self.assertRaisesRegex(ValueError, "path or bytes"):
            mapper.process_single({"videos": [None]})
        with self.assertRaisesRegex(ValueError, "contains no video stream"):
            audio = Path(self.short).with_suffix(".wav")
            with av.open(str(audio), "w") as container:
                stream = container.add_stream("pcm_s16le", rate=8000)
                frame = av.AudioFrame(format="s16", layout="stereo", samples=16)
                frame.sample_rate = 8000
                container.mux(stream.encode(frame))
            mapper.process_single({"videos": [str(audio)]})

    def test_parameter_validation(self):
        for params in (
            {"history_length": 0},
            {"prediction_length": -1},
            {"frame_step": True},
            {"stride": 1.5},
            {"max_gap_seconds": float("nan")},
            {"max_gap_seconds": 0},
            {"video_key": "clips", "output_field": "clips"},
        ):
            with self.subTest(params=params), self.assertRaises(ValueError):
                VideoPredictionWindowMapper(**params)

    def test_registered_mapper_preserves_schema_across_standalone_workers(self):
        [mapper] = load_ops(
            [
                {
                    "video_prediction_window_mapper": {
                        "video_key": "clips",
                        "output_field": "targets",
                        "history_length": 2,
                        "prediction_length": 2,
                        "num_proc": 2,
                        "batch_size": 1,
                        "auto_op_parallelism": False,
                    }
                }
            ]
        )
        dataset = NestedDataset.from_list(
            [{"clips": [video], "id": i} for i, video in enumerate([self.short, self.short, self.video, self.video])]
        )

        result = mapper.run(dataset).to_list()

        self.assertEqual([row["id"] for row in result], [0, 1, 2, 3])
        self.assertEqual([len(row["targets"]) for row in result], [0, 0, 2, 2])
        self.assertEqual(self._indices(result[-1]["targets"]), [(0, [0, 1], [2, 3]), (0, [4, 5], [6, 7])])

    def test_independent_ray_blocks_can_be_read_as_one_parquet_dataset(self):
        import ray

        from data_juicer.core.data.ray_dataset import RayDataset

        if not ray.is_initialized():
            ray.init(
                address="local",
                num_cpus=2,
                include_dashboard=False,
                object_store_memory=256 * 1024**2,
                log_to_driver=False,
            )
            self.addCleanup(ray.shutdown)

        rows = [{"id": 0, "videos": [self.short]}, {"id": 1, "videos": [self.video]}]
        blocks = [pa.Table.from_pylist([row]) for row in rows]
        for mode in ("task", "actor"):
            with self.subTest(mode=mode), TemporaryDirectory() as directory:
                mapper = VideoPredictionWindowMapper(num_proc=1, batch_size=1, ray_execution_mode=mode)
                dataset = RayDataset(ray.data.from_arrow(blocks), auto_op_parallelism=False)
                dataset.process(mapper).data.write_parquet(directory)
                shards = sorted(Path(directory).glob("*.parquet"))
                self.assertEqual(len(shards), 2)
                self.assertEqual(pq.read_schema(shards[0]), pq.read_schema(shards[1]))
                self.assertCountEqual(
                    pq.read_table(directory).to_pylist(), [mapper.process_single(row) for row in rows]
                )


if __name__ == "__main__":
    unittest.main()
