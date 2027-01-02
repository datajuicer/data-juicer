import copy
import unittest

import pyarrow as pa

from data_juicer.core.data import NestedDataset
from data_juicer.ops import load_ops
from data_juicer.ops.mapper import VideoFrameTimestampMapper


class VideoFrameTimestampMapperTest(unittest.TestCase):
    def example(self):
        return {"videos": []}

    def test_expected_output(self):
        output = VideoFrameTimestampMapper().process_single(self.example())["video_frame_timestamps"]
        self.assertEqual(output, [])

    def test_registered_mapper_and_sparse_arrow_batches(self):
        [op] = load_ops([{"video_frame_timestamp_mapper": {}}])
        rows = [{"videos": []}, self.example()]
        dataset = NestedDataset.from_list(rows)
        result = op.run(dataset).to_list()
        table = dataset.data.table
        batches = [op(table.slice(i, 1)) for i in range(len(rows))]
        self.assertEqual(pa.concat_tables(batches).to_pylist(), result)
        self.assertEqual(
            result[1]["video_frame_timestamps"], op.process_single(copy.deepcopy(rows[1]))["video_frame_timestamps"]
        )

    def test_encoded_video_path_and_bytes(self):
        import tempfile
        from pathlib import Path
        import av
        import numpy as np

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "clip.mp4"
            with av.open(str(path), "w") as container:
                stream = container.add_stream("libx264", rate=4)
                stream.width = stream.height = 32
                stream.pix_fmt = "yuv420p"
                for _ in range(4):
                    frame = av.VideoFrame.from_ndarray(np.zeros((32, 32, 3), dtype=np.uint8), format="rgb24")
                    container.mux(stream.encode(frame))
                container.mux(stream.encode())
            op = VideoFrameTimestampMapper()
            for video in (str(path), path.read_bytes()):
                rows = op.run(NestedDataset.from_list([{"videos": []}, {"videos": [video]}])).to_list()
                self.assertEqual(rows[0]["video_frame_timestamps"], [])
                frames = rows[1]["video_frame_timestamps"][0]["frames"]
                self.assertEqual([f["frame_index"] for f in frames], [0, 1, 2, 3])
                self.assertEqual([f["timestamp_seconds"] for f in frames], [0, 0.25, 0.5, 0.75])
                self.assertTrue(frames[0]["key_frame"])
