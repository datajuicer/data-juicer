import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch

from data_juicer.ops.mapper.video_hand_reconstruction_mapper import (
    VideoHandReconstructionMapper,
)
from data_juicer.utils.constant import Fields, MetaKeys
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class VideoHandReconstructionMapperTest(DataJuicerTestCaseBase):
    def setUp(self):
        super().setUp()
        # Skip the constructor's external dependencies and checkpoint downloads.
        self.op = VideoHandReconstructionMapper.__new__(VideoHandReconstructionMapper)
        self.op.video_key = "videos"
        self.op.tag_field_name = MetaKeys.hand_reconstruction_tags
        self.op.model_key = "wilor"
        self.op.batch_size = 1
        self.op.if_save_visualization = self.op.if_save_mesh = False
        self.op.use_cuda = Mock(return_value=True)
        self.op.fused_ops = [SimpleNamespace(run=self._extract_frame)]
        self.op.ViTDetDataset = Mock(
            return_value=[
                {
                    "img": torch.zeros(3, 8, 8),
                    "right": torch.tensor(1.0),
                    "box_center": torch.tensor([4.0, 4.0]),
                    "box_size": torch.tensor(8.0),
                    "img_size": torch.tensor([8.0, 8.0]),
                }
            ]
        )
        self.op.cam_crop_to_full = Mock(return_value=torch.tensor([[0.0, 0.0, 1.0]]))
        # Record the requested device without moving the test tensors off CPU.
        self.op.recursive_to = Mock(side_effect=lambda batch, device: batch)

    def _extract_frame(self, dataset):
        frame_dir = Path(self.op.frame_dir) / "frame-hash"
        frame_dir.mkdir()
        self.assertTrue(cv2.imwrite(str(frame_dir / "frame_0.jpg"), np.zeros((8, 8, 3), dtype=np.uint8)))
        (frame_dir / "unused.jpg").touch()
        return dataset.add_column(MetaKeys.video_frames, [[[str(frame_dir / "frame_0.jpg")]]])

    def _process(self, rank, device, detected=True, renderer=None):
        boxes = SimpleNamespace(data=torch.tensor([[0, 0, 8, 8]]), cls=torch.tensor([1]))
        detector = Mock(return_value=[[SimpleNamespace(boxes=boxes)] if detected else []])
        cfg = SimpleNamespace(EXTRA=SimpleNamespace(FOCAL_LENGTH=8), MODEL=SimpleNamespace(IMAGE_SIZE=8))
        model = Mock(
            return_value={
                "pred_cam": torch.tensor([[1.0, 0.0, 0.0]]),
                "pred_vertices": torch.tensor([[[1.0, 0.0, 1.0]]]),
                "pred_keypoints_3d": torch.tensor([[[0.0, 1.0, 1.0]]]),
            }
        )
        model.parameters.return_value = iter([SimpleNamespace(device=device)])
        sample = {Fields.meta: {}, self.op.video_key: ["clip.mp4", "second.mp4"] if renderer else ["clip.mp4"]}
        with (
            TemporaryDirectory() as frame_dir,
            patch(
                "data_juicer.ops.mapper.video_hand_reconstruction_mapper.get_model",
                return_value=(model, detector, cfg, renderer),
            ),
        ):
            self.op.frame_dir = frame_dir
            result = self.op.process_single(sample, rank=rank)
        return result[Fields.meta][self.op.tag_field_name]

    def _check_placement(self, rank, device):
        self.op.recursive_to.reset_mock()
        tags = self._process(rank, device)
        self.op.recursive_to.assert_called_once()
        self.assertEqual(self.op.recursive_to.call_args.args[1], device)
        np.testing.assert_allclose(tags["vertices"][0][0], [[1, 0, 1]])
        np.testing.assert_allclose(tags["camera_translation"][0][0], [0, 0, 1])
        self.assertEqual(tags["if_right_hand"][0][0], 1)
        np.testing.assert_allclose(tags["joints"][0][0], [[0, 1, 1]])
        np.testing.assert_allclose(tags["keypoints"][0][0], [[8, 4]])

    def test_first_video_order_and_artifact_paths(self):
        def extract(dataset):
            root = Path(self.op.frame_dir)
            (root / "clip").mkdir()
            current = root / "current"
            current.mkdir()
            paths = [str(current / name) for name in ("2.jpg", "10.jpg")]
            for path in paths:
                self.assertTrue(cv2.imwrite(path, np.zeros((8, 8, 3), dtype=np.uint8)))
            return dataset.add_column(MetaKeys.video_frames, [[paths, ["other.jpg"]]])

        renderer = Mock()
        renderer.render_rgba_multiple.return_value = np.zeros((8, 8, 4), dtype=np.float32)
        self.op.if_save_mesh = self.op.if_save_visualization = True
        self.op.fused_ops[0].run = extract
        with TemporaryDirectory() as root:
            self.op.save_visualization_dir = str(Path(root) / "vis")
            self.op.save_mesh_dir = str(Path(root) / "mesh")
            self._process(None, torch.device("cpu"), renderer=renderer)
            exports = renderer.vertices_to_trimesh.return_value.export.call_args_list
            self.assertEqual(
                [Path(call.args[0]) for call in exports],
                [Path(root) / "mesh" / "current" / name for name in ("2_0.obj", "10_0.obj")],
            )
            for name in ("2.jpg", "10.jpg"):
                self.assertTrue((Path(root) / "vis" / "current" / name).is_file())

    def test_empty_first_video_does_not_use_later_frames(self):
        self.op.fused_ops[0].run = Mock(return_value=[{MetaKeys.video_frames: [[], ["other.jpg"]]}])
        with patch("data_juicer.ops.mapper.video_hand_reconstruction_mapper.get_model") as get_model:
            with self.assertRaisesRegex(ValueError, "first video"):
                self.op.process_single({Fields.meta: {}, "videos": ["a.mp4", "b.mp4"]})
            get_model.assert_not_called()

    def test_rank_above_device_count(self):
        self._check_placement(5, torch.device("cuda:1"))

    def test_cached_model_on_different_device(self):
        self._check_placement(0, torch.device("cuda:2"))

    def test_unspecified_rank(self):
        for device in ("cuda:0", "cuda:3"):
            with self.subTest(device=device):
                self._check_placement(None, torch.device(device))

    def test_cpu(self):
        self.op.use_cuda.return_value = False
        for rank in (5, None):
            with self.subTest(rank=rank):
                self._check_placement(rank, torch.device("cpu"))

    def test_buffer_only_model(self):
        model = torch.nn.Module()
        device = torch.device("cuda:2")
        with patch.object(model, "buffers", return_value=iter([SimpleNamespace(device=device)])):
            self.assertEqual(self.op._resolve_model_device(model, rank=0), device)

    def test_empty_model(self):
        model = torch.nn.Module()
        with patch.object(torch.cuda, "device_count", return_value=4):
            self.assertEqual(self.op._resolve_model_device(model, rank=5), torch.device("cuda:1"))
            self.assertEqual(self.op._resolve_model_device(model), torch.device("cuda:0"))
            self.op.use_cuda.return_value = False
            self.assertEqual(self.op._resolve_model_device(model, rank=5), torch.device("cpu"))
        self.op.use_cuda.return_value = True
        with patch.object(torch.cuda, "device_count", return_value=0):
            self.assertEqual(self.op._resolve_model_device(model, rank=5), torch.device("cpu"))

    def test_no_detections(self):
        tags = self._process(5, torch.device("cuda:1"), detected=False)
        self.op.recursive_to.assert_not_called()
        fields = ("vertices", "camera_translation", "if_right_hand", "joints", "keypoints")
        self.assertEqual(tags, {field: [[]] for field in fields})


if __name__ == "__main__":
    unittest.main()
