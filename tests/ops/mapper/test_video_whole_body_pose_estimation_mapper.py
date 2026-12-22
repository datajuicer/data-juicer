import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.common import dwpose_func
from data_juicer.ops.mapper.video_whole_body_pose_estimation_mapper import VideoWholeBodyPoseEstimationMapper
from data_juicer.utils.mm_utils import SpecialTokens
from data_juicer.utils.constant import Fields, MetaKeys
from data_juicer.utils.unittest_utils import TEST_TAG, DataJuicerTestCaseBase
from data_juicer.utils.cache_utils import DATA_JUICER_ASSETS_CACHE


class DWPoseBackendTest(unittest.TestCase):
    def test_default_providers(self):
        for device, provider in [("cpu", "CPUExecutionProvider"), ("cuda:0", "CUDAExecutionProvider")]:
            with self.subTest(device=device), patch.object(dwpose_func, "onnxruntime") as runtime:
                dwpose_func.Wholebody("det", "pose", device)
                self.assertEqual(runtime.InferenceSession.call_count, 2)
                for call in runtime.InferenceSession.call_args_list:
                    self.assertEqual(call.kwargs["providers"], [provider])

    def test_invalid_options(self):
        for options in [
            {"backend": "unknown"},
            {"backend": "openvino", "accelerator": "cuda"},
            {"backend": "openvino", "accelerator": "cpu", "precision": "f16"},
            {"precision": "bf16"},
            {"inference_threads": 0},
        ]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                VideoWholeBodyPoseEstimationMapper(**options)

    def test_openvino_recipe_options(self):
        for options, expected in [({}, "f32"), ({"precision": "f32"}, "f32"), ({"precision": "bf16"}, "bf16")]:
            with self.subTest(options=options):
                self._check_openvino_recipe_options(options, expected)

    def _check_openvino_recipe_options(self, recipe_options, expected_precision):
        plugin = MagicMock()
        plugin.get_ep_name.return_value = "OpenVINOExecutionProvider"
        cpu = MagicMock(ep_name=plugin.get_ep_name(), ep_metadata={"ov_device": "CPU"})
        with patch.dict(sys.modules, onnxruntime_ep_openvino=plugin), patch.object(dwpose_func, "onnxruntime") as runtime:
            runtime.get_ep_devices.side_effect = [[], [cpu]]
            runtime.InferenceSession.return_value.get_providers.return_value = [cpu.ep_name]
            mapper = VideoWholeBodyPoseEstimationMapper(
                onnx_det_model=__file__, onnx_pose_model=__file__, accelerator="cpu",
                backend="openvino", inference_threads=2, **recipe_options,
            )
            mapper.model_key(device="cpu")
            runtime.register_execution_provider_library.assert_called_once()
            options = runtime.SessionOptions.return_value
            self.assertEqual(options.intra_op_num_threads, 2)
            devices, config = options.add_provider_for_devices.call_args.args
            self.assertEqual(devices, [cpu])
            settings = json.loads(config["load_config"])["CPU"]
            self.assertEqual(settings["INFERENCE_PRECISION_HINT"], expected_precision)
            self.assertEqual(settings["INFERENCE_NUM_THREADS"], "2")
            self.assertEqual(runtime.InferenceSession.call_count, 2)
            for call in runtime.InferenceSession.call_args_list:
                self.assertIsNone(call.kwargs["providers"])
                self.assertIs(call.kwargs["sess_options"], options)
            self.assertEqual(runtime.InferenceSession.return_value.disable_fallback.call_count, 2)

    def test_reject_session_fallback(self):
        with patch.object(dwpose_func, "_configure_openvino", return_value="OpenVINOExecutionProvider"), patch.object(
            dwpose_func, "onnxruntime"
        ) as runtime:
            runtime.InferenceSession.return_value.get_providers.side_effect = [
                ["OpenVINOExecutionProvider"], ["CPUExecutionProvider"]
            ]
            with self.assertRaisesRegex(RuntimeError, "not active for pose"):
                dwpose_func.Wholebody("det", "pose", "cpu", backend="openvino")


class VideoWholeBodyPoseEstimationMapperTest(DataJuicerTestCaseBase):
    data_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..',
                             'data')
    vid3_path = os.path.join(data_path, 'video3.mp4')
    vid4_path = os.path.join(data_path, 'video4.mp4')

    ds_list = [{
        'videos': [vid3_path]
    },  {
        'videos': [vid4_path]
    }]

    tgt_list = [{
        "body_keypoints_shape": [2, 18, 2],
        "foot_keypoints_shape": [2, 6, 2],
        "faces_keypoints_shape": [2, 68, 2],
        "hands_keypoints_shape": [4, 21, 2],
        "bbox_results_list_length": 49,
        "bbox_shape": [2, 4]
    }, {
        "body_keypoints_shape": [2, 18, 2],
        "foot_keypoints_shape": [2, 6, 2],
        "faces_keypoints_shape": [2, 68, 2],
        "hands_keypoints_shape": [4, 21, 2],
        "bbox_results_list_length": 22,
        "bbox_shape": [2, 4]
    }]

    def test(self):

        op = VideoWholeBodyPoseEstimationMapper(
            onnx_det_model="yolox_l.onnx",
            onnx_pose_model="dw-ll_ucoco_384.onnx",
            frame_num=1,
            duration=1,
            tag_field_name=MetaKeys.pose_estimation_tags,
            frame_dir=DATA_JUICER_ASSETS_CACHE,
            if_save_visualization=True,
            save_visualization_dir=DATA_JUICER_ASSETS_CACHE
        )
        dataset = Dataset.from_list(self.ds_list)
        if Fields.meta not in dataset.features:
            dataset = dataset.add_column(name=Fields.meta,
                                         column=[{}] * dataset.num_rows)
        dataset = dataset.map(op.process, num_proc=1, with_rank=True)
        res_list = dataset.to_list()

        for sample, target in zip(res_list, self.tgt_list):
            self.assertEqual(list(np.array(sample[Fields.meta][MetaKeys.pose_estimation_tags]["body_keypoints"][2]).shape), target["body_keypoints_shape"])
            self.assertEqual(list(np.array(sample[Fields.meta][MetaKeys.pose_estimation_tags]["foot_keypoints"][2]).shape), target["foot_keypoints_shape"])
            self.assertEqual(list(np.array(sample[Fields.meta][MetaKeys.pose_estimation_tags]["faces_keypoints"][2]).shape), target["faces_keypoints_shape"])
            self.assertEqual(list(np.array(sample[Fields.meta][MetaKeys.pose_estimation_tags]["hands_keypoints"][2]).shape), target["hands_keypoints_shape"])
            self.assertEqual(len(sample[Fields.meta][MetaKeys.pose_estimation_tags]["bbox_results_list"]), target["bbox_results_list_length"])
            self.assertEqual(list(np.array(sample[Fields.meta][MetaKeys.pose_estimation_tags]["bbox_results_list"][2]).shape), target["bbox_shape"])


    def test_mul_proc(self):

        op = VideoWholeBodyPoseEstimationMapper(
            onnx_det_model="yolox_l.onnx",
            onnx_pose_model="dw-ll_ucoco_384.onnx",
            frame_num=1,
            duration=1,
            tag_field_name=MetaKeys.pose_estimation_tags,
            frame_dir=DATA_JUICER_ASSETS_CACHE,
            if_save_visualization=True,
            save_visualization_dir=DATA_JUICER_ASSETS_CACHE
        )
        dataset = Dataset.from_list(self.ds_list)
        if Fields.meta not in dataset.features:
            dataset = dataset.add_column(name=Fields.meta,
                                         column=[{}] * dataset.num_rows)
        dataset = dataset.map(op.process, num_proc=2, with_rank=True)
        res_list = dataset.to_list()

        for sample, target in zip(res_list, self.tgt_list):
            self.assertEqual(list(np.array(sample[Fields.meta][MetaKeys.pose_estimation_tags]["body_keypoints"][2]).shape), target["body_keypoints_shape"])
            self.assertEqual(list(np.array(sample[Fields.meta][MetaKeys.pose_estimation_tags]["foot_keypoints"][2]).shape), target["foot_keypoints_shape"])
            self.assertEqual(list(np.array(sample[Fields.meta][MetaKeys.pose_estimation_tags]["faces_keypoints"][2]).shape), target["faces_keypoints_shape"])
            self.assertEqual(list(np.array(sample[Fields.meta][MetaKeys.pose_estimation_tags]["hands_keypoints"][2]).shape), target["hands_keypoints_shape"])
            self.assertEqual(len(sample[Fields.meta][MetaKeys.pose_estimation_tags]["bbox_results_list"]), target["bbox_results_list_length"])
            self.assertEqual(list(np.array(sample[Fields.meta][MetaKeys.pose_estimation_tags]["bbox_results_list"][2]).shape), target["bbox_shape"])

    def test_run_reads_frames_from_the_extractor_with_no_metadata(self):
        with self._stub_pose_model(), tempfile.TemporaryDirectory() as frame_dir:
            op = VideoWholeBodyPoseEstimationMapper(
                frame_num=1,
                frame_dir=frame_dir,
                num_proc=1,
                auto_op_parallelism=False,
            )
            dataset = Dataset.from_list([{"videos": [self.vid4_path]}])
            self.assertNotIn(Fields.meta, dataset.features)
            result = op.run(dataset).to_list()

        metadata = result[0][Fields.meta]
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
        tags = metadata[MetaKeys.pose_estimation_tags]
        self.assertEqual(np.asarray(tags["body_keypoints"]).shape, (1, 1, 18, 2))

    def test_run_preserves_existing_metadata_and_handles_null_metadata(self):
        with self._stub_pose_model(), tempfile.TemporaryDirectory() as frame_dir:
            op = VideoWholeBodyPoseEstimationMapper(
                frame_num=1,
                frame_dir=frame_dir,
                num_proc=1,
                auto_op_parallelism=False,
            )
            dataset = Dataset.from_list(
                [
                    {"videos": [self.vid3_path], Fields.meta: {"source": "keep-me"}},
                    {"videos": [self.vid4_path], Fields.meta: None},
                ]
            )
            result = op.run(dataset).to_list()

        self.assertEqual(result[0][Fields.meta]["source"], "keep-me")
        self.assertIsNone(result[1][Fields.meta]["source"])
        for row in result:
            self.assertEqual(len(row[Fields.meta][MetaKeys.pose_estimation_tags]["body_keypoints"]), 1)

    def _stub_pose_model(self):
        def predict(image):
            if image is None or not image.size:
                raise ValueError("expected a decoded frame")
            shapes = ((1, 18, 2), (1, 6, 2), (1, 68, 2), (2, 21, 2), (1, 4))
            return (*(np.zeros(shape) for shape in shapes), None)

        def load_pose_stub(*, device):
            return predict

        return patch(
            "data_juicer.ops.mapper.video_whole_body_pose_estimation_mapper.prepare_model",
            return_value=load_pose_stub,
        )

    @TEST_TAG('ray')
    def test_ray_task_preserves_pose_metadata_in_parquet(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        import ray

        from data_juicer.core.data.ray_dataset import RayDataset

        rows = [
            {'id': 0, 'videos': [self.vid3_path]},
            {'id': 1, 'videos': [self.vid4_path]},
        ]
        mixed_rows = [
            {**rows[0], Fields.meta: {'source': 'keep-me'}},
            {**rows[1], Fields.meta: None},
        ]
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            work_dir = Path(directory)
            started_ray = not ray.is_initialized()
            if started_ray:
                ray.init(address='local', num_cpus=2, object_store_memory=128 << 20, include_dashboard=False)
            try:
                for name, samples, expected_sources in (
                    ('missing', rows, [None, None]),
                    ('mixed', mixed_rows, ['keep-me', None]),
                ):
                    with self.subTest(metadata=name):
                        with self._stub_pose_model():
                            op = VideoWholeBodyPoseEstimationMapper(
                                frame_num=1,
                                frame_dir=str(work_dir / f'{name}-frames'),
                                num_proc=1,
                                auto_op_parallelism=False,
                                accelerator='cpu',
                                ray_execution_mode='task',
                            )
                        dataset = RayDataset(ray.data.from_items(samples), auto_op_parallelism=False)
                        output_path = str(work_dir / name)
                        dataset.process([op]).data.write_parquet(output_path)
                        table = pq.read_table(output_path)
                        self.assertTrue(pa.types.is_struct(table.schema.field(Fields.meta).type), table.schema)
                        output = sorted(table.to_pylist(), key=lambda row: row['id'])
                        self.assertEqual([row['id'] for row in output], [0, 1])
                        metadata = [row[Fields.meta] for row in output]
                        self.assertEqual([value.get('source') for value in metadata], expected_sources)
                        for value in metadata:
                            tags = value[MetaKeys.pose_estimation_tags]
                            self.assertEqual(np.asarray(tags['body_keypoints']).shape, (1, 1, 18, 2))
            finally:
                if started_ray:
                    ray.shutdown()


if __name__ == '__main__':
    unittest.main()
