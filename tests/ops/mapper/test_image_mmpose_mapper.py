import os
import sys
import glob
import shutil
import importlib
import unittest
import subprocess
import tempfile
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.mapper.image_mmpose_mapper import ImageMMPoseMapper
from data_juicer.utils.cache_utils import DATA_JUICER_CACHE_HOME
from data_juicer.utils.constant import Fields, MetaKeys
from data_juicer.utils.lazy_loader import LazyLoader
from data_juicer.utils.mm_utils import SpecialTokens
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

mmengine = LazyLoader('mmengine')

def run_in_subprocess(cmd):
    """Run command in subprocess and capture all output."""
    try:
        # Create a temporary file for logging
        with tempfile.NamedTemporaryFile(mode='w+', suffix='.log') as log_file:
            # Redirect both stdout and stderr to the log file
            process = subprocess.Popen(
                cmd, 
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
                bufsize=1,  # Line buffered
                encoding='utf-8',
                errors='ignore',
            )

            # Real-time output handling
            while True:
                line = process.stdout.readline()
                if not line and process.poll() is not None:
                    break
                if line:
                    print(line.rstrip())  # Print to console
                    log_file.write(line)  # Write to log file
                    log_file.flush()      # Ensure it's written immediately

            # Get return code
            return_code = process.wait()
            
            # If process failed, read the entire log
            if return_code != 0:
                log_file.seek(0)
                log_content = log_file.read()
                raise RuntimeError(
                    f"Process failed with return code {return_code}.\n"
                    f"Command: {cmd}\n"
                    f"Log output:\n{log_content}"
                )

    except Exception as e:
        print(f"Error running subprocess: {str(e)}")
        raise


@unittest.skip('skip test')
class ImageMMPoseMapperTest(DataJuicerTestCaseBase):

    def setUp(self):
        super().setUp()

        self.tmp_dir = tempfile.TemporaryDirectory().name
        os.makedirs(self.tmp_dir, exist_ok=True)
        self._install_required_packages()

    def tearDown(self):
        super().tearDown()
        shutil.rmtree(self.tmp_dir)

    def _install_required_packages(self):
        try:
            importlib.import_module("mim")
        except ImportError:
            print("Installing openmim...")
            run_in_subprocess(' '.join([sys.executable, "-m", "pip", "install", "openmim"]))

        try:
            importlib.import_module("mmcv")
        except ImportError:
            print("Installing mmcv using mim...")
            run_in_subprocess(' '.join([sys.executable, "-m", "mim", "install", "mmcv==2.1.0"]))

        try:
            importlib.import_module("mmpose")
        except ImportError:
            print("Installing mmpose...")
            run_in_subprocess(' '.join([sys.executable, "-m", "pip", "install", "chumpy"]))
            run_in_subprocess(' '.join([sys.executable, "-m", "mim", "install", "mmpose"]))

        try:
            importlib.import_module("mmdet")
        except ImportError:
            print("Installing mmdet using mim...")
            run_in_subprocess(' '.join([sys.executable, "-m", "mim", "install", "mmdet==3.2.0"]))
        
        try:
            importlib.import_module("mmdeploy")
        except ImportError:
            print("Installing mmdeploy using mim...")
            run_in_subprocess(' '.join([sys.executable, "-m", "mim", "install", "mmdeploy"]))

    def test_mmpose_mapper(self):
        data_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', 'data')
        img1 = os.path.join(data_path, 'img3.jpg')
        img2 = os.path.join(data_path, 'img8.jpg')

        mmlab_home = os.path.join(DATA_JUICER_CACHE_HOME, 'mmlab')
        mmdeploy_home = os.path.join(mmlab_home, 'mmdeploy')
        os.makedirs(mmlab_home, exist_ok=True)

        deploy_cfg = os.path.join(mmdeploy_home, 'configs/mmpose/pose-detection_onnxruntime_static.py')
        model_cfg = os.path.join(mmlab_home, 'td-hm_hrnet-w32_8xb64-210e_coco-256x192.py')
        torch_model = glob.glob(os.path.join(mmlab_home, 'td-hm_hrnet-w32_8xb64-210e_coco-256x192-*.pth'))
        if len(torch_model) >= 1:
            torch_model = torch_model[0]
        out_deploy_dir = f"{mmdeploy_home}/mmdeploy_models/mmpose/ort"
        backend_model = os.path.join(out_deploy_dir, 'end2end.onnx')

        # clone mmpose codes
        if not os.path.exists(mmdeploy_home):
            run_in_subprocess(f"git clone https://github.com/open-mmlab/mmdeploy.git {mmdeploy_home}")
        
        # download mmpose model and config
        if not os.path.exists(model_cfg) or not os.path.exists(torch_model):
            run_in_subprocess(f"mim download mmpose --config td-hm_hrnet-w32_8xb64-210e_coco-256x192 --dest {mmlab_home}")
            torch_model = glob.glob(os.path.join(mmlab_home, 'td-hm_hrnet-w32_8xb64-210e_coco-256x192-*.pth'))
            if len(torch_model) >= 1:
                torch_model = torch_model[0]
        
        # convert mmpose model to onnx
        if not os.path.exists(backend_model):
            cmd = f"TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python {mmdeploy_home}/tools/deploy.py {deploy_cfg} {model_cfg} {torch_model} " + \
                f"{mmdeploy_home}/demo/resources/human-pose.jpg --work-dir {out_deploy_dir}"

            run_in_subprocess(cmd)

        ds_list = [{
            'text': f'{SpecialTokens.image}a photo',
            'images': [img2],
            Fields.meta: {}
        }, {
            'text': f'{SpecialTokens.image}a photo, a women with an umbrella',
            'images': [img1],
            Fields.meta: {}
        }]
        dataset = Dataset.from_list(ds_list)

        visualization_dir=os.path.join(self.tmp_dir, 'vis_outs')
        op = ImageMMPoseMapper(
            deploy_cfg=deploy_cfg,
            model_cfg=model_cfg, 
            model_files=backend_model,
            visualization_dir=visualization_dir
        )

        dataset = dataset.map(op.process, with_rank=True)
        dataset_list = dataset.to_list()
        
        for out in dataset_list:
            pose_info = out[Fields.meta][MetaKeys.pose_info][0]
            self.assertEqual(np.array(pose_info['bbox_scores']).shape, (1, ))
            self.assertEqual(np.array(pose_info['bboxes']).shape, (1, 4))
            self.assertEqual(np.array(pose_info['keypoint_names']).shape, (17, ))
            self.assertEqual(np.array(pose_info['keypoint_scores'][0]).shape, (17, ))
            self.assertEqual(np.array(pose_info['keypoints'][0]).shape, (17, 2))


class ImageMMPoseMapperVisualizationTest(DataJuicerTestCaseBase):
    """Check visualization outputs with mocked inference and real file writes."""

    def _run_op(self, images, visualization_dir):
        """Process one sample. Each visualization contains its source path."""
        inference = ModuleType('mmpose.apis.inference')
        inference.dataset_meta_from_config = lambda *args, **kwargs: {
            'num_keypoints': 1,
            'keypoint_id2name': {0: 'nose'},
        }
        modules = {
            'mmpose': ModuleType('mmpose'),
            'mmpose.apis': ModuleType('mmpose.apis'),
            'mmpose.apis.inference': inference,
        }

        def visualize(image, output_file, **kwargs):
            with open(output_file, 'w') as f:
                f.write(image)

        class FakeModel:
            task_processor = SimpleNamespace(model_cfg=None, visualize=visualize)

            def __call__(self, image):
                return [image]

        module = 'data_juicer.ops.mapper.image_mmpose_mapper'
        with patch.dict(sys.modules, modules), \
                patch(f'{module}.prepare_model', return_value='fake_model'), \
                patch(f'{module}.get_model', return_value=FakeModel()), \
                patch.object(ImageMMPoseMapper, '_install_required_packages'), \
                patch.object(ImageMMPoseMapper, 'parse_and_filter', side_effect=lambda _: {}):
            op = ImageMMPoseMapper(visualization_dir=visualization_dir)
            return op.process_single({'images': images, Fields.meta: {}})

    def _read_outputs(self, visualization_dir):
        outputs = {}
        for name in os.listdir(visualization_dir):
            with open(os.path.join(visualization_dir, name)) as f:
                outputs[name] = f.read()
        return outputs

    def test_same_filename_in_different_directories(self):
        images = ['camera_a/frame001.png', 'camera_b/frame001.png', 'camera_b/frame001.jpg']
        with tempfile.TemporaryDirectory() as vis_dir:
            sample = self._run_op(images, vis_dir)
            outputs = self._read_outputs(vis_dir)

        self.assertEqual(len(sample[Fields.meta][MetaKeys.pose_info]), len(images))
        self.assertCountEqual(outputs.values(), images)
        for name in outputs:
            self.assertRegex(name, r'^frame001_[0-9a-f]+\.png$')

    def test_same_filename_across_samples(self):
        images = ['camera_a/frame001.png', 'camera_b/frame001.png']
        with tempfile.TemporaryDirectory() as vis_dir:
            for image in images:
                self._run_op([image], vis_dir)
            first_run = self._read_outputs(vis_dir)
            # names only depend on the source path, so a rerun adds no files
            for image in images:
                self._run_op([image], vis_dir)
            second_run = self._read_outputs(vis_dir)

        self.assertCountEqual(first_run.values(), images)
        self.assertEqual(first_run, second_run)


if __name__ == '__main__':
    unittest.main()
