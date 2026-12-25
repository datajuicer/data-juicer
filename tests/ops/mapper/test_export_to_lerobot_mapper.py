import json
import os
import shutil
import tempfile
import unittest
import numpy as np

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.mapper.export_to_lerobot_mapper import ExportToLeRobotMapper
from data_juicer.utils.constant import Fields
from data_juicer.utils.mm_utils import load_file_byte
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase
from unittest.mock import patch
from data_juicer.ops.mapper import export_to_lerobot_mapper as exporter


class ExportToLeRobotMapperTest(DataJuicerTestCaseBase):
    data_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..',
                             'data')
    vid3_path = os.path.join(data_path, 'video3.mp4')
    vid4_path = os.path.join(data_path, 'video4.mp4')

    def setUp(self):
        self.output_dir = tempfile.mkdtemp(prefix='lerobot_test_')

    def tearDown(self):
        if os.path.exists(self.output_dir):
            shutil.rmtree(self.output_dir)

    def _make_sample(self, video_source, num_frames=10, task_desc="pick up the cup",
                     valid_frame_ids=None):
        """Create a synthetic sample with hand action data."""
        states = (np.random.randn(num_frames, 8).astype(np.float32)).tolist()
        actions = (np.random.randn(num_frames, 7).astype(np.float32)).tolist()
        if valid_frame_ids is None:
            valid_frame_ids = list(range(num_frames))

        sample = {
            'videos': [video_source],
            'text': task_desc,
            Fields.meta: {
                'hand_action_tags': [{
                    'right': {
                        'states': states,
                        'actions': actions,
                        'valid_frame_ids': valid_frame_ids,
                        'hand_type': 'right',
                    },
                    'left': {
                        'states': [],
                        'actions': [],
                        'valid_frame_ids': [],
                        'hand_type': 'left',
                    }
                }],
            }
        }
        return sample

    def test_process_single(self):
        """Test processing a single sample."""
        sample = self._make_sample(self.vid3_path, num_frames=10)
        ds_list = [sample]

        op = ExportToLeRobotMapper(
            output_dir=self.output_dir,
            hand_action_field='hand_action_tags',
            fps=10,
            robot_type='egodex_hand',
        )

        dataset = Dataset.from_list(ds_list)
        dataset = dataset.map(op.process, num_proc=1, with_rank=True)
        res_list = dataset.to_list()

        self.assertEqual(len(res_list), 1)
        export_info = res_list[0][Fields.meta].get('lerobot_export', [])
        self.assertGreater(len(export_info), 0)

        ep = export_info[0]
        self.assertIn('uuid', ep)
        self.assertIn('parquet_path', ep)
        self.assertEqual(ep['num_frames'], 10)

        # Verify staging files exist
        self.assertTrue(os.path.exists(ep['parquet_path']))

    def test_finalize_dataset(self):
        """Test the full pipeline: process + finalize."""
        samples = [
            self._make_sample(self.vid3_path, num_frames=10, task_desc="pick up cup"),
            self._make_sample(self.vid4_path, num_frames=8, task_desc="place cup"),
        ]

        op = ExportToLeRobotMapper(
            output_dir=self.output_dir,
            hand_action_field='hand_action_tags',
            fps=10,
            robot_type='egodex_hand',
        )

        dataset = Dataset.from_list(samples)
        dataset = dataset.map(op.process, num_proc=1, with_rank=True)

        # Finalize
        ExportToLeRobotMapper.finalize_dataset(
            output_dir=self.output_dir,
            fps=10,
            robot_type='egodex_hand',
        )

        meta_dir = os.path.join(self.output_dir, 'meta')

        # Check info.json
        info_path = os.path.join(meta_dir, 'info.json')
        self.assertTrue(os.path.exists(info_path))
        with open(info_path, 'r') as f:
            info = json.load(f)
        self.assertEqual(info['codebase_version'], 'v2.0')
        self.assertEqual(info['robot_type'], 'egodex_hand')
        self.assertEqual(info['total_episodes'], 2)
        self.assertEqual(info['total_frames'], 18)  # 10 + 8
        self.assertEqual(info['fps'], 10)
        self.assertEqual(info['total_tasks'], 2)

        # Check features
        self.assertIn('observation.state', info['features'])
        self.assertEqual(info['features']['observation.state']['shape'], [8])
        self.assertIn('action', info['features'])
        self.assertEqual(info['features']['action']['shape'], [7])

        # Check episodes.jsonl
        episodes_path = os.path.join(meta_dir, 'episodes.jsonl')
        self.assertTrue(os.path.exists(episodes_path))
        with open(episodes_path, 'r') as f:
            episodes = [json.loads(line) for line in f if line.strip()]
        self.assertEqual(len(episodes), 2)

        # Check tasks.jsonl
        tasks_path = os.path.join(meta_dir, 'tasks.jsonl')
        self.assertTrue(os.path.exists(tasks_path))
        with open(tasks_path, 'r') as f:
            tasks = [json.loads(line) for line in f if line.strip()]
        self.assertEqual(len(tasks), 2)

        # Check modality.json
        modality_path = os.path.join(meta_dir, 'modality.json')
        self.assertTrue(os.path.exists(modality_path))
        with open(modality_path, 'r') as f:
            modality = json.load(f)
        for key, feature in [('state', 'observation.state'), ('action', 'action')]:
            width = info['features'][feature]['shape'][0]
            self.assertCountEqual(
                modality[key].values(),
                [{'start': i, 'end': i + 1} for i in range(width)],
            )
            self.assertEqual(modality[key]['gripper'], {'start': width - 1, 'end': width})

        # Check data directory
        data_dir = os.path.join(self.output_dir, 'data', 'chunk-000')
        self.assertTrue(os.path.exists(data_dir))
        parquet_files = [f for f in os.listdir(data_dir) if f.endswith('.parquet')]
        self.assertEqual(len(parquet_files), 2)

        # Check staging is cleaned up
        staging_dir = os.path.join(self.output_dir, 'staging')
        self.assertFalse(os.path.exists(staging_dir))

    def _assert_finalized_indices(self, episode_frame_ids):
        """Check global row indices without changing video frame alignment."""
        import pyarrow.parquet as pq

        samples = [
            self._make_sample(self.vid3_path, num_frames=len(frame_ids),
                              valid_frame_ids=frame_ids)
            for frame_ids in episode_frame_ids
        ]
        op = ExportToLeRobotMapper(output_dir=self.output_dir, fps=10)
        dataset = Dataset.from_list(samples)
        results = dataset.map(op.process, num_proc=1, with_rank=True).to_list()

        # Finalization orders episodes by UUID, not input order.
        episodes = []
        for result, frame_ids in zip(results, episode_frame_ids):
            exports = result[Fields.meta]['lerobot_export']
            self.assertEqual(len(exports), 1)
            episodes.append((exports[0]['uuid'], frame_ids))

        ExportToLeRobotMapper.finalize_dataset(self.output_dir, fps=10)

        offset = 0
        for ep_idx, (_, frame_ids) in enumerate(sorted(episodes)):
            path = os.path.join(self.output_dir, 'data', 'chunk-000',
                                f'episode_{ep_idx:06d}.parquet')
            df = pq.read_table(path).to_pandas()
            self.assertEqual(df['index'].tolist(),
                             list(range(offset, offset + len(frame_ids))))
            self.assertEqual(df['episode_index'].tolist(),
                             [ep_idx] * len(frame_ids))
            self.assertEqual(df['frame_index'].tolist(), frame_ids)
            np.testing.assert_allclose(df['timestamp'].to_numpy(),
                                       np.array(frame_ids) / 10)
            offset += len(frame_ids)

        with open(os.path.join(self.output_dir, 'meta', 'info.json')) as f:
            info = json.load(f)
        self.assertEqual(info['total_frames'], offset)
        self.assertEqual(info['total_episodes'], len(episode_frame_ids))

    def test_finalize_sparse_frame_indices(self):
        """Sparse video frame IDs must not become global row indices."""
        self._assert_finalized_indices([[0, 3, 7, 12, 15]])

    def test_finalize_sparse_frame_indices_multiple_episodes(self):
        """Sparse episodes must have disjoint, contiguous global row indices."""
        self._assert_finalized_indices([[0, 3, 7, 12, 15]] * 2)

    def test_finalize_nonzero_frame_indices(self):
        """Global row indices must start at zero even if video frames do not."""
        self._assert_finalized_indices([[2, 3, 4]])

    def test_finalize_dense_frame_indices_multiple_episodes(self):
        """Dense episodes with different lengths must remain contiguous."""
        self._assert_finalized_indices([[0, 1, 2, 3, 4], [0, 1, 2]])

    def test_finalize_without_episodes_skips_modality(self):
        op = ExportToLeRobotMapper(output_dir=self.output_dir)
        op.finalize_dataset(self.output_dir)
        self.assertFalse(os.path.exists(os.path.join(op.meta_dir, "modality.json")))

    def test_empty_action_data(self):
        """Test with empty action data - should not export anything."""
        sample = {
            'videos': [self.vid3_path],
            'text': 'test',
            Fields.meta: {
                'hand_action_tags': [],
            }
        }

        op = ExportToLeRobotMapper(
            output_dir=self.output_dir,
            hand_action_field='hand_action_tags',
        )

        dataset = Dataset.from_list([sample])
        dataset = dataset.map(op.process, num_proc=1, with_rank=True)
        res_list = dataset.to_list()

        export_info = res_list[0][Fields.meta].get('lerobot_export', [])
        self.assertEqual(len(export_info), 0)

    def test_same_task_deduplication(self):
        """Test that episodes with the same task share a task_index."""
        samples = [
            self._make_sample(self.vid3_path, num_frames=5, task_desc="pick up cup"),
            self._make_sample(self.vid4_path, num_frames=5, task_desc="pick up cup"),
        ]

        op = ExportToLeRobotMapper(
            output_dir=self.output_dir,
            hand_action_field='hand_action_tags',
            fps=10,
        )

        dataset = Dataset.from_list(samples)
        dataset = dataset.map(op.process, num_proc=1, with_rank=True)

        ExportToLeRobotMapper.finalize_dataset(
            output_dir=self.output_dir, fps=10,
        )

        with open(os.path.join(self.output_dir, 'meta', 'info.json'), 'r') as f:
            info = json.load(f)
        self.assertEqual(info['total_tasks'], 1)  # same task

    def test_mul_proc(self):
        """Test with multiple processes."""
        samples = [
            self._make_sample(self.vid3_path, num_frames=5),
            self._make_sample(self.vid4_path, num_frames=5),
        ]

        op = ExportToLeRobotMapper(
            output_dir=self.output_dir,
            hand_action_field='hand_action_tags',
            fps=10,
        )

        dataset = Dataset.from_list(samples)
        dataset = dataset.map(op.process, num_proc=2, with_rank=True)
        res_list = dataset.to_list()

        for sample in res_list:
            export_info = sample[Fields.meta].get('lerobot_export', [])
            self.assertGreater(len(export_info), 0)

    def test_video_bytes_input(self):
        """Test processing with video bytes input instead of file paths."""
        video_bytes = load_file_byte(self.vid3_path)
        sample = self._make_sample(video_bytes, num_frames=10)
        ds_list = [sample]

        op = ExportToLeRobotMapper(
            output_dir=self.output_dir,
            hand_action_field='hand_action_tags',
            fps=10,
            robot_type='egodex_hand',
        )

        dataset = Dataset.from_list(ds_list)
        dataset = dataset.map(op.process, num_proc=1, with_rank=True)
        res_list = dataset.to_list()

        self.assertEqual(len(res_list), 1)
        export_info = res_list[0][Fields.meta].get('lerobot_export', [])
        self.assertGreater(len(export_info), 0)

        ep = export_info[0]
        self.assertEqual(ep['num_frames'], 10)
        self.assertTrue(os.path.exists(ep['parquet_path']))
        # Verify the video was written to staging
        self.assertTrue(os.path.exists(ep['video_path']))
        self.assertTrue(ep['video_path'].endswith('.mp4'))

    def test_video_bytes_finalize(self):
        """Test full pipeline with video bytes: process + finalize."""
        vid3_bytes = load_file_byte(self.vid3_path)
        vid4_bytes = load_file_byte(self.vid4_path)
        samples = [
            self._make_sample(vid3_bytes, num_frames=10, task_desc="pick up cup"),
            self._make_sample(vid4_bytes, num_frames=8, task_desc="place cup"),
        ]

        op = ExportToLeRobotMapper(
            output_dir=self.output_dir,
            hand_action_field='hand_action_tags',
            fps=10,
            robot_type='egodex_hand',
        )

        dataset = Dataset.from_list(samples)
        dataset = dataset.map(op.process, num_proc=1, with_rank=True)

        ExportToLeRobotMapper.finalize_dataset(
            output_dir=self.output_dir, fps=10, robot_type='egodex_hand',
        )

        with open(os.path.join(self.output_dir, 'meta', 'info.json'), 'r') as f:
            info = json.load(f)
        self.assertEqual(info['total_episodes'], 2)
        self.assertEqual(info['total_frames'], 18)
        self.assertEqual(info['total_videos'], 2)

        # Check video files in final directory
        video_dir = os.path.join(self.output_dir, 'videos', 'chunk-000',
                                 'observation.images.image')
        video_files = [f for f in os.listdir(video_dir) if f.endswith('.mp4')]
        self.assertEqual(len(video_files), 2)

    # ------------------------------------------------------------------
    # Segment-based export tests
    # ------------------------------------------------------------------
    def _make_segment_sample(self, n_frames=30, n_segments=2):
        """Create a sample with atomic action segments for segment export."""
        # Create dummy frame images
        frame_dir = os.path.join(self.output_dir, 'frames')
        os.makedirs(frame_dir, exist_ok=True)
        frame_paths = []
        for i in range(n_frames):
            img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            path = os.path.join(frame_dir, f'frame_{i:04d}.jpg')
            import cv2
            cv2.imwrite(path, img)
            frame_paths.append(path)

        frames_per_seg = n_frames // n_segments
        segments = []
        for s in range(n_segments):
            start = s * frames_per_seg
            end = min((s + 1) * frames_per_seg - 1, n_frames - 1)
            n = end - start + 1
            states = np.random.randn(n, 8).astype(np.float32).tolist()
            actions = np.random.randn(n, 7).astype(np.float32).tolist()
            segments.append({
                "hand_type": "right" if s % 2 == 0 else "left",
                "segment_id": s,
                "start_frame": start,
                "end_frame": end,
                "states": states,
                "actions": actions,
                "valid_frame_ids": list(range(start, end + 1)),
                "caption": {
                    "think": "test reasoning",
                    "action": f"Pick up object {s}",
                },
            })

        return {
            "video_frames": frame_paths,
            "text": "",
            Fields.meta: {
                "atomic_action_segments": segments,
            },
        }

    def test_segment_export_creates_episodes(self):
        """Each segment should become a separate episode."""
        sample = self._make_segment_sample(n_frames=30, n_segments=3)
        op = ExportToLeRobotMapper(
            output_dir=self.output_dir,
            segment_field='atomic_action_segments',
            fps=10,
        )

        dataset = Dataset.from_list([sample])
        dataset = dataset.map(op.process, num_proc=1, with_rank=True)
        res_list = dataset.to_list()

        export_info = res_list[0][Fields.meta].get('lerobot_export', [])
        self.assertEqual(len(export_info), 3)

        for ep in export_info:
            self.assertIn('segment_id', ep)
            self.assertIn('hand_type', ep)
            self.assertGreater(ep['num_frames'], 0)
            self.assertTrue(os.path.exists(ep['parquet_path']))

    def test_segment_export_finalize(self):
        """Full segment pipeline: process + finalize."""
        sample = self._make_segment_sample(n_frames=30, n_segments=2)
        op = ExportToLeRobotMapper(
            output_dir=self.output_dir,
            segment_field='atomic_action_segments',
            fps=10,
            robot_type='egodex_hand',
        )

        dataset = Dataset.from_list([sample])
        dataset = dataset.map(op.process, num_proc=1, with_rank=True)

        ExportToLeRobotMapper.finalize_dataset(
            output_dir=self.output_dir, fps=10, robot_type='egodex_hand',
        )

        with open(os.path.join(self.output_dir, 'meta', 'info.json')) as f:
            info = json.load(f)
        self.assertEqual(info['total_episodes'], 2)
        # Each segment has its own task description
        self.assertEqual(info['total_tasks'], 2)

        # Check episode parquet files
        data_dir = os.path.join(self.output_dir, 'data', 'chunk-000')
        parquets = [f for f in os.listdir(data_dir) if f.endswith('.parquet')]
        self.assertEqual(len(parquets), 2)

        # Check tasks.jsonl has per-segment captions
        with open(os.path.join(self.output_dir, 'meta', 'tasks.jsonl')) as f:
            tasks = [json.loads(line) for line in f if line.strip()]
        task_names = {t['task'] for t in tasks}
        self.assertIn('Pick up object 0', task_names)
        self.assertIn('Pick up object 1', task_names)

    def test_segment_export_pads_bimanual_actions(self):
        import pyarrow.parquet as pq

        sample = self._make_segment_sample(n_frames=6, n_segments=3)
        segments = sample[Fields.meta]["atomic_action_segments"]
        segments[0]["actions"] = [[1.0] * 14, [2.0] * 14]
        segments[1]["actions"] = [[3.0] * 14]
        del segments[2]["actions"]
        op = ExportToLeRobotMapper(output_dir=self.output_dir, segment_field="atomic_action_segments")
        op.process_single(sample)
        # A reused output directory may still contain the previous LIBERO map.
        op._write_modality_json(op.meta_dir)
        op.finalize_dataset(self.output_dir)

        self.assertFalse(os.path.exists(os.path.join(op.meta_dir, "modality.json")))
        with open(os.path.join(op.meta_dir, "info.json")) as f:
            self.assertEqual(json.load(f)["features"]["action"]["shape"], [14])

        data_dir = os.path.join(self.output_dir, "data", "chunk-000")
        actions = [pq.read_table(os.path.join(data_dir, name))["action"].to_pylist() for name in os.listdir(data_dir)]
        self.assertCountEqual(actions, [[[1.0] * 14, [2.0] * 14], [[3.0] * 14, [0.0] * 14], [[0.0] * 14] * 2])

    def test_missing_ffmpeg_raises(self):
        sample = self._make_segment_sample(n_frames=2, n_segments=1)
        op = ExportToLeRobotMapper(output_dir=self.output_dir, segment_field="atomic_action_segments")
        with patch.dict(os.environ, PATH=""), self.assertRaisesRegex(FileNotFoundError, "ffmpeg"):
            op.process_single(sample)

    def test_segment_export_skips_na(self):
        """Segments with N/A caption should be skipped."""
        sample = self._make_segment_sample(n_frames=20, n_segments=2)
        # Mark first segment as N/A
        sample[Fields.meta]['atomic_action_segments'][0]['caption'] = {
            'think': '', 'action': 'N/A'}

        op = ExportToLeRobotMapper(
            output_dir=self.output_dir,
            segment_field='atomic_action_segments',
            fps=10,
        )

        dataset = Dataset.from_list([sample])
        dataset = dataset.map(op.process, num_proc=1, with_rank=True)
        res_list = dataset.to_list()

        export_info = res_list[0][Fields.meta].get('lerobot_export', [])
        self.assertEqual(len(export_info), 1)  # Only seg1 exported
        self.assertEqual(export_info[0]['segment_id'], 1)

    def test_segment_export_frame_index_relative(self):
        """Frame indices in parquet should be segment-relative (0-based)."""
        import pyarrow.parquet as pq

        sample = self._make_segment_sample(n_frames=20, n_segments=1)
        seg = sample[Fields.meta]['atomic_action_segments'][0]
        # Segment covers frames 0-19
        self.assertEqual(seg['start_frame'], 0)

        op = ExportToLeRobotMapper(
            output_dir=self.output_dir,
            segment_field='atomic_action_segments',
            fps=10,
        )

        dataset = Dataset.from_list([sample])
        dataset = dataset.map(op.process, num_proc=1, with_rank=True)
        res_list = dataset.to_list()

        ep = res_list[0][Fields.meta]['lerobot_export'][0]
        table = pq.read_table(ep['parquet_path'])
        df = table.to_pandas()

        # frame_index should be 0-based (segment-relative)
        self.assertEqual(df['frame_index'].tolist()[0], 0)
        self.assertEqual(df['frame_index'].tolist()[-1],
                         len(seg['states']) - 1)

    def test_valid_frame_ids_in_parquet(self):
        """Test that valid_frame_ids are used as frame_index in parquet."""
        import pyarrow.parquet as pq

        # Sparse frame IDs: hand detected at frames 0, 3, 7, 12, 15
        valid_frame_ids = [0, 3, 7, 12, 15]
        sample = self._make_sample(
            self.vid3_path, num_frames=5,
            valid_frame_ids=valid_frame_ids,
        )

        op = ExportToLeRobotMapper(
            output_dir=self.output_dir,
            hand_action_field='hand_action_tags',
            fps=10,
        )

        dataset = Dataset.from_list([sample])
        dataset = dataset.map(op.process, num_proc=1, with_rank=True)
        res_list = dataset.to_list()

        ep = res_list[0][Fields.meta]['lerobot_export'][0]
        table = pq.read_table(ep['parquet_path'])
        df = table.to_pandas()

        # frame_index should match valid_frame_ids
        self.assertEqual(df['frame_index'].tolist(), valid_frame_ids)
        # timestamp should be frame_id / fps
        expected_timestamps = [float(fid) / 10 for fid in valid_frame_ids]
        for actual, expected in zip(df['timestamp'].tolist(), expected_timestamps):
            self.assertAlmostEqual(actual, expected, places=5)

    def test_stream_frames_to_video(self):
        import cv2

        path = os.path.join(self.output_dir, "stream.mp4")
        first = np.zeros((48, 128, 3), dtype=np.uint8)[:, ::2]
        second = np.full((24, 32, 3), 255, dtype=np.uint8)
        with patch.object(exporter.cv2, "imread", side_effect=[first, second]):
            self.assertEqual(ExportToLeRobotMapper._encode_frames_to_video(["a", "b"], path), path)

        cap = cv2.VideoCapture(path)
        try:
            for expected in (0, 255):
                ok, frame = cap.read()
                self.assertTrue(ok)
                self.assertEqual(frame.shape, (48, 64, 3))
                self.assertAlmostEqual(frame.mean(), expected, delta=5)
            self.assertFalse(cap.read()[0])
        finally:
            cap.release()

    def test_corrupt_segment_frame_rejected_without_misalignment(self):
        import cv2
        import pyarrow.parquet as pq

        for corrupt_idx in (0, 1):
            with self.subTest(corrupt_idx=corrupt_idx):
                out_dir = os.path.join(self.output_dir, f"corrupt_{corrupt_idx}")
                os.makedirs(out_dir, exist_ok=True)
                op = ExportToLeRobotMapper(
                    output_dir=out_dir,
                    frame_field="frames",
                    segment_field="segments",
                    fps=10,
                )
                frame_paths = [os.path.join(out_dir, f"{i}.jpg") for i in range(6)]
                for i, fp in enumerate(frame_paths):
                    if i == corrupt_idx:
                        with open(fp, "wb") as f:
                            f.write(b"corrupt")
                    else:
                        self.assertTrue(cv2.imwrite(fp, np.full((64, 64, 3), 40 * i, dtype=np.uint8)))

                bad_seg = {
                    "segment_id": 0,
                    "states": [[i] * 8 for i in range(3)],
                    "actions": [[i] * 7 for i in range(3)],
                    "start_frame": 0,
                    "end_frame": 2,
                    "valid_frame_ids": [0, 1, 2],
                    "caption": {"action": "bad segment"},
                }
                good_seg = {
                    "segment_id": 1,
                    "states": [[10 + i] * 8 for i in range(3)],
                    "actions": [[10 + i] * 7 for i in range(3)],
                    "start_frame": 3,
                    "end_frame": 5,
                    "valid_frame_ids": [3, 4, 5],
                    "caption": {"action": "good segment"},
                }
                res = op.process_single({"frames": frame_paths, Fields.meta: {"segments": [bad_seg, good_seg]}})
                exported = res[Fields.meta]["lerobot_export"]
                self.assertEqual(len(exported), 1)
                self.assertEqual(exported[0]["segment_id"], 1)
                self.assertEqual(len(os.listdir(op.staging_data_dir)), 1)
                self.assertEqual(len(os.listdir(op.staging_meta_dir)), 1)
                self.assertEqual(len(os.listdir(op.staging_video_dir)), 1)

                op.finalize_dataset(out_dir, fps=10)
                table = pq.read_table(os.path.join(out_dir, "data", "chunk-000", "episode_000000.parquet"))
                self.assertEqual(table["frame_index"].to_pylist(), [0, 1, 2])
                cap = cv2.VideoCapture(os.path.join(out_dir, "videos", "chunk-000", "observation.images.image", "episode_000000.mp4"))
                try:
                    decoded_means = []
                    while True:
                        ok, frame = cap.read()
                        if not ok:
                            break
                        decoded_means.append(frame.mean())
                    self.assertEqual(len(decoded_means), 3)
                    for mean_val, expected in zip(decoded_means, (120, 160, 200)):
                        self.assertAlmostEqual(mean_val, expected, delta=8)
                finally:
                    cap.release()

    def test_encode_stops_reading_on_ffmpeg_failure(self):
        path = os.path.join(self.output_dir, "failed.mp4")
        # A frame larger than the pipe forces a write failure when FFmpeg rejects the input rate.
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        paths = ["frame"] * 8
        with (
            patch.object(exporter.cv2, "imread", return_value=frame) as read,
            patch.object(exporter.logger, "warning") as warning,
        ):
            self.assertIsNone(ExportToLeRobotMapper._encode_frames_to_video(paths, path, fps="bad-rate"))
        self.assertLess(read.call_count, len(paths))
        self.assertRegex(warning.call_args.args[0], r"rc=-?[1-9]\d*")
        self.assertIn("bad-rate", warning.call_args.args[0])

    def test_arrow_schema_and_indices_without_pandas(self):
        import pandas as pd
        import pyarrow as pa
        import pyarrow.parquet as pq
        from datasets import Features, Sequence, Value

        op = ExportToLeRobotMapper(output_dir=self.output_dir)
        states = [[1, 2, 3], [4, 5, 6]]
        actions = [[0.25, -1], [1.5, 2]]
        schema = pa.schema(
            [
                ("observation.state", pa.list_(pa.float32(), 3)),
                ("action", pa.list_(pa.float32(), 2)),
                ("timestamp", pa.float32()),
                ("frame_index", pa.int64()),
                ("episode_index", pa.int64()),
                ("index", pa.int64()),
                ("task_index", pa.int64()),
                ("next.done", pa.bool_()),
            ]
        )
        with patch.object(pd.DataFrame, "__init__", side_effect=AssertionError("unexpected DataFrame")):
            for uid, task in (("b", "place"), ("a", "pick"), ("c", "pick")):
                path, length = op._stage_parquet(states, actions, uid, [2, 5])
                self.assertEqual(pq.read_schema(path), schema)
                op._stage_episode_meta(uid, length, task, op._stage_video(self.vid3_path, uid))
            op.finalize_dataset(self.output_dir, chunks_size=2)

        for i, task_index in enumerate([0, 1, 0]):
            path = os.path.join(self.output_dir, "data", f"chunk-{i // 2:03d}", f"episode_{i:06d}.parquet")
            table = pq.read_table(path)
            self.assertEqual(table.schema, schema)
            self.assertNotIn(b"pandas", table.schema.metadata or {})
            self.assertEqual(table["observation.state"].to_pylist(), states)
            self.assertEqual(table["action"].to_pylist(), actions)
            self.assertEqual(table["frame_index"].to_pylist(), [2, 5])
            self.assertEqual(table["episode_index"].to_pylist(), [i, i])
            self.assertEqual(table["task_index"].to_pylist(), [task_index, task_index])
            self.assertEqual(table["index"].to_pylist(), [2 * i, 2 * i + 1])
            self.assertEqual(table["next.done"].to_pylist(), [False, True])

        with open(os.path.join(self.output_dir, "meta", "info.json")) as f:
            features = json.load(f)["features"]
        hf_features = Features.from_arrow_schema(schema)
        for name, size in (("observation.state", 3), ("action", 2)):
            self.assertEqual(features[name]["shape"], [size])
            self.assertEqual(hf_features[name], Sequence(Value("float32"), length=size))

    def test_inconsistent_episode_dimensions(self):
        for dims in ((6, 7), (8, 14)):
            with self.subTest(dims=dims):
                out_dir = tempfile.mkdtemp(dir=self.output_dir)
                op = ExportToLeRobotMapper(output_dir=out_dir)
                for uid, (state_dim, action_dim) in (("a", (8, 7)), ("b", dims)):
                    op._stage_parquet(np.zeros((2, state_dim)), np.zeros((2, action_dim)), uid)
                    op._stage_episode_meta(uid, 2, "pick", op._stage_video(self.vid3_path, uid))
                with self.assertRaisesRegex(ValueError, "state/action dimensions"):
                    op.finalize_dataset(out_dir)
                self.assertFalse(os.path.exists(os.path.join(op.meta_dir, "modality.json")))
                self.assertTrue(os.path.exists(os.path.join(op.staging_video_dir, "a.mp4")))
                self.assertFalse(any(files for _, _, files in os.walk(os.path.join(out_dir, "data"))))


if __name__ == '__main__':
    unittest.main()
