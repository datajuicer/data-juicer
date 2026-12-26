import json
import os
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

import numpy as np
from loguru import logger

from data_juicer.utils.constant import Fields, MetaKeys
from data_juicer.utils.lazy_loader import LazyLoader

from ..base_op import OPERATORS, Mapper

OP_NAME = "export_to_lerobot_mapper"

cv2 = LazyLoader("cv2", "opencv-contrib-python")
pa = LazyLoader("pyarrow", "pyarrow")
pq = LazyLoader("pyarrow.parquet", "pyarrow")

DEFAULT_CHUNKS_SIZE = 1000


@OPERATORS.register_module(OP_NAME)
class ExportToLeRobotMapper(Mapper):
    """Export processed video data to LeRobot v2.0 dataset format (LIBERO-style).

    Designed for Ray distributed execution: each actor writes files
    independently using UUID-based names (no cross-process coordination).
    After all actors finish, call `finalize_dataset()` once to assign
    sequential episode indices, rename files, and generate metadata.

    Processing phase (parallel, per actor):
      staging/
      ├── data/{uuid}.parquet
      ├── videos/{uuid}.mp4
      └── meta/episodes_{uuid}.jsonl

    After finalize_dataset() (single-threaded):
      dataset_dir/
      ├── data/chunk-{NNN}/episode_XXXXXX.parquet
      ├── videos/chunk-{NNN}/observation.images.image/episode_XXXXXX.mp4
      └── meta/
          ├── info.json
          ├── tasks.jsonl
          ├── episodes.jsonl
          └── modality.json (only for the LIBERO layout with 8 state and 7 action dimensions)
    """

    def __init__(
        self,
        output_dir: str = "./lerobot_output",
        hand_action_field: str = "hand_action_tags",
        fps: int = 10,
        robot_type: str = "egodex_hand",
        chunks_size: int = DEFAULT_CHUNKS_SIZE,
        segment_field: str = None,
        frame_field: str = MetaKeys.video_frames,
        *args,
        **kwargs,
    ):
        """
        Initialization method.

        :param output_dir: Root directory for the LeRobot dataset output.
        :param hand_action_field: Meta field with action/state data.
            Used in whole-video mode (segment_field=None).
        :param fps: Frames per second for the dataset.
        :param robot_type: Robot type identifier for info.json.
        :param chunks_size: Max episodes per chunk directory (default 1000).
        :param segment_field: Meta field storing atomic action segments.
            When set, each segment becomes a separate episode with its
            own caption as task description. When None (default), falls
            back to whole-video export via hand_action_field.
        :param frame_field: Sample field with extracted frame image paths.
            Used in segment mode to create per-segment videos.
        """
        super().__init__(*args, **kwargs)
        self.output_dir = output_dir
        self.hand_action_field = hand_action_field
        self.fps = fps
        self.robot_type = robot_type
        self.chunks_size = chunks_size
        self.segment_field = segment_field
        self.frame_field = frame_field

        # Staging directories for parallel-safe writes
        self.staging_data_dir = os.path.join(output_dir, "staging", "data")
        self.staging_video_dir = os.path.join(output_dir, "staging", "videos")
        self.staging_meta_dir = os.path.join(output_dir, "staging", "meta")
        self.meta_dir = os.path.join(output_dir, "meta")
        os.makedirs(self.staging_data_dir, exist_ok=True)
        os.makedirs(self.staging_video_dir, exist_ok=True)
        os.makedirs(self.staging_meta_dir, exist_ok=True)
        os.makedirs(self.meta_dir, exist_ok=True)

    def _stage_video(self, video_source, ep_uuid):
        """Copy or write video to staging with UUID name.

        :param video_source: Video file path (str) or video bytes (bytes).
        :param ep_uuid: Unique episode identifier.
        """
        if isinstance(video_source, bytes):
            dst = os.path.join(self.staging_video_dir, f"{ep_uuid}.mp4")
            if not os.path.exists(dst):
                with open(dst, "wb") as f:
                    f.write(video_source)
        else:
            ext = os.path.splitext(video_source)[1] or ".mp4"
            dst = os.path.join(self.staging_video_dir, f"{ep_uuid}{ext}")
            if not os.path.exists(dst):
                shutil.copy2(video_source, dst)
        return dst

    def _stage_parquet(self, states, actions, ep_uuid, valid_frame_ids=None):
        """Write parquet to staging with UUID name.

        episode_index, index, task_index are placeholders — they will
        be rewritten by finalize_dataset().

        :param valid_frame_ids: Original video frame indices corresponding
            to each state/action row. Used as frame_index so that LeRobot
            can align parquet rows with video frames. Falls back to
            sequential 0..T-1 when not provided.
        """
        T = len(states)
        states_arr = np.asarray(states, dtype=np.float32)
        actions_arr = np.asarray(actions, dtype=np.float32)[:T]
        indices = np.arange(T, dtype=np.int64)
        frame_ids = indices
        if valid_frame_ids is not None and len(valid_frame_ids):
            frame_ids = np.asarray(valid_frame_ids[:T], dtype=np.int64)

        zeros = np.zeros(T, dtype=np.int64)
        table = pa.table(
            {
                "observation.state": pa.FixedSizeListArray.from_arrays(states_arr.ravel(), states_arr.shape[1]),
                "action": pa.FixedSizeListArray.from_arrays(actions_arr.ravel(), actions_arr.shape[1]),
                "timestamp": (frame_ids / self.fps).astype(np.float32),
                "frame_index": frame_ids,
                "episode_index": zeros,
                "index": indices,
                "task_index": zeros,
                "next.done": indices == T - 1,
            }
        )
        path = os.path.join(self.staging_data_dir, f"{ep_uuid}.parquet")
        pq.write_table(table, path)

        return path, T

    def _stage_episode_meta(self, ep_uuid, num_frames, task_desc, video_path):
        """Write per-episode metadata to a UUID-named jsonl fragment.

        Each actor writes its own file — no cross-process contention.
        """
        meta_path = os.path.join(self.staging_meta_dir, f"{ep_uuid}.jsonl")
        if video_path and isinstance(video_path, str):
            video_ext = os.path.splitext(video_path)[1] or ".mp4"
        else:
            video_ext = ".mp4"
        entry = {
            "uuid": ep_uuid,
            "length": num_frames,
            "task": task_desc,
            "video_ext": video_ext,
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    @staticmethod
    def _encode_frames_to_video(frame_paths, output_path, fps=30):
        """Encode a sequence of frame images into an H.264 mp4 video.

        :param frame_paths: List of image file paths.
        :param output_path: Destination mp4 path.
        :param fps: Output video frame rate.
        :return: output_path on success, None on failure.
        """
        if not frame_paths or not frame_paths[0]:
            return None

        first = cv2.imread(frame_paths[0])
        if first is None:
            logger.warning(f"Failed to read frame 0 ({frame_paths[0]}); aborting video encode.")
            return None
        h, w = first.shape[:2]

        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "fast",
            "-crf",
            "23",
            "-movflags",
            "frag_keyframe+empty_moov",
            output_path,
        ]
        try:
            # A file cannot fill a stderr pipe and block FFmpeg while we write stdin.
            with tempfile.TemporaryFile() as stderr:
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=stderr)
                broken_pipe = False
                unreadable_frame = None
                try:
                    # Popen closes stdin and waits even if a write or the final flush fails.
                    with proc:
                        proc.stdin.write(memoryview(np.ascontiguousarray(first, dtype=np.uint8)))
                        for idx, frame_path in enumerate(frame_paths[1:], start=1):
                            img = cv2.imread(frame_path) if frame_path else None
                            if img is None:
                                unreadable_frame = (idx, frame_path)
                                proc.kill()
                                break
                            if img.shape[:2] != (h, w):
                                img = cv2.resize(img, (w, h))
                            proc.stdin.write(memoryview(np.ascontiguousarray(img, dtype=np.uint8)))
                except BrokenPipeError:
                    broken_pipe = True
                if unreadable_frame is not None:
                    idx, bad_path = unreadable_frame
                    logger.warning(f"Failed to read frame {idx} ({bad_path}); aborting video encode.")
                    if os.path.exists(output_path):
                        os.remove(output_path)
                    return None
                if proc.returncode or broken_pipe:
                    stderr.seek(max(0, stderr.tell() - 300))
                    message = stderr.read().decode(errors="replace")
                    logger.warning(f"ffmpeg encode failed (rc={proc.returncode}): {message}")
                    if os.path.exists(output_path):
                        os.remove(output_path)
                    return None
        except FileNotFoundError:
            # A missing encoder would silently drop every segment.
            raise
        except Exception as e:
            logger.warning(f"ffmpeg encode error: {e}")
            if os.path.exists(output_path):
                os.remove(output_path)
            return None

        return output_path if os.path.exists(output_path) else None

    def _get_frame_paths(self, sample):
        """Get flat list of frame image paths from sample."""
        frame_data = sample.get(self.frame_field, [])
        if not frame_data:
            # Also check inside meta
            frame_data = sample.get(Fields.meta, {}).get(self.frame_field, [])
        # Unwrap nested list from reassembly: [[frames]] → [frames]
        if isinstance(frame_data, list) and frame_data and isinstance(frame_data[0], list):
            frame_data = frame_data[0]
        return frame_data

    def process_single(self, sample=None, rank=None):
        if Fields.meta not in sample:
            return sample

        if self.segment_field:
            return self._process_segments(sample)
        return self._process_whole_video(sample)

    def _process_segments(self, sample):
        """Per-segment export: each atomic action segment → one episode.

        Each segment's VLM caption becomes the episode's task description.
        A segment video is created from the extracted frame images.
        """
        meta = sample.get(Fields.meta, {})
        segments = meta.get(self.segment_field, [])
        if not segments:
            logger.warning("No segments found, skipping export.")
            sample[Fields.meta]["lerobot_export"] = []
            return sample

        all_frames = self._get_frame_paths(sample)
        exported_episodes = []
        sample_action_dim = next((len(row) for seg in segments for row in (seg.get("actions") or []) if row), 7)

        for seg in segments:
            states = seg.get("states", [])
            actions = seg.get("actions") or []

            if len(states) < 2:
                continue

            # Keep recorded actions and pad only the missing tail.
            if len(actions) < len(states):
                action_dim = len(actions[0]) if actions else sample_action_dim
                actions = actions + [[0.0] * action_dim] * (len(states) - len(actions))

            # Task description from VLM caption
            caption = seg.get("caption", {})
            if isinstance(caption, dict):
                task_desc = caption.get("action", "")
            else:
                task_desc = str(caption) if caption else ""

            # Skip segments explicitly marked as no action
            if task_desc == "N/A":
                continue

            # Fallback description when caption is empty
            if not task_desc:
                hand = seg.get("hand_type", "hand")
                task_desc = f"{hand} hand action"

            # Frame range and valid IDs
            start = seg.get("start_frame", 0)
            end = seg.get("end_frame", len(all_frames) - 1)
            valid_fids = seg.get("valid_frame_ids", list(range(start, end + 1)))
            # Convert to segment-relative frame indices (0-based)
            seg_relative_fids = [fid - start for fid in valid_fids]

            ep_uuid = uuid.uuid4().hex

            # Create segment video from frame images before staging parquet or
            # metadata so unreadable frames cannot shift timestamps relative to rows.
            video_dst = None
            if all_frames:
                expected_span = end - start + 1
                if start < 0 or expected_span <= 0 or end >= len(all_frames):
                    logger.warning(
                        f"Segment frame range [{start}, {end}] out of bounds for "
                        f"{len(all_frames)} frames; skipping segment."
                    )
                    continue
                seg_frame_paths = all_frames[start : end + 1]
                if not all(seg_frame_paths):
                    logger.warning(f"Segment [{start}, {end}] contains empty frame path; skipping segment.")
                    continue
                video_path = os.path.join(self.staging_video_dir, f"{ep_uuid}.mp4")
                video_dst = self._encode_frames_to_video(seg_frame_paths, video_path, self.fps)
                if video_dst is None:
                    logger.warning(f"Failed to encode video for segment [{start}, {end}]; skipping segment.")
                    continue

            # Stage parquet
            parquet_path, num_frames = self._stage_parquet(states, actions, ep_uuid, seg_relative_fids)

            # Stage metadata
            self._stage_episode_meta(ep_uuid, num_frames, task_desc, video_dst)

            exported_episodes.append(
                {
                    "uuid": ep_uuid,
                    "parquet_path": parquet_path,
                    "video_path": video_dst,
                    "num_frames": num_frames,
                    "segment_id": seg.get("segment_id", -1),
                    "hand_type": seg.get("hand_type", "unknown"),
                }
            )

        sample[Fields.meta]["lerobot_export"] = exported_episodes
        return sample

    def _process_whole_video(self, sample):
        """Original whole-video export: one video → one episode."""
        action_data_list = sample[Fields.meta].get(self.hand_action_field, [])
        if not action_data_list:
            logger.warning("No hand action data found, skipping export.")
            return sample

        # Get task description from text field
        task_desc = sample.get(self.text_key, "")
        if not task_desc:
            task_desc = "manipulate object"

        # Get video sources (paths or bytes)
        video_sources = sample.get(self.video_key, [])

        # Track export results
        exported_episodes = []

        for video_idx, video_action_data in enumerate(action_data_list):
            # Support both old format (flat dict) and new format
            # (dict keyed by hand_type).
            if "states" in video_action_data:
                action_data = video_action_data
            else:
                action_data = {}
                for ht in ["right", "left"]:
                    hand_entry = video_action_data.get(ht, {})
                    if hand_entry.get("states", []):
                        action_data = hand_entry
                        break

            states = action_data.get("states", [])
            actions = action_data.get("actions", [])
            valid_frame_ids = action_data.get("valid_frame_ids", None)

            if len(states) < 2:
                continue

            # Generate a unique ID for this episode — no coordination
            ep_uuid = uuid.uuid4().hex

            # Write parquet to staging (use valid_frame_ids as frame_index)
            parquet_path, num_frames = self._stage_parquet(states, actions, ep_uuid, valid_frame_ids)

            # Copy/write video to staging (supports both path and bytes)
            video_dst = None
            if video_idx < len(video_sources):
                video_dst = self._stage_video(video_sources[video_idx], ep_uuid)

            # Write episode metadata fragment
            self._stage_episode_meta(ep_uuid, num_frames, task_desc, video_dst)

            exported_episodes.append(
                {
                    "uuid": ep_uuid,
                    "parquet_path": parquet_path,
                    "video_path": video_dst,
                    "num_frames": num_frames,
                }
            )

        sample[Fields.meta]["lerobot_export"] = exported_episodes
        return sample

    @staticmethod
    def _write_modality_json(meta_dir):
        """Write modality.json following StarVLA LIBERO convention."""
        modality = {
            "state": {
                "x": {"start": 0, "end": 1},
                "y": {"start": 1, "end": 2},
                "z": {"start": 2, "end": 3},
                "roll": {"start": 3, "end": 4},
                "pitch": {"start": 4, "end": 5},
                "yaw": {"start": 5, "end": 6},
                "pad": {"start": 6, "end": 7},
                "gripper": {"start": 7, "end": 8},
            },
            "action": {
                "x": {"start": 0, "end": 1},
                "y": {"start": 1, "end": 2},
                "z": {"start": 2, "end": 3},
                "roll": {"start": 3, "end": 4},
                "pitch": {"start": 4, "end": 5},
                "yaw": {"start": 5, "end": 6},
                "gripper": {"start": 6, "end": 7},
            },
            "video": {
                "primary_image": {
                    "original_key": "observation.images.image",
                },
            },
            "annotation": {
                "human.action.task_description": {
                    "original_key": "task_index",
                },
            },
        }
        path = os.path.join(meta_dir, "modality.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(modality, f, indent=4)

    @staticmethod
    def _probe_video_resolution(video_base_dir):
        """Probe the first video file to get resolution and codec info."""
        if not os.path.exists(video_base_dir):
            raise ValueError(f"Video directory {video_base_dir} does not exist.")

        # Find the first video file
        video_path = None
        for root, _dirs, files in os.walk(video_base_dir):
            for f in sorted(files):
                if f.endswith((".mp4", ".avi", ".mkv")):
                    video_path = os.path.join(root, f)
                    break
            if video_path:
                break

        if not video_path:
            raise ValueError("No video files found.")

        defaults = {
            "width": 0,
            "height": 0,
            "channels": 3,
            "codec": "av1",
            "pix_fmt": "yuv420p",
        }

        try:
            cap = cv2.VideoCapture(video_path)
            if cap.isOpened():
                defaults["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                defaults["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                ret, frame = cap.read()
                if ret and frame is not None:
                    defaults["channels"] = frame.shape[2] if frame.ndim == 3 else 1
                cap.release()
        except Exception:
            pass

        try:
            import subprocess

            result = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "quiet",
                    "-print_format",
                    "json",
                    "-show_streams",
                    "-select_streams",
                    "v:0",
                    video_path,
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode == 0:
                import json as _json

                probe = _json.loads(result.stdout)
                if probe.get("streams"):
                    stream = probe["streams"][0]
                    defaults["codec"] = stream.get("codec_name", defaults["codec"])
                    pix_fmt = stream.get("pix_fmt", defaults["pix_fmt"])
                    defaults["pix_fmt"] = pix_fmt
                    # Infer channels from pix_fmt
                    if "gray" in pix_fmt:
                        defaults["channels"] = 1
                    elif "a" in pix_fmt and pix_fmt not in ("yuv420p", "yuvj420p"):
                        defaults["channels"] = 4
                    else:
                        defaults["channels"] = 3
        except Exception:
            pass

        return defaults

    @staticmethod
    def finalize_dataset(output_dir, fps=10, robot_type="egodex_hand", chunks_size=DEFAULT_CHUNKS_SIZE):
        """Merge staged files into final LeRobot dataset structure.

        Must be called ONCE after all Ray actors have finished.
        This is single-threaded — no concurrency issues.
        The StarVLA LIBERO map in `meta/modality.json` is only valid for
        8-dimensional states and 7-dimensional actions.

        Steps:
          1. Collect all episode metadata fragments from staging
          2. Sort by UUID for deterministic ordering
          3. Assign sequential episode_index (0, 1, 2, ...)
          4. Rewrite parquet files with correct episode_index / index
          5. Move video files to chunk directories
          6. Write episodes.jsonl, tasks.jsonl, info.json
          7. Clean up staging directory
        """
        staging_dir = os.path.join(output_dir, "staging")
        staging_data = os.path.join(staging_dir, "data")
        staging_video = os.path.join(staging_dir, "videos")
        staging_meta = os.path.join(staging_dir, "meta")
        meta_dir = os.path.join(output_dir, "meta")

        # 1. Collect all episode metadata fragments
        episodes = []
        if os.path.exists(staging_meta):
            for fname in sorted(os.listdir(staging_meta)):
                if not fname.endswith(".jsonl"):
                    continue
                fpath = os.path.join(staging_meta, fname)
                with open(fpath, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            episodes.append(json.loads(line))

        if not episodes:
            logger.warning("No staged episodes found. Nothing to finalize.")
            return

        # 2. Sort for deterministic ordering
        episodes.sort(key=lambda e: e["uuid"])

        # 3. Check all schemas before publishing any episode files.
        feature_dims = None
        task_to_index = {}
        global_frame_offset = 0

        for ep_idx, ep in enumerate(episodes):
            ep_uuid = ep["uuid"]
            schema = pq.read_schema(os.path.join(staging_data, f"{ep_uuid}.parquet"))
            dims = (schema.field("observation.state").type.list_size, schema.field("action").type.list_size)
            if feature_dims is not None and feature_dims != dims:
                raise ValueError(f"Episode {ep_uuid} has state/action dimensions {dims}, expected {feature_dims}")
            feature_dims = dims

            ep["episode_index"] = ep_idx
            ep["global_frame_offset"] = global_frame_offset
            global_frame_offset += ep["length"]

            task = ep["task"]
            if task not in task_to_index:
                task_to_index[task] = len(task_to_index)
            ep["task_index"] = task_to_index[task]

        total_episodes = len(episodes)
        total_frames = global_frame_offset
        total_chunks = max(1, (total_episodes + chunks_size - 1) // chunks_size)

        # 4. Create chunk directories
        for chunk_idx in range(total_chunks):
            chunk_name = f"chunk-{chunk_idx:03d}"
            os.makedirs(os.path.join(output_dir, "data", chunk_name), exist_ok=True)
            os.makedirs(os.path.join(output_dir, "videos", chunk_name, "observation.images.image"), exist_ok=True)

        # 5. Process each episode: rewrite parquet, move video
        for ep in episodes:
            ep_uuid = ep["uuid"]
            ep_idx = ep["episode_index"]
            chunk_name = f"chunk-{ep_idx // chunks_size:03d}"
            src_parquet = os.path.join(staging_data, f"{ep_uuid}.parquet")
            table = pq.read_table(src_parquet)

            # Global row indices are independent of source video frame IDs.
            offset = ep["global_frame_offset"]
            for name, values in (
                ("episode_index", np.full(len(table), ep_idx, dtype=np.int64)),
                ("task_index", np.full(len(table), ep["task_index"], dtype=np.int64)),
                ("index", np.arange(offset, offset + len(table), dtype=np.int64)),
            ):
                table = table.set_column(table.schema.get_field_index(name), name, pa.array(values))

            dst_parquet = os.path.join(output_dir, "data", chunk_name, f"episode_{ep_idx:06d}.parquet")
            pq.write_table(table, dst_parquet)

        # Keep staged videos intact until all episodes have compatible schemas.
        total_videos = 0
        for ep in episodes:
            ep_uuid = ep["uuid"]
            ep_idx = ep["episode_index"]
            chunk_name = f"chunk-{ep_idx // chunks_size:03d}"
            # Move video file
            video_ext = ep.get("video_ext", ".mp4")
            src_video = os.path.join(staging_video, f"{ep_uuid}{video_ext}")
            if os.path.exists(src_video):
                dst_video = os.path.join(
                    output_dir, "videos", chunk_name, "observation.images.image", f"episode_{ep_idx:06d}{video_ext}"
                )
                shutil.move(src_video, dst_video)
                total_videos += 1

        # 6. Write episodes.jsonl
        episodes_path = os.path.join(meta_dir, "episodes.jsonl")
        with open(episodes_path, "w", encoding="utf-8") as f:
            for ep in episodes:
                entry = {
                    "episode_index": ep["episode_index"],
                    "length": ep["length"],
                    "task": ep["task"],
                }
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        # 7. Write tasks.jsonl
        tasks_path = os.path.join(meta_dir, "tasks.jsonl")
        with open(tasks_path, "w", encoding="utf-8") as f:
            for task, idx in sorted(task_to_index.items(), key=lambda x: x[1]):
                f.write(json.dumps({"task_index": idx, "task": task}, ensure_ascii=False) + "\n")

        # 8. Probe video resolution
        video_base_dir = os.path.join(output_dir, "videos")
        video_info = ExportToLeRobotMapper._probe_video_resolution(video_base_dir)

        # 9. Write feature metadata for the validated layout
        state_dim, action_dim = feature_dims
        if feature_dims == (8, 7):
            ExportToLeRobotMapper._write_modality_json(meta_dir)
        else:
            (Path(meta_dir) / "modality.json").unlink(missing_ok=True)
            logger.warning(
                f"Skipping LIBERO modality.json for state/action dimensions {feature_dims}, expected (8, 7)."
            )

        features = {
            "observation.state": {
                "dtype": "float32",
                "shape": [state_dim],
            },
            "action": {
                "dtype": "float32",
                "shape": [action_dim],
            },
            "observation.images.image": {
                "dtype": "video",
                "shape": [
                    video_info["height"],
                    video_info["width"],
                    video_info["channels"],
                ],
                "names": ["height", "width", "channels"],
                "info": {
                    "video.height": video_info["height"],
                    "video.width": video_info["width"],
                    "video.channels": video_info["channels"],
                    "video.codec": video_info["codec"],
                    "video.pix_fmt": video_info["pix_fmt"],
                    "video.is_depth_map": False,
                    "video.fps": fps,
                    "has_audio": False,
                },
            },
            "timestamp": {
                "dtype": "float32",
                "shape": [1],
                "names": None,
            },
            "next.done": {"dtype": "bool", "shape": [1], "names": None},
            "frame_index": {
                "dtype": "int64",
                "shape": [1],
                "names": None,
            },
            "episode_index": {
                "dtype": "int64",
                "shape": [1],
                "names": None,
            },
            "index": {
                "dtype": "int64",
                "shape": [1],
                "names": None,
            },
            "task_index": {
                "dtype": "int64",
                "shape": [1],
                "names": None,
            },
        }

        info = {
            "codebase_version": "v2.0",
            "robot_type": robot_type,
            "total_episodes": total_episodes,
            "total_frames": total_frames,
            "total_tasks": len(task_to_index),
            "total_videos": total_videos,
            "total_chunks": total_chunks,
            "chunks_size": chunks_size,
            "fps": fps,
            "splits": {"train": f"0:{total_episodes}"},
            "data_path": "data/chunk-{episode_chunk:03d}/" "episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/" "{video_key}/episode_{episode_index:06d}.mp4",
            "features": features,
        }

        info_path = os.path.join(meta_dir, "info.json")
        with open(info_path, "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2, ensure_ascii=False)

        # 10. Clean up staging directory
        shutil.rmtree(staging_dir, ignore_errors=True)

        logger.info(
            f"LeRobot dataset finalized: {total_episodes} episodes, "
            f"{total_frames} frames, {len(task_to_index)} tasks, "
            f"{total_chunks} chunks"
        )
