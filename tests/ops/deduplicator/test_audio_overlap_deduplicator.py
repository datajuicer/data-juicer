import hashlib
import inspect
import shutil
import subprocess
import tempfile
import unittest
import wave
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from data_juicer.core.data import NestedDataset
from data_juicer.ops.base_op import OPERATORS
from data_juicer.ops.deduplicator import AudioOverlapDeduplicator
from data_juicer.ops.deduplicator import _audio_overlap_fingerprint as kernel
from data_juicer.ops.deduplicator.audio_overlap_deduplicator import (
    _TEMP_FP_COL,
    OP_NAME,
)
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

SR = 16000
AUDIT = "audio_overlap_audit"
SHIFT = 5.317


def _speech(seed, duration):
    """Vary the syllables while keeping pitch range and formant centers fixed."""
    rng = np.random.default_rng(seed)
    x = np.zeros(round(duration * SR), np.float32)
    pos = 0
    while pos < len(x):
        n = min(len(x) - pos, int(rng.uniform(0.18, 0.43) * SR))
        t = np.arange(n) / n
        pitch = 130 * rng.uniform(0.9, 1.1) * (1 + rng.uniform(-0.12, 0.12) * t)
        phase = 2 * np.pi * pitch.cumsum() / SR
        y = rng.normal(0, 0.03, n)
        for center in (550, 1450, 2590):
            harmonic = round(center * rng.uniform(0.75, 1.25) / pitch[0])
            y += (1 - t) * np.sin(phase * harmonic) + t * np.sin(phase * (harmonic + 1))
        x[pos : pos + n] = 0.16 * y * np.minimum(1, np.minimum(t, 1 - t) * 6)
        pos += n + int(rng.uniform(0.01, 0.12) * SR)
    return x


def _write(path, samples, rate=SR, width=2):
    scale = 1 << (8 * width - 1)
    integers = np.rint(samples * scale).clip(-scale, scale - 1).astype("<i4")
    if width == 1:
        integers += 128
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1 if samples.ndim == 1 else samples.shape[1], width, rate, 0, "NONE", ""))
        stream.writeframes(integers.ravel().view("u1").reshape(-1, 4)[:, :width].tobytes())
    return str(path)


def _dataset(*audios):
    return NestedDataset.from_dict({"id": [f"row-{i}" for i in range(len(audios))], "audios": list(audios)})


class AudioOverlapDeduplicatorTest(DataJuicerTestCaseBase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)
        cls.x = _speech(17, 30)
        cls.clip = cls.x[round(SHIFT * SR) : round((SHIFT + 13) * SR)]
        cls.source = _write(cls.root / "source.wav", cls.x)
        cls.target = _write(cls.root / "clip.wav", cls.clip)
        cls.other = _speech(28, 18)

    def _check_crop(self, path):
        result, _ = AudioOverlapDeduplicator().process(_dataset([self.source], [path]))
        matches = result[1][AUDIT]["matches"]
        self.assertEqual(len(matches), 1)
        match = matches[0]
        self.assertAlmostEqual(match["offset_sec"], -SHIFT, delta=0.1)
        self.assertAlmostEqual(match["source_start_sec"], SHIFT, delta=0.2)
        self.assertAlmostEqual(match["source_end_sec"], SHIFT + 13, delta=0.2)
        self.assertAlmostEqual(match["target_start_sec"], 0, delta=0.2)
        self.assertAlmostEqual(match["target_end_sec"], 13, delta=0.2)
        self.assertGreaterEqual(match["target_coverage"], 0.95)
        self.assertGreaterEqual(match["matched_landmarks"], 10)
        self.assertGreaterEqual(match["spectral_correlation"], 0.5)

    def test_fractional_shift_and_transforms(self):
        self._check_crop(self.target)
        for rate in (8000, 22050):
            y = np.interp(np.arange(rate * 13) * SR / rate, np.arange(len(self.clip)), self.clip)
            self._check_crop(_write(self.root / f"clip{rate}.wav", y, rate))
        for gain in (-10, 6):
            self._check_crop(_write(self.root / f"gain{gain}.wav", self.clip * 10 ** (gain / 20)))
        stereo = np.column_stack([self.clip, self.clip * 0.3])
        self._check_crop(_write(self.root / "stereo.wav", stereo))
        self._check_crop(_write(self.root / "quantized.wav", self.clip, width=1))
        noise = np.random.default_rng(18).normal(0, np.sqrt(np.mean(self.clip**2)) / 10, self.clip.size)
        self._check_crop(_write(self.root / "noisy.wav", self.clip + noise))

    @unittest.skipUnless(shutil.which("afconvert") or shutil.which("ffmpeg"), "No local lossy encoder")
    def test_real_lossy_codec(self):
        out = self.root / "roundtrip.wav"
        if shutil.which("afconvert"):
            encoded = self.root / "clip.m4a"
            subprocess.run(
                ["afconvert", "-f", "m4af", "-d", "aac@44100", "-b", "80000", self.target, encoded], check=True
            )
            subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", encoded, out], check=True)
            # Python <3.12 wave only understands the standard PCM format tag.
            with out.open("r+b") as stream:
                header = stream.read(60)
                if header[20:22] == b"\xfe\xff":
                    self.assertEqual(header[44:48], b"\x01\x00\x00\x00")
                    stream.seek(20)
                    stream.write(b"\x01\x00")
        else:
            encoded = self.root / "clip.mp3"
            for src, dst in [(self.target, encoded), (encoded, out)]:
                subprocess.run(["ffmpeg", "-v", "error", "-i", src, dst], check=True)
        self._check_crop(str(out))

    def test_audit_run_source_ids_and_trace(self):
        ds = _dataset([], [self.source], [self.target])
        op = AudioOverlapDeduplicator(source_id_key="id", num_proc=1)
        mapped = op.run(ds, reduce=False)
        self.assertEqual(mapped[0][_TEMP_FP_COL], [])
        self.assertIsInstance(mapped[1][_TEMP_FP_COL][0], bytes)
        result, pairs = op.process(mapped, show_num=1)
        self.assertEqual(result.select_columns(ds.column_names).to_list(), ds.to_list())
        self.assertNotIn(_TEMP_FP_COL, result.column_names)
        self.assertEqual(list(pairs.values()), [[ds[1], ds[2]]])
        self.assertTrue(result[2][AUDIT]["removed_eligible"])
        self.assertEqual(result[2][AUDIT]["matches"][0]["source_doc_id"], "row-1")
        self.assertEqual(op.run(result).to_list(), result.to_list())
        self.assertEqual(op.last_run_stats["removed_rows"], 0)

    def test_multiprocessing_parity(self):
        ds = _dataset([], [self.source], [self.target], [self.target, self.source])
        single = AudioOverlapDeduplicator(num_proc=1)
        multi = AudioOverlapDeduplicator(num_proc=2)
        expected = single.run(ds)
        self.assertTrue(expected[2][AUDIT]["matches"])
        self.assertEqual(multi.run(ds).to_list(), expected.to_list())
        self.assertEqual(multi.last_run_stats, single.last_run_stats)

    def test_flat_spectrum_has_no_peaks(self):
        time, freq = kernel._spectral_peaks(np.zeros((16, 32)), kernel.FingerprintConfig())
        self.assertEqual((time.size, freq.size), (0, 0))

    def test_silence_noise_steady_tone_and_same_speaker(self):
        quiet = np.random.default_rng(42).normal(0, 10 ** (-65 / 20), 15 * SR)
        tone = 0.5 * np.sin(2 * np.pi * 440 * np.arange(15 * SR) / SR)
        paths = [
            _write(self.root / f"neg{i}.wav", y) for i, y in enumerate([np.zeros_like(quiet), quiet, tone, self.other])
        ]
        ds = _dataset([self.source], *[[path] for path in paths], [paths[2]], [paths[0]])
        rows, _ = AudioOverlapDeduplicator().process(ds)
        self.assertFalse(any(row[AUDIT]["matches"] for row in rows))
        for i in (1, 2):
            self.assertGreater(rows[i][AUDIT]["suppressed_counts"]["silence_frames"], 0)
        self.assertGreater(rows[3][AUDIT]["suppressed_counts"]["repetitive_landmarks"], 0)

    def test_short_intro_ubiquitous_and_fanout(self):
        intro = _write(self.root / "intro.wav", np.r_[self.x[: 3 * SR], self.other])
        rows, _ = AudioOverlapDeduplicator().process(_dataset([self.source], [intro]))
        self.assertEqual(rows[1][AUDIT]["matches"], [])
        copies = _dataset(*[[self.target]] * 5)
        op = AudioOverlapDeduplicator(max_landmark_df=3)
        rows, _ = op.process(copies)
        self.assertGreater(op.last_run_stats["suppressed_ubiquitous_landmarks"], 0)
        self.assertGreater(op.last_run_stats["suppressed_ubiquitous_postings"], 0)
        for row in rows:
            self.assertGreater(row[AUDIT]["suppressed_counts"]["ubiquitous_landmarks"], 0)
            self.assertEqual(row[AUDIT]["matches"], [])
        op = AudioOverlapDeduplicator(max_candidates_per_target=1)
        rows, _ = op.process(copies)
        self.assertEqual(rows[4][AUDIT]["matches"][0]["source_doc_idx"], 0)
        self.assertEqual(rows[4][AUDIT]["suppressed_counts"]["candidate_truncations"], 3)
        self.assertEqual(op.last_run_stats["candidate_truncations"], 6)

    def test_remove_retains_partial_multi_audio_and_files(self):
        partial = _write(
            self.root / "partial.wav", np.r_[self.other[: 6 * SR], self.clip[: 12 * SR], self.other[6 * SR : 12 * SR]]
        )
        ds = _dataset([self.source], [self.target], [partial], [self.target, self.target], [])
        paths = [Path(p) for p in (self.source, self.target, partial)]
        before = [hashlib.sha256(path.read_bytes()).digest() for path in paths]
        op = AudioOverlapDeduplicator(action="remove", num_proc=1)
        result = op.run(ds)
        self.assertEqual(result["id"][:], ["row-0", "row-2", "row-3", "row-4"])
        self.assertEqual(op.last_run_stats["removed_rows"], 1)
        self.assertAlmostEqual(result[1][AUDIT]["matches"][0]["target_coverage"], 0.5, delta=0.04)
        self.assertEqual({m["target_audio_idx"] for m in result[2][AUDIT]["matches"]}, {0, 1})
        self.assertFalse(result[2][AUDIT]["removed_eligible"])
        self.assertEqual(before, [hashlib.sha256(path.read_bytes()).digest() for path in paths])

    def test_no_transitive_deletion(self):
        op = AudioOverlapDeduplicator(action="remove", audit_field=None)
        result, pairs = op.process(_dataset([self.target], [self.target], [self.target]), show_num=2)
        self.assertEqual(result.to_list(), _dataset([self.target]).to_list())
        self.assertEqual([p[0]["id"] for p in pairs.values()], ["row-0", "row-0"])
        full = kernel.VerifiedOverlap(0, 12, 0, 12, 0, 12, 1, 60, 1)
        keep, records, sources = kernel.resolve_overlaps_and_audit(
            [1, 1, 1], [0, 1, 2], [0, 0, 0], [(0, 1, full), (1, 2, full)], "remove", 0.95
        )
        self.assertEqual(keep, [True, False, True])
        self.assertEqual(sources, {1: 0})
        self.assertFalse(records[2]["removed_eligible"])

    def test_scratch_cleanup_and_metrics(self):
        ds = _dataset([self.source], [self.target])
        with tempfile.TemporaryDirectory() as parent:
            op = AudioOverlapDeduplicator(temp_dir=parent)
            op.process(ds)
            self.assertGreater(op.last_run_stats["index_disk_bytes"], 0)
            self.assertGreater(op.last_run_stats["peak_scratch_bytes"], op.last_run_stats["index_disk_bytes"])
            self.assertEqual(list(Path(parent).iterdir()), [])
            for name in ("_spill", "verify_contiguous_overlap"):
                with patch.object(kernel, name, side_effect=RuntimeError("Injected failure")):
                    with self.assertRaisesRegex(RuntimeError, "Injected"):
                        op.process(ds)
                self.assertEqual(list(Path(parent).iterdir()), [])

    def test_empty_singleton_missing_and_inline_audio(self):
        op = AudioOverlapDeduplicator(num_proc=1)
        for ds in (_dataset(), NestedDataset.from_list([{"text": "no audio"}]), _dataset([])):
            result = op.run(ds)
            self.assertEqual(len(result), len(ds))
            self.assertIn(AUDIT, result.column_names)
            self.assertEqual(op.last_run_stats["num_tracks"], 0)
        self.assertEqual(op.compute_hash({})[_TEMP_FP_COL], [])
        self.assertEqual(op.compute_hash({"audios": []})[_TEMP_FP_COL], [])
        blob = op.compute_hash({"audios": [{"array": [0.0] * 8000, "sampling_rate": 8000}]})[_TEMP_FP_COL][0]
        single, _ = op.process(NestedDataset.from_dict({_TEMP_FP_COL: [[blob]], "audios": [[]]}))
        self.assertGreater(single[0][AUDIT]["suppressed_counts"]["silence_frames"], 0)
        self.assertEqual(single[0][AUDIT]["matches"], [])
        result = op.run(NestedDataset.from_dict({"audios": [[self.source], [self.target]]}))
        self.assertEqual(len(result[1][AUDIT]["matches"]), 1)

    def test_pcm_widths_arrays_and_lazy_fallback(self):
        x = np.array([-0.75, 0, 0.25, 0.75])
        for width in (1, 2, 3, 4):
            path = _write(self.root / f"pcm{width}.wav", x, width=width)
            samples, duration = kernel.load_audio_mono({"path": Path(path)}, SR)
            np.testing.assert_array_equal(samples, x)
            self.assertEqual(duration, 4 / SR)
        for stereo in (np.stack([x, x]), np.column_stack([x, x])):
            y, _ = kernel.load_audio_mono({"array": stereo, "sampling_rate": SR}, SR)
            np.testing.assert_array_equal(y, x)
        path = self.root / "other.ogg"
        with self.assertRaises(FileNotFoundError):
            kernel.load_audio_mono(path, SR)
        path.write_bytes(b"OggS")
        with patch("data_juicer.utils.lazy_loader.LazyLoader.check_packages") as install:
            with patch("data_juicer.utils.mm_utils.load_audio", return_value=(x, SR)) as fallback:
                y, _ = kernel.load_audio_mono(path, SR)
                fallback.assert_called_once_with(str(path), sampling_rate=None)
                np.testing.assert_array_equal(y, x)
            with patch("data_juicer.utils.mm_utils.load_audio", side_effect=ImportError):
                with self.assertRaisesRegex(RuntimeError, "other.ogg"):
                    kernel.load_audio_mono(path, SR)
            install.assert_not_called()

    def test_chunk_independence_serialization_and_disk_sizes(self):
        cfg = kernel.FingerprintConfig()
        x, duration = kernel.load_audio_mono(self.target, cfg.sample_rate)
        fp = kernel.extract_fingerprint_from_waveform(x, duration, cfg)
        blob = kernel.serialize_fingerprint(fp)
        with patch.object(kernel, "_FRAME_CHUNK", 51):
            chunked = kernel.extract_fingerprint_from_waveform(x, duration, cfg)
        self.assertEqual(kernel.serialize_fingerprint(chunked), blob)
        self.assertEqual(kernel.serialize_fingerprint(kernel.deserialize_fingerprint(blob)), blob)
        for invalid in (b"x", blob[:-1], b"bad!" + blob[4:]):
            with self.assertRaises(ValueError):
                kernel.deserialize_fingerprint(invalid)
        self.assertEqual(
            [dt.itemsize for dt in (kernel.POSTING_DTYPE, kernel.TRACK_LANDMARK_DTYPE, kernel.VOTE_DTYPE)], [16, 16, 12]
        )
        with kernel.DiskAudioOverlapIndex(cfg) as index:
            for i in (0, 1):
                index.add_track(i, 0, fp)
            self.assertEqual(len(index.find_overlaps()), 1)
            self.assertEqual(index.index_disk_bytes, 2 * len(fp.landmarks) * 16)
            self.assertEqual(index.peak_scratch_bytes, sum(p.stat().st_size for p in index.scratch_dir.iterdir()))
        self.assertFalse(index.scratch_dir.exists())

    def test_offset_window_same_row_and_signed_votes(self):
        cfg = kernel.FingerprintConfig(min_matched_landmarks=4)
        votes = np.array([(0, 1, v) for v in (-12, -12, -8, -8)], kernel.VOTE_DTYPE)
        self.assertEqual(kernel.reduce_top_candidates(votes, cfg), ([(0, 1, -10)], {}))
        postings = np.array([(1, 0, 100), (1, 1, 30), (1, 2, 50)], kernel.POSTING_DTYPE)
        with patch.object(kernel, "_BUFFER_SIZE", 1):
            blocks = list(kernel.emit_offset_votes(postings, [1, 0, 0]))
        self.assertEqual(np.concatenate(blocks).tolist(), [(1, 0, 70), (2, 0, 50)])

    def test_half_frame_offset_at_track_boundaries(self):
        cfg = kernel.FingerprintConfig()
        landmarks = np.array([(i, t, t + 18) for i, t in enumerate(range(0, 400, 20))], kernel.TRACK_LANDMARK_DTYPE)
        # Moving half the pairs by one frame gives a half-frame median in either direction.
        shifted = landmarks.copy()
        shifted["frame"][1::2] += 1
        shifted["target_frame"][1::2] += 1
        env = np.random.default_rng(7).integers(-20, 20, size=(400, cfg.num_subbands), dtype=np.int8)
        a = kernel.AudioFingerprint(12.8, 400, 0, 0, landmarks, env, np.ones(400, bool))
        b = replace(a, landmarks=shifted)
        for src, dst, frames in ((a, b, 0.5), (b, a, -0.5)):
            with self.subTest(frames=frames):
                match = kernel.verify_contiguous_overlap(src, dst, 0, cfg)
                self.assertIsNotNone(match)
                self.assertAlmostEqual(match.offset_sec, frames * cfg.hop_length / cfg.sample_rate, delta=1e-9)
                self.assertAlmostEqual(match.overlap_duration_sec, 12.8 - abs(match.offset_sec), delta=1e-9)
                self.assertAlmostEqual(match.target_start_sec - match.source_start_sec, match.offset_sec, delta=1e-9)
                self.assertAlmostEqual(match.target_end_sec - match.source_end_sec, match.offset_sec, delta=1e-9)
                target_span = match.target_end_sec - match.target_start_sec
                source_span = match.source_end_sec - match.source_start_sec
                self.assertAlmostEqual(target_span, match.overlap_duration_sec, delta=1e-9)
                self.assertAlmostEqual(source_span, match.overlap_duration_sec, delta=1e-9)

    def test_cluster_gaps_repeated_anchors_and_uncorrelated_envelope(self):
        cfg = kernel.FingerprintConfig()
        fp = kernel.extract_audio_fingerprint(self.target, cfg)
        self.assertIsNone(kernel.verify_contiguous_overlap(fp, replace(fp, subband_env=-fp.subband_env), 0, cfg))
        sparse = np.array([(i, t, t + 1) for i, t in enumerate([0] * 50 + [100] * 50)], kernel.TRACK_LANDMARK_DTYPE)
        self.assertIsNone(kernel._aligned_cluster(sparse, sparse, 0, cfg))
        gaps = np.array(
            [(i, i // 5 * 100 + i % 5, i // 5 * 100 + i % 5 + 1) for i in range(20)], kernel.TRACK_LANDMARK_DTYPE
        )
        self.assertIsNone(kernel._aligned_cluster(gaps, gaps, 0, cfg))
        short = kernel.extract_fingerprint_from_waveform(self.x[: 10 * SR : 2], 10, cfg)
        self.assertEqual(kernel.verify_contiguous_overlap(short, short, 0, cfg).target_coverage, 1.0)

    def test_resample_chunk_and_tiny_inputs(self):
        x = np.random.default_rng(3).normal(size=1_000_101).astype(np.float32)
        y = kernel.resample_mono_audio(x, 16000, 8000)
        np.testing.assert_allclose(y[499990:500010], kernel.resample_mono_audio(x[999960:1000040], 16000, 8000)[10:30])
        self.assertEqual(kernel.resample_mono_audio(x[:1], 16000, 8000).size, 1)
        self.assertEqual(kernel.resample_mono_audio(x[:0], 8000, 16000).size, 0)

    def test_defaults_registration_and_validation(self):
        self.assertIs(OPERATORS.modules[OP_NAME], AudioOverlapDeduplicator)
        path = Path(__file__).resolve().parents[3] / "data_juicer/config/config_all.yaml"
        entries = yaml.safe_load(path.read_text())["process"]
        options = next(item[OP_NAME] for item in entries if OP_NAME in item)
        signature = inspect.signature(AudioOverlapDeduplicator.__init__)
        self.assertEqual(
            options,
            {key: p.default for key, p in signature.parameters.items() if p.default is not inspect.Parameter.empty},
        )
        self.assertEqual(OPERATORS.modules[OP_NAME](**options).cfg, kernel.FingerprintConfig())
        for key, value in {
            "sample_rate": 1000,
            "n_fft": 8193,
            "hop_length": 513,
            "max_landmark_df": 0,
            "min_spectral_correlation": 1.1,
            "min_overlap_seconds": float("nan"),
            "max_gap_seconds": 0,
            "action": "drop",
            "source_id_key": "",
            "audit_field": "audios",
            "min_full_coverage_ratio": 0,
            "offset_tolerance_frames": -1,
            "max_candidates_per_target": 0,
            "max_landmark_df_ratio": 2,
            "silence_rms_threshold": -1,
            "min_matched_landmarks": False,
            "num_index_partitions": 0,
            "temp_dir": self.target,
        }.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                AudioOverlapDeduplicator(**{key: value})
        with self.assertRaises(NotImplementedError):
            AudioOverlapDeduplicator().run(type("RayDataset", (), {})())
