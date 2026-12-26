import unittest
from importlib.util import find_spec
from unittest.mock import Mock, patch

import numpy as np

from data_juicer.ops.filter import audio_nmf_snr_filter as nmf
from data_juicer.utils.constant import Fields, StatsKeys
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class AudioNMFSNRAlignmentTest(DataJuicerTestCaseBase):
    def test_both_components_keep_partial_hop(self):
        # 2048 and 2160 samples both give five centered frames at hop length 512.
        audio = np.zeros(2160, dtype=np.float32)
        lib, model = Mock(), Mock()
        with patch.object(nmf, "librosa", lib), patch.object(nmf, "decompose", model):
            lib.stft.return_value = np.ones((1025, 5))
            model.decompose.return_value = np.ones((1025, 2)), np.ones((2, 5))
            nmf.separate_signal_noise(audio)
            self.assertEqual([c.kwargs.get("length") for c in lib.istft.call_args_list], [2160, 2160])

    @unittest.skipUnless(find_spec("librosa"), "requires librosa")
    def test_short_clip_has_a_usable_stat(self):
        # Shorter than one default hop, e.g. a 30 ms segment at 8 kHz.
        audio = np.random.default_rng(17).normal(0, 0.03, 240).astype(np.float32)
        with patch.object(nmf.LazyLoader, "check_packages"):
            op = nmf.AudioNMFSNRFilter(min_snr=-1000, max_snr=1000)
        sample = {"audios": ["short.wav"], Fields.stats: {}, Fields.context: {"short.wav": (audio, 8000)}}
        op.compute_stats_single(sample, context=True)
        self.assertTrue(np.isfinite(sample[Fields.stats][StatsKeys.audio_nmf_snr][0]))
        self.assertTrue(op.process_single(sample))

    @unittest.skipUnless(find_spec("librosa"), "requires librosa")
    def test_aligned_and_unaligned_lengths(self):
        for length in (2048, 2160):
            with self.subTest(length=length):
                audio = np.random.default_rng(17).normal(0, 0.03, length).astype(np.float32)
                signal, noise = nmf.separate_signal_noise(audio)
                self.assertEqual(signal.shape, audio.shape)
                self.assertEqual(noise.shape, audio.shape)

    def test_precomputed_snr_is_reused(self):
        with patch.object(nmf.LazyLoader, "check_packages"):
            op = nmf.AudioNMFSNRFilter(min_snr=0)
        sample = {"audios": ["existing.wav"], Fields.stats: {StatsKeys.audio_nmf_snr: [-2.0]}}
        op.compute_stats_single(sample)
        self.assertFalse(op.process_single(sample))
