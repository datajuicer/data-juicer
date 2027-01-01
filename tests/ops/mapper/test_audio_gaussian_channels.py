from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from data_juicer.ops.mapper import audio_add_gaussian_noise_mapper as gaussian
from data_juicer.utils import mm_utils
from data_juicer.utils.constant import Fields
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class AudioGaussianChannelsTest(DataJuicerTestCaseBase):
    def _run(self, channels, context=False):
        rate = 8000
        mono = channels.mean(axis=0)
        # datasets exposes a mono compatibility key and native channels via get_all_samples().
        decoded = MagicMock()
        decoded.__getitem__.side_effect = {"array": mono, "sampling_rate": rate}.__getitem__
        tensor = Mock()
        tensor.cpu.return_value.numpy.return_value = channels
        decoded.get_all_samples.return_value = SimpleNamespace(data=tensor, sample_rate=rate)
        feature = Mock()
        feature.return_value.decode_example.return_value = decoded
        effects, writer = Mock(), Mock()
        transform = effects.AddGaussianNoise.return_value
        transform.side_effect = lambda samples, sample_rate: samples + 0.125

        src, dst = "input.wav", "output.wav"
        sample = {"audios": [src, src]}
        if context:
            sample[Fields.context] = {src: (mono, rate), dst: (np.zeros(1), rate)}
        with (
            patch.object(mm_utils, "Audio", feature),
            patch.object(gaussian, "audiomentations", effects),
            patch.object(gaussian, "sf", writer),
            patch.object(gaussian, "transfer_filename", return_value=dst),
        ):
            op = gaussian.AudioAddGaussianNoiseMapper(p=1)
            result = op.process_single(sample, context=context)

        self.assertEqual(result["audios"], [dst, dst])
        expected = channels[0] if len(channels) == 1 else channels
        transform.assert_called_once()
        np.testing.assert_array_equal(transform.call_args.args[0], expected)
        writer.write.assert_called_once()
        path, output, sample_rate = writer.write.call_args.args
        self.assertEqual((path, sample_rate), (dst, rate))
        np.testing.assert_array_equal(output, (expected + 0.125).T)
        feature.return_value.decode_example.assert_called_once()
        if context:
            self.assertIs(result[Fields.context][src][0], mono)
            self.assertNotIn(dst, result[Fields.context])

    def test_opposite_channels_do_not_cancel(self):
        left = np.array([0.25, 0, -0.5, 0.125], dtype=np.float32)
        self._run(np.stack([left, -left]))

    def test_cached_mono_does_not_replace_native_channels(self):
        self._run(np.eye(3, 7, dtype=np.float32) * 0.5, context=True)

    def test_mono_keeps_its_one_dimensional_layout(self):
        self._run(np.array([[0.25, 0, -0.5, 0.125]], dtype=np.float32))
