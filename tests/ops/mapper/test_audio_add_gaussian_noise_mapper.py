import os
import tempfile
import unittest
import wave

import numpy as np

from data_juicer.utils.constant import Fields
from data_juicer.utils.mm_utils import load_audio, load_data_with_context

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.mapper.audio_add_gaussian_noise_mapper import AudioAddGaussianNoiseMapper

from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class AudioAddGaussianNoiseMapperTest(DataJuicerTestCaseBase):
    data_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', 'data')
    audio1_path = os.path.join(data_path, 'audio1.wav')
    audio2_path = os.path.join(data_path, 'audio2.wav')
    audio3_path = os.path.join(data_path, 'audio3.ogg')

    def _run_mapper(self, op, source_list):
        dataset = Dataset.from_list(source_list)
        dataset = dataset.map(op.process)
        res_list = dataset.to_list()
        for source, res in zip(source_list, res_list):
            for src_path, res_path in zip(source[op.audio_key], res[op.audio_key]):
                self.assertNotEqual(src_path, res_path)
            self.assertIn(Fields.source_file, res)

    def test_zero_probability_preserves_stereo(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "opposite.wav")
            # The two channels cancel exactly if mixed to mono.
            frames = b"\x00\x20\x00\xe0\x00\xe0\x00\x20" * 400
            with wave.open(path, "wb") as stream:
                stream.setparams((2, 2, 8000, 0, "NONE", "not compressed"))
                stream.writeframes(frames)
            op = AudioAddGaussianNoiseMapper(p=0, save_dir=directory)
            output = op.process_single({"audios": [path]})["audios"][0]
            self.assertNotEqual(path, output)
            with wave.open(output, "rb") as stream:
                self.assertEqual(stream.getnchannels(), 2)
                self.assertEqual(stream.getframerate(), 8000)
                self.assertEqual(stream.readframes(stream.getnframes()), frames)

    def test_context_matches_encoded_output(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "opposite24.wav")
            # +/- (2**21 + 1) cancel in 24-bit PCM but can round asymmetrically in 16-bit PCM.
            with wave.open(path, "wb") as stream:
                stream.setparams((2, 3, 16000, 0, "NONE", "not compressed"))
                stream.writeframes(b"\x01\x00\x20\xff\xff\xdf" * 2048)
            op = AudioAddGaussianNoiseMapper(p=0, save_dir=directory)
            sample = {"audios": [path], Fields.context: {path: load_audio(path)}}
            result = op.process_single(sample, context=True)
            output = result["audios"][0]
            _, audios = load_data_with_context(result, True, [output], load_audio)
            expected, rate = load_audio(output)
            np.testing.assert_array_equal(audios[output][0], expected)
            self.assertEqual(audios[output][1], rate)

    def test_single_audio(self):
        ds_list = [{
            'audios': [self.audio1_path]
        }, {
            'audios': [self.audio2_path]
        }, {
            'audios': [self.audio3_path]
        }]
        op = AudioAddGaussianNoiseMapper()
        self._run_mapper(op, ds_list)

    def test_multiple_audios(self):
        ds_list = [{
            'audios': [self.audio1_path, self.audio2_path]
        }, {
            'audios': [self.audio2_path, self.audio3_path]
        }, {
            'audios': [self.audio3_path, self.audio1_path]
        }]
        op = AudioAddGaussianNoiseMapper()
        self._run_mapper(op, ds_list)


if __name__ == '__main__':
    unittest.main()
