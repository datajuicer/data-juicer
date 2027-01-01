import os
import tempfile
import wave
from contextlib import ExitStack
from copy import deepcopy
from unittest.mock import Mock, patch

import numpy as np

from data_juicer.core.data import NestedDataset
from data_juicer.ops.mapper import audio_add_gaussian_noise_mapper as gaussian
from data_juicer.ops.mapper import audio_ffmpeg_wrapped_mapper as ffmpeg
from data_juicer.ops.op_fusion import GeneralFusedOP
from data_juicer.utils.constant import Fields
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class AudioMapperSourcesTest(DataJuicerTestCaseBase):
    def setUp(self):
        super().setUp()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.src = os.path.join(directory.name, "input.wav")
        with wave.open(self.src, "wb") as stream:
            stream.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
            stream.writeframes(bytes(160))

        # Isolate row bookkeeping from native codecs and random augmentation.
        stack = ExitStack()
        self.addCleanup(stack.close)
        audio = np.zeros(80, dtype=np.float32)
        effects = Mock()
        effects.AddGaussianNoise.return_value.return_value = audio
        stack.enter_context(patch.object(gaussian, "audiomentations", effects))
        stack.enter_context(patch.object(gaussian, "load_audio", Mock(return_value=(audio, 8000))))
        stack.enter_context(patch.object(gaussian, "sf", Mock()))
        stack.enter_context(patch.object(ffmpeg, "ffmpeg", Mock()))
        self.noise = gaussian.AudioAddGaussianNoiseMapper(save_dir=directory.name, num_proc=1)
        self.wrapped = ffmpeg.AudioFFmpegWrappedMapper("anull", save_dir=directory.name, num_proc=1)

    def test_mixed_rows_in_fused_batch(self):
        fused = GeneralFusedOP()
        fused.fused_ops = [self.noise]
        rows = {"audios": [[], [self.src], None, [self.src, self.src]], "id": [0, 1, 2, 3]}
        result = fused.process_batched(rows)
        self.assertEqual(result["id"], rows["id"])
        self.assertEqual(result[Fields.source_file], [[], [self.src], [], [self.src, self.src]])

    def test_mixed_rows_in_dataset(self):
        rows = [{"audios": []}, {"audios": [self.src]}]
        for op in (self.noise, self.wrapped):
            with self.subTest(op=op._name):
                result = op.run(NestedDataset.from_list(rows))
                self.assertEqual([row[Fields.source_file] for row in result], [[], [self.src]])

    def test_nullable_sources_keep_one_list_per_row(self):
        rows = [
            {"audios": [], Fields.source_file: None},
            {"audios": None, Fields.source_file: None},
            {"audios": [], Fields.source_file: ["cover.png"]},
            {"audios": [self.src], Fields.source_file: ["previous.wav"]},
        ]
        bypass = ffmpeg.AudioFFmpegWrappedMapper(num_proc=1)
        for op in (self.noise, self.wrapped, bypass):
            with self.subTest(op=op._name, bypass=op is bypass):
                result = op.run(NestedDataset.from_list(deepcopy(rows)))
                last = "previous.wav" if op is bypass else self.src
                self.assertEqual([row[Fields.source_file] for row in result], [[], [], ["cover.png"], [last]])

    def test_sources_match_each_input_after_a_previous_mapper(self):
        for op in (self.noise, self.wrapped):
            for prior in (["older.wav"], ["older.wav", "extra.wav"], ["a", "b", "c"]):
                with self.subTest(op=op._name, prior=prior):
                    old = deepcopy(prior)
                    paths = [self.src, self.src]
                    result = op.process_single({"audios": paths, Fields.source_file: old})
                    self.assertEqual(result[Fields.source_file], paths)
                    self.assertEqual(old, prior)
                    self.assertNotEqual(result["audios"][0], self.src)
                    self.assertEqual(result["audios"][0], result["audios"][1])

    def test_no_audio_preserves_other_sources(self):
        for op in (self.noise, self.wrapped):
            sample = {"audios": [], Fields.source_file: ["cover.png"]}
            self.assertEqual(op.process_single(sample)[Fields.source_file], ["cover.png"])

    def test_absent_audio_column_leaves_rows_untouched(self):
        for op in (self.noise, self.wrapped):
            rows = [{"text": "standalone", Fields.source_file: ["cover.png"]}]
            result = op.run(NestedDataset.from_list(rows))
            self.assertEqual(result.to_list(), rows)

    def test_arrow_source_type_across_batches(self):
        import pyarrow as pa

        table = pa.table({"audios": [[], [self.src]]})
        for op in (self.noise, self.wrapped):
            first = op.process(table.slice(0, 1))
            second = op.process(table.slice(1, 1))
            self.assertIsInstance(first, pa.Table)
            self.assertIsInstance(second, pa.Table)
            self.assertTrue(first.schema.equals(second.schema))
            self.assertEqual(first[Fields.source_file].to_pylist(), [[]])
            self.assertEqual(second[Fields.source_file].to_pylist(), [[self.src]])

    def test_no_filter_preserves_source(self):
        sample = {"audios": [self.src], Fields.source_file: ["older.wav"]}
        result = ffmpeg.AudioFFmpegWrappedMapper().process_single(deepcopy(sample))
        self.assertEqual(result, sample)
