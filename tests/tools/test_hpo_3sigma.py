import json
import math
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
import yaml
from jsonargparse import Namespace

from data_juicer.tools.hpo.execute_hpo_3sigma import main, modify_recipe_k_sigma
from data_juicer.utils.constant import StatsKeys
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

FLAGS = {"min_closed_interval": True, "max_closed_interval": True, "reversed_range": False}


def _overall(stats):
    return pd.DataFrame(stats, index=["mean", "std"])


class ModifyRecipeKSigmaTest(DataJuicerTestCaseBase):
    def _modify(self, process, stats, access_log):
        cfg = Namespace(process=process)
        with patch.object(type(StatsKeys), "get_access_log", return_value=access_log):
            modify_recipe_k_sigma(cfg, _overall(stats), None)
        return [next(iter(op.values())) for op in cfg.process]

    def test_single_stats_key_bounds(self):
        text_length, line_length = self._modify(
            [
                {"text_length_filter": {"min_len": 10, "max_len": 10000, **FLAGS}},
                {"average_line_length_filter": {"min_len": 10, "max_len": sys.maxsize, **FLAGS}},
            ],
            {"text_len": [100.0, 20.0], "avg_line_length": [40.0, 5.0]},
            {"text_length_filter": {"text_len"}, "average_line_length_filter": {"avg_line_length"}},
        )
        self.assertEqual((text_length["min_len"], text_length["max_len"]), (40.0, 160.0))
        self.assertEqual((line_length["min_len"], line_length["max_len"]), (25.0, 55.0))
        for args in (text_length, line_length):
            self.assertIs(args["min_closed_interval"], True)
            self.assertIs(args["max_closed_interval"], True)
            self.assertIs(args["reversed_range"], False)

    def test_bounds_use_their_own_stats_key(self):
        shape, code = self._modify(
            [
                {"image_shape_filter": {"min_width": 1, "max_width": 9999, "min_height": 1, "max_height": 9999}},
                {
                    "code_structure_filter": {
                        "min_comment_ratio": 0.0,
                        "max_avg_function_length": None,
                        "min_docstring_ratio": 0.0,
                        **FLAGS,
                    }
                },
            ],
            {
                "image_width": [500.0, 100.0],
                "image_height": [300.0, 50.0],
                "code_comment_ratio": [0.4, 0.1],
                "code_avg_function_length": [20.0, 4.0],
                "code_docstring_ratio": [0.5, 0.125],
            },
            {
                "image_shape_filter": {"image_width", "image_height"},
                "code_structure_filter": {
                    "code_parse_ok",
                    "code_comment_ratio",
                    "code_avg_function_length",
                    "code_docstring_ratio",
                },
            },
        )
        self.assertEqual((shape["min_width"], shape["max_width"]), (200.0, 800.0))
        self.assertEqual((shape["min_height"], shape["max_height"]), (150.0, 450.0))
        self.assertAlmostEqual(code["min_comment_ratio"], 0.1)
        self.assertEqual(code["max_avg_function_length"], 32.0)
        self.assertEqual(code["min_docstring_ratio"], 0.125)

    def test_fit_bounds_to_parameter_types(self):
        text_length, similarity = self._modify(
            [
                {"text_length_filter": {"min_len": 10, "max_len": 10000, **FLAGS}},
                {"text_pair_similarity_filter": {"min_score": 0.1, "max_score": 1.0, **FLAGS}},
            ],
            {"text_len": [100.0, 20.1], "text_pair_similarity": [0.5, 0.25]},
            {"text_length_filter": {"text_len"}, "text_pair_similarity_filter": {"text_pair_similarity"}},
        )
        # Integer lengths keep exactly the samples within the 3-sigma range.
        self.assertEqual((text_length["min_len"], text_length["max_len"]), (40, 160))
        self.assertIsInstance(text_length["min_len"], int)
        # Similarity bounds must stay within [0, 1].
        self.assertEqual((similarity["min_score"], similarity["max_score"]), (0, 1))

    def test_keep_arguments_that_are_not_bounds(self):
        motion, size, repetition = self._modify(
            [
                {"video_motion_score_filter": {"min_score": 0.25, "max_score": 1e9, "max_size": None, **FLAGS}},
                {"image_size_filter": {"min_size": "0", "max_size": "1TB", **FLAGS}},
                {
                    "character_repetition_filter": {
                        "min_ratio": 0.0,
                        "max_ratio": 0.5,
                        **FLAGS,
                        "reversed_range": True,
                    }
                },
            ],
            {"video_motion_score": [2.0, 0.5], "image_sizes": [1000.0, 10.0], "char_rep_ratio": [0.1, 0.05]},
            {
                "video_motion_score_filter": {"video_motion_score"},
                "image_size_filter": {"image_sizes"},
                "character_repetition_filter": {"char_rep_ratio"},
            },
        )
        self.assertEqual((motion["min_score"], motion["max_score"]), (0.5, 3.5))
        self.assertIsNone(motion["max_size"])
        self.assertEqual((size["min_size"], size["max_size"]), ("0", "1TB"))
        self.assertEqual((repetition["min_ratio"], repetition["max_ratio"]), (0.0, 0.5))


class StatsKeysAccessLogTest(DataJuicerTestCaseBase):
    def setUp(self):
        super().setUp()
        self.saved_log = StatsKeys._accessed_by
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dataset_path = os.path.join(self.temp_dir.name, "data.jsonl")
        with open(self.dataset_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"text": "hello world"}) + "\n")
        self.config_path = os.path.join(self.temp_dir.name, "recipe.yaml")
        with open(self.config_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(
                {
                    "dataset_path": self.dataset_path,
                    "export_path": os.path.join(self.temp_dir.name, "out", "result.jsonl"),
                    "np": 1,
                    "process": [{"text_length_filter": {"min_len": 1}}],
                },
                f,
            )

    def tearDown(self):
        StatsKeys._accessed_by = self.saved_log
        self.temp_dir.cleanup()
        super().tearDown()

    def test_track_configured_ops_after_import_time_reads(self):
        from data_juicer.config import init_configs

        cfg = init_configs(args=["--config", self.config_path], load_configs_only=True)
        # Some OP modules read StatsKeys when they are imported.
        StatsKeys._accessed_by = {"code_structure_filter": {StatsKeys.code_parse_ok}}

        old_sample = os.path.join(self.temp_dir.name, "data.tmp.jsonl")
        for path in (old_sample, cfg.export_path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write('{"text":"keep"}\n')

        log = StatsKeys.get_access_log(cfg)
        self.assertEqual(log["text_length_filter"], {"text_len"})
        for path in (old_sample, cfg.export_path):
            with open(path, encoding="utf-8") as f:
                self.assertEqual(json.load(f), {"text": "keep"})


class KSigmaCommandTest(DataJuicerTestCaseBase):
    def setUp(self):
        super().setUp()
        self.saved_log = StatsKeys._accessed_by
        self.temp_dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        StatsKeys._accessed_by = self.saved_log
        self.temp_dir.cleanup()
        super().tearDown()

    def test_save_and_apply_refined_recipe(self):
        root = self.temp_dir.name
        texts = ["a" * length for length in [100 + i for i in range(30)]] + ["b" * 5000]
        dataset_path = os.path.join(root, "data.jsonl")
        with open(dataset_path, "w", encoding="utf-8") as f:
            for text in texts:
                f.write(json.dumps({"text": text}) + "\n")
        export_path = os.path.join(root, "out", "result.jsonl")
        config_path = os.path.join(root, "recipe.yaml")
        with open(config_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(
                {
                    "project_name": "k-sigma",
                    "dataset_path": dataset_path,
                    "export_path": export_path,
                    "np": 2,
                    "process": [
                        {"whitespace_normalization_mapper": None},
                        {"text_length_filter": {"min_len": 10, "max_len": 10000}},
                    ],
                },
                f,
            )
        refined_path = os.path.join(root, "refined.yaml")

        argv = ["execute_hpo_3sigma.py", "--config", config_path, "--path_3sigma_recipe", refined_path]
        # Do not redirect the test process to logs under a temporary directory.
        with patch.object(sys, "argv", argv), patch("data_juicer.config.config.setup_logger"):
            main()

        lengths = pd.Series([len(text) for text in texts])
        with open(refined_path, encoding="utf-8") as f:
            refined = yaml.safe_load(f)
        self.assertEqual(refined["dataset_path"], dataset_path)
        self.assertNotIn("job_id", refined)
        self.assertEqual(refined["process"][0], {"whitespace_normalization_mapper": None})
        bounds = refined["process"][1]["text_length_filter"]
        self.assertEqual(set(bounds), {"min_len", "max_len"})
        self.assertEqual(bounds["min_len"], math.ceil(lengths.mean() - 3 * lengths.std()))
        self.assertEqual(bounds["max_len"], math.floor(lengths.mean() + 3 * lengths.std()))
        with open(export_path, encoding="utf-8") as f:
            kept = [json.loads(line)["text"] for line in f]
        self.assertEqual(kept, texts[:-1])


if __name__ == "__main__":
    unittest.main()
