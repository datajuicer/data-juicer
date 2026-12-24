"""Agent recipes validate raw records by id, but text operators must read the dialog text."""

import unittest
from pathlib import Path

from data_juicer.config import init_configs
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

_AGENT = Path(__file__).resolve().parents[3] / "demos" / "agent"

# operators used in the recipes that read or edit sample[text_key]
_TEXT_OPS = {
    "agent_trace_coherence_mapper",
    "alphanumeric_filter",
    "character_repetition_filter",
    "clean_copyright_mapper",
    "clean_html_mapper",
    "extract_entity_attribute_mapper",
    "extract_keyword_mapper",
    "language_id_score_filter",
    "maximum_line_length_filter",
    "relation_identity_mapper",
    "special_characters_filter",
    "stopwords_filter",
    "text_action_filter",
    "text_length_filter",
    "word_repetition_filter",
    "words_num_filter",
}


class TestAgentRecipeTextKey(DataJuicerTestCaseBase):
    def test_text_ops_read_dialog_text(self) -> None:
        recipes = {
            "agent_interaction_quality_analysis.yaml": 13,
            "minimal_configs/03_clean.yaml": 2,
            "minimal_configs/05_filters.yaml": 3,
            "minimal_configs/07_entity_keyword.yaml": 3,
            "minimal_configs/09_bad_case_smoke.yaml": 2,
        }
        for name, count in recipes.items():
            with self.subTest(recipe=name):
                cfg = init_configs(["--config", str(_AGENT / name)], load_configs_only=True)
                keys = {op: args["text_key"] for step in cfg.process for op, args in step.items() if op in _TEXT_OPS}
                self.assertEqual(len(keys), count)
                self.assertEqual(set(keys.values()), {"text"}, keys)
                self.assertEqual(cfg.text_keys, "id")


if __name__ == "__main__":
    unittest.main()
