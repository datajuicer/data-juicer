import unittest
from unittest.mock import Mock, patch


class RayBTSMinhashCppDeduplicatorTest(unittest.TestCase):

    def test_calc_minhash_batch_with_multiple_threads(self):
        from data_juicer.ops.deduplicator.minhash import calc_minhash_batch_c

        pairs = calc_minhash_batch_c(
            [["a"], []],
            10,
            [1, 3],
            [0, 0],
            b"empty",
            [(0, 1), (1, 2)],
            4,
            2,
        )

        self.assertCountEqual(
            pairs,
            [
                (0, b"\x00\x00\x00\x00\x00\x00\x00\x00", 10),
                (0, b"\x01\x00\x00\x00\x00\x00\x00\x00", 10),
                (3, b"empty", 11),
            ],
        )

    def test_native_shingles_include_exact_and_final_windows(self):
        from data_juicer.ops.deduplicator.tokenize import character_n_grams, n_grams

        self.assertCountEqual(n_grams([b"abc", b"de"], 2), [b"abcde"])
        self.assertCountEqual(n_grams([b"ab", b"c", b"d"], 2, b" "), [b"ab c", b"c d"])
        self.assertCountEqual(n_grams([b"a", b"bc", b"d"], 2, b" "), [b"a bc", b"bc d"])
        self.assertEqual(n_grams([b"too-short"], 2, b" "), [])
        self.assertCountEqual(character_n_grams("ñ中😀", 3), ["ñ中😀".encode()])
        self.assertCountEqual(character_n_grams("ñ中😀Z", 3), ["ñ中😀".encode(), "中😀Z".encode()])
        self.assertEqual(character_n_grams("ß", 2), [])
        self.assertCountEqual(character_n_grams("zzzz", 2), [b"zz"])
        with self.assertRaisesRegex(ValueError, "width must be positive"):
            n_grams([b"a"], 0)
        with self.assertRaisesRegex(ValueError, "width must be positive"):
            character_n_grams("a", 0)

    def test_native_shingles_apply_configured_text_transformation(self):
        from data_juicer.ops.deduplicator import (
            ray_bts_minhash_cpp_deduplicator as module,
        )

        tokenizer = Mock()
        tokenizer.encode.return_value = ["▁al", "β", "▁gamma"]
        cases = (
            ("character", "A!BCde", 3, [b"abc", b"bcd", b"cde"]),
            ("space", "ALPHA! beta  GAMMA", 2, [b"alpha beta", b"beta gamma"]),
            ("punctuation", "ALPHA!;beta,GAMMA", 2, [b"alpha beta", b"beta gamma"]),
            ("sentencepiece", "AL! Beta gamma", 2, ["▁alβ".encode(), "β▁gamma".encode()]),
        )
        ray_runtime = Mock()
        ray_runtime.get_runtime_context.return_value.get_node_id.return_value = "test-node"
        with (
            patch.object(module, "ray", ray_runtime),
            patch.object(module, "prepare_sentencepiece_model", return_value=tokenizer),
        ):
            for mode, text, width, expected in cases:
                with self.subTest(mode=mode):
                    calculator = module.MinhashCalculator(
                        num_hash_aggregators_per_node=1,
                        num_permutation=16,
                        num_bands=4,
                        num_rows_per_band=4,
                        union_find_parallel_num=1,
                        text_key="text",
                        tokenization=mode,
                        window_size=width,
                        lowercase=True,
                        ignore_pattern="!",
                        tokenizer_model="fixture.model",
                    )
                    self.assertCountEqual(calculator._text_shingles(text), expected)
            calculator = module.MinhashCalculator(
                num_hash_aggregators_per_node=1,
                num_permutation=16,
                num_bands=4,
                num_rows_per_band=4,
                union_find_parallel_num=1,
                text_key="text",
                tokenization="character",
                window_size=2,
                lowercase=False,
                ignore_pattern="",
            )
            self.assertCountEqual(calculator._text_shingles("A!B"), [b"A!", b"!B"])
        tokenizer.encode.assert_called_once_with("al beta gamma", out_type=str)


if __name__ == "__main__":
    unittest.main()
