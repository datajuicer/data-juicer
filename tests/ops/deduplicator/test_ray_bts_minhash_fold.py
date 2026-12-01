import unittest
from unittest.mock import patch

import numpy as np

from data_juicer.ops.deduplicator import ray_bts_minhash_deduplicator as minhash_module
from data_juicer.ops.deduplicator.document_minhash_deduplicator import (
    MAX_HASH,
    MERSENNE_PRIME,
    sha1_hash32,
)
from data_juicer.ops.deduplicator.ray_bts_minhash_deduplicator import (
    RayBTSMinhashDeduplicator,
    _minhash_values_from_tokens,
    _shingle_hash_groups,
    _unique_shingle_blocks,
)


def _reference_minhash_values(tokens, perm_a, perm_b):
    """The original full-matrix implementation, kept as the reference."""
    hv = np.array([sha1_hash32(token) for token in tokens], dtype=np.uint64)
    phv = ((hv[:, None] * perm_a[None, :] + perm_b)
           % MERSENNE_PRIME).astype(np.uint32)
    return phv.min(axis=0)


def _make_perms(num_permutation, seed=42):
    gen = np.random.RandomState(seed)
    perm_a, perm_b = np.array(
        [
            (
                gen.randint(1, MERSENNE_PRIME, dtype=np.uint64),
                gen.randint(0, MERSENNE_PRIME, dtype=np.uint64),
            )
            for _ in range(num_permutation)
        ],
        dtype=np.uint64,
    ).T
    return perm_a, perm_b


class MinhashFoldTest(unittest.TestCase):

    def _check(self, tokens, num_permutation, block_bytes=None):
        perm_a, perm_b = _make_perms(num_permutation)
        expected = _reference_minhash_values(tokens, perm_a, perm_b)
        if block_bytes is None:
            actual = _minhash_values_from_tokens(
                tokens, perm_a, perm_b, num_permutation)
        else:
            actual = _minhash_values_from_tokens(
                tokens, perm_a, perm_b, num_permutation,
                block_bytes=block_bytes)
        self.assertEqual(actual.dtype, np.uint32)
        np.testing.assert_array_equal(actual, expected)

    def test_small_random_tokens(self):
        rng = np.random.default_rng(0)
        vocab = [f"tok{i}".encode() for i in range(64)]
        for size in (1, 2, 10, 1000):
            tokens = [vocab[int(i)]
                      for i in rng.integers(0, len(vocab), size=size)]
            for perms in (16, 256):
                self._check(tokens, perms)

    def test_duplicate_heavy(self):
        tokens = [b"a"] * 500 + [b"b"] * 300 + [b"c"] * 200
        for perms in (16, 256):
            self._check(tokens, perms)

    def test_block_boundaries(self):
        tokens = [f"t{i}".encode() for i in range(257)]
        for perms in (16, 256):
            bytes_per_token = perms * 8
            for block_bytes in (bytes_per_token, bytes_per_token * 3,
                                bytes_per_token * 64):
                self._check(tokens, perms, block_bytes=block_bytes)

    def test_empty_tokens(self):
        perm_a, perm_b = _make_perms(16)
        actual = _minhash_values_from_tokens([], perm_a, perm_b, 16)
        self.assertEqual(actual.dtype, np.uint32)
        np.testing.assert_array_equal(
            actual, np.full(16, MAX_HASH, dtype=np.uint32))

    def test_matches_full_matrix_for_long_input(self):
        rng = np.random.default_rng(1)
        tokens = [f"w{i}".encode()
                  for i in rng.integers(0, 4096, size=20000)]
        self._check(tokens, 256)

    def test_unique_shingles_are_consumed_in_bounded_blocks(self):
        tokens = iter([b"a"] * 8 + [b"b", b"c", b"d", b"e", b"f", b"g"])
        blocks = _unique_shingle_blocks(tokens, 4)
        self.assertEqual(next(blocks), {b"a", b"b", b"c", b"d", b"e"})
        self.assertEqual(list(blocks), [{b"f", b"g"}])

    def test_streamed_hash_matches_full_matrix_with_overlapping_blocks(self):
        tokens = [f"token{i}".encode() for i in range(500)] * 8
        perm_a, perm_b = _make_perms(64)
        expected = _reference_minhash_values(tokens, perm_a, perm_b)
        with patch.object(minhash_module, "_MINHASH_SHINGLE_BLOCK_ROWS", 31):
            actual = _minhash_values_from_tokens(iter(tokens), perm_a, perm_b, 64, block_bytes=31 * 64 * 8)
        np.testing.assert_array_equal(actual, expected)

    def test_digest_cache_skips_only_exact_previous_hashes(self):
        groups = [[b"zero", b"max"], [b"four", b"max-alias"], [b"zero"], [b"zero"], [b"four"], [b"four"]]
        hashes = {b"zero": 0, b"four": 4, b"max": int(MAX_HASH), b"max-alias": int(MAX_HASH)}
        with (
            patch.object(minhash_module, "_MINHASH_DIGEST_CACHE_SIZE", 4),
            patch.object(minhash_module, "_unique_shingle_blocks", return_value=groups),
            patch.object(minhash_module, "sha1_hash32", side_effect=hashes.__getitem__),
        ):
            emitted = [group.tolist() for group in _shingle_hash_groups(iter(()))]
        self.assertEqual(emitted, [[0, int(MAX_HASH)], [4], [0], [0], [4], []])

    def test_single_shingle_group_does_not_allocate_digest_table(self):
        with patch.object(minhash_module.np, "zeros", wraps=np.zeros) as allocate:
            emitted = list(_shingle_hash_groups([b"one", b"two"]))
        allocate.assert_not_called()
        self.assertEqual(len(emitted), 1)
        self.assertEqual(set(emitted[0]), {sha1_hash32(b"one"), sha1_hash32(b"two")})

    def test_cpu_tokenization_keeps_existing_window_boundaries(self):
        cases = {
            "character": ("🙂语🙂语", {"🙂语", "语🙂"}),
            "punctuation": ("红，蓝，", {"红 蓝", "蓝 "}),
            "space": ("\tred  blue\ncyan red", {"\tred blue\ncyan", "blue\ncyan red"}),
            "sentencepiece": ("abc", {"ab", "bc"}),
        }
        with patch.object(minhash_module, "prepare_sentencepiece_model") as prepare_model:
            prepare_model.return_value.encode.side_effect = lambda text, out_type: list(text)
            for mode, (text, expected) in cases.items():
                with self.subTest(mode=mode):
                    op = RayBTSMinhashDeduplicator(
                        tokenization=mode,
                        tokenizer_model="test-model",
                        window_size=2,
                        num_permutations=16,
                        num_bands=4,
                        num_rows_per_band=4,
                    )
                    tokens = op.tokenization_func(text)
                    if mode != "character":
                        self.assertIs(iter(tokens), tokens)
                    self.assertEqual(set(tokens), {token.encode() for token in expected})
                    self.assertEqual(list(op.tokenization_func("")), [])

    def test_character_shingling_switches_on_the_number_of_windows(self):
        op = RayBTSMinhashDeduplicator(
            tokenization="character", window_size=2, num_permutations=16, num_bands=4, num_rows_per_band=4
        )
        with patch.object(minhash_module, "_MINHASH_SHINGLE_BLOCK_ROWS", 3):
            for text in ("abcd", "é中🙂a", "abcde", "é中🙂ab"):
                with self.subTest(text=text):
                    windows = [text[i : i + 2].encode() for i in range(len(text) - 1)]
                    tokens = op.tokenization_func(text)
                    self.assertEqual(isinstance(tokens, set), len(windows) <= 3)
                    expected = _reference_minhash_values(windows, op.perm_a, op.perm_b)
                    actual = _minhash_values_from_tokens(tokens, op.perm_a, op.perm_b, op.num_permutation)
                    np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
