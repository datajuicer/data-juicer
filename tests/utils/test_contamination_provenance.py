import hashlib
import struct
import unittest

import numpy as np

from data_juicer.utils.contamination_provenance import (
    contamination_provenance_key,
    contamination_score_provenance,
)


class ContaminationProvenanceTest(unittest.TestCase):
    def test_digest_is_stable_across_index_layout_and_settings_order(self):
        index = np.array([3, 0, 2**63 + 1, 0], dtype=">u8")[::2]
        settings = {"token": {"size": 13, "kind": "char"}, "normalize": True}
        metadata = (
            b'{"settings":{"normalize":true,"token":{"kind":"char","size":13}},'
            b'"version":"distinct-benchmark-ngram-overlap-v1"}'
        )
        expected = hashlib.sha256(metadata + b"\0" + struct.pack("<QQ", 3, 2**63 + 1)).hexdigest()

        self.assertEqual(contamination_score_provenance(index, settings), expected)
        self.assertEqual(
            contamination_score_provenance(
                index.astype("<u8"), {"normalize": True, "token": {"kind": "char", "size": 13}}
            ),
            expected,
        )

    def test_reference_and_score_setting_changes_change_digest(self):
        index = np.array([3, 5], dtype=np.uint64)
        digest = contamination_score_provenance(index, {"ngram_size": 13})
        self.assertNotEqual(contamination_score_provenance(index, {"ngram_size": 11}), digest)
        self.assertNotEqual(
            contamination_score_provenance(np.array([3, 7], dtype=np.uint64), {"ngram_size": 13}), digest
        )

    def test_named_score_fields_have_distinct_provenance_keys(self):
        self.assertEqual(contamination_provenance_key("math_overlap"), "math_overlap_provenance")
        self.assertEqual(contamination_provenance_key("code_overlap"), "code_overlap_provenance")
