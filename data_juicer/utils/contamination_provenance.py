"""Stable score provenance for benchmark contamination audits."""

import hashlib
import json

import numpy as np


def contamination_provenance_key(ratio_key):
    return f"{ratio_key}_provenance"


def contamination_score_provenance(index, settings):
    """Identify the effective reference index and the settings used to score rows."""
    # Bump the version when an overlap calculation changes the score semantics.
    metadata = {"version": "distinct-benchmark-ngram-overlap-v1", "settings": settings}
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    digest.update(b"\0")
    digest.update(np.ascontiguousarray(index, dtype="<u8"))
    return digest.hexdigest()
