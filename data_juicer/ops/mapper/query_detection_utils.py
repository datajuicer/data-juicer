# SPDX-License-Identifier: Apache-2.0
"""Shared batch handling for intent, sentiment and topic detection."""


def pending_query_indices(metas, label_key, score_key):
    # Arrow fills missing fields with None when another row has already been tagged.
    return [
        i for i, meta in enumerate(metas) if meta is None or meta.get(label_key) is None or meta.get(score_key) is None
    ]


def write_query_predictions(metas, pending, results, label_key, score_key):
    """Validate the complete output before updating any row in the batch."""
    predictions = [(r["label"], r["score"]) for r in results]
    if len(predictions) != len(pending):
        raise ValueError(f"Expected {len(pending)} query predictions, got {len(predictions)}")

    for i, (label, score) in zip(pending, predictions):
        if metas[i] is None:
            metas[i] = {}
        metas[i][label_key] = label
        metas[i][score_key] = score
