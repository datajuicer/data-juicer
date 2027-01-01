"""Row-level cache handling for list-valued metadata extractors."""

from dataclasses import replace

from datasets import LargeList, List, Value

from data_juicer.ops.base_op import Mapper
from data_juicer.utils.constant import Fields


def _merge_feature(cached, expected):
    """Refine empty lists even inside relation records, retaining unrelated fields."""
    if cached is None or cached == Value("null"):
        return expected
    if isinstance(cached, (List, LargeList)) and isinstance(expected, List):
        return replace(cached, feature=_merge_feature(cached.feature, expected.feature))
    if isinstance(cached, dict) and isinstance(expected, dict) and cached.keys() & expected.keys():
        return {**cached, **{key: _merge_feature(cached.get(key), field) for key, field in expected.items()}}
    # Relation strengths parsed as floats can follow integral cached values.
    if expected == Value("float64") and isinstance(cached, Value) and cached.dtype.startswith(("int", "uint", "float")):
        return expected
    return cached


class CachedExtractionMapper(Mapper):
    """Recompute missing outputs together, retaining cached lists including empty ones."""

    def _has_cached_output(self, sample):
        if sample.get(Fields.meta) is None:
            sample[Fields.meta] = {}
        # Arrow fills absent fields with null. Empty lists are cached results.
        return all(sample[Fields.meta].get(key) is not None for key in self._extraction_features)

    def _get_output_features(self, input_features):
        meta = input_features.get(Fields.meta)
        if meta is None or meta == Value("null"):
            meta = {}
        if not isinstance(meta, dict):
            return {}
        outputs = {key: _merge_feature(meta.get(key), field) for key, field in self._extraction_features.items()}
        return {Fields.meta: {**meta, **outputs}}

    def _get_arrow_output_schema(self, input_schema):
        # Only HF needs the writer hint. Keep the row mapper's drop_text
        # projection instead of rebuilding removed columns from the input.
        return None
