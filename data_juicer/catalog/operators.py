"""Discover operators registered in the current interpreter."""

from functools import lru_cache
from threading import RLock


def _registry():
    from data_juicer.ops import OPERATORS

    return OPERATORS.modules


def list():
    """Return registered operator names."""
    return sorted(_registry())


@lru_cache(maxsize=1)
def _searcher(registrations):
    from data_juicer.tools.op_search import OPSearcher

    return OPSearcher(include_paths=False)


_search_lock = RLock()


def search(
    query=None, *, mode="bm25", tags=None, op_type=None, fields=None, match_all=True, top_k=None, score_threshold=0.0
):
    """Return names using BM25 ranking, regex matching, or tag/type filters alone.

    Searchable text fields include name, desc and param_desc. BM25 returns the
    best ten matches by default. Filter-only and regex queries return all matches.
    """
    if mode not in ("bm25", "regex"):
        raise ValueError("mode must be 'bm25' or 'regex'")
    if mode == "regex" and query is None:
        raise ValueError("regex search requires a query")
    if top_k is not None and top_k < 0:
        raise ValueError("top_k must be nonnegative")
    filters = dict(tags=tags, op_type=op_type, match_all=match_all)
    # OPSearcher caches its most recent BM25 index, including the candidate set.
    with _search_lock:
        searcher = _searcher(tuple(_registry().items()))
        if mode == "regex":
            records = searcher.search_by_regex(query, fields=fields, **filters)
        elif query:
            records = searcher.search_by_bm25(
                query, fields=fields, top_k=10 if top_k is None else top_k, score_threshold=score_threshold, **filters
            )
        else:
            records = searcher.search(**filters)
    return [record["name"] for record in records[:top_k]]


def common_parameters():
    """Return all base operator parameters, with their descriptions and defaults."""
    from data_juicer.config.operator_parameters import (
        common_parameters as describe_common,
    )

    return describe_common()


def describe(name, *, include_common=False):
    """Look up a single operator with the same metadata used by the search engine."""
    from data_juicer.tools.op_search import OPRecord

    record = OPRecord(name, _registry()[name], include_paths=False)
    return record.describe(include_common=include_common)
