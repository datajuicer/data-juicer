"""Discover operators registered in the current interpreter."""

from functools import lru_cache
from threading import RLock
from typing import Literal


def _registry():
    from data_juicer.ops import OPERATORS

    return OPERATORS.modules


@lru_cache(maxsize=1)
def _searcher(registrations):
    from data_juicer.tools.op_search import OPSearcher

    return OPSearcher([name for name, _ in registrations], include_paths=False)


_search_lock = RLock()


def _make_search(names=None):
    """Bind an optional set of candidates before filtering and ranking."""

    def search(
        query: str | None = None,
        *,
        mode: Literal["bm25", "regex"] = "bm25",
        tags: list[str] | None = None,
        op_type: str | None = None,
        executor_type: Literal["default", "ray", "ray_partitioned"] | None = None,
        fields: list[str] | None = None,
        match_all: bool = True,
        top_k: int | None = None,
        score_threshold: float = 0.0,
    ) -> list[str]:
        """Return names using BM25 ranking, regex matching, or tag/type filters alone.

        Searchable text fields include name, desc and param_desc. BM25 returns the
        best ten matches by default. With no arguments, return all registered names.
        Filter by declared executor support before ranking or applying top_k.
        Filter-only and regex queries return all matches.
        """
        candidates = names
        if executor_type is not None:
            registry = _registry()
            candidates = [
                name
                for name in (registry if names is None else names)
                if executor_type in getattr(registry.get(name), "_supported_exec_modes", ())
            ]
        if query is None and mode == "bm25" and not tags and not op_type and (top_k is None or top_k >= 0):
            return sorted(_registry() if candidates is None else candidates)[:top_k]
        records = _search_records(
            query,
            names=candidates,
            mode=mode,
            tags=tags,
            op_type=op_type,
            fields=fields,
            match_all=match_all,
            top_k=top_k,
            score_threshold=score_threshold,
        )
        return [record.name for record in records]

    return search


search = _make_search()


def _search_records(query, *, mode, tags, op_type, match_all, top_k, fields=None, score_threshold=0.0, names=None):
    """Rank within the caller's candidate set, including MCP's optional operator allowlist."""
    if mode not in ("bm25", "regex"):
        raise ValueError("mode must be 'bm25' or 'regex'")
    if mode == "regex" and query is None:
        raise ValueError("regex search requires a query")
    if top_k is not None and top_k < 0:
        raise ValueError("top_k must be nonnegative")
    filters = dict(tags=tags, op_type=op_type, match_all=match_all)
    # OPSearcher caches its most recent BM25 index, including the candidate set.
    with _search_lock:
        registry = _registry()
        if names is None:
            registrations = tuple(registry.items())
        else:
            from data_juicer.format.formatter import FORMATTERS

            registrations = tuple((name, FORMATTERS.get(name) or registry[name]) for name in names)
        if not registrations:
            return []
        searcher = _searcher(registrations)
        if mode == "regex":
            records = searcher.search_by_regex(query, fields=fields, **filters)
        elif query:
            records = searcher.search_by_bm25(
                query, fields=fields, top_k=10 if top_k is None else top_k, score_threshold=score_threshold, **filters
            )
        else:
            records = searcher.search(**filters)
    return [searcher.all_ops[record["name"]] for record in records[:top_k]]


def describe(name: str, *, include_common: bool = False) -> dict[str, object]:
    """Look up a single operator with the same metadata used by the search engine."""
    from data_juicer.tools.op_search import OPRecord

    record = OPRecord(name, _registry()[name], include_paths=False)
    return record.describe(include_common=include_common)
