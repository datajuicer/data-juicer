import os
import time
from copy import copy
from typing import List, Optional, Union
from uuid import uuid4

import numpy as np
import pyarrow as pa
import regex
from loguru import logger
from pydantic import Field, PositiveInt
from typing_extensions import Annotated

from data_juicer.utils.constant import HashKeys
from data_juicer.utils.lazy_loader import LazyLoader
from data_juicer.utils.model_utils import prepare_sentencepiece_model
from data_juicer.utils.ray_utils import ray_available_gpu_memories, ray_gpu_count

from ..base_op import OPERATORS, Deduplicator
from ..common.helper_func import split_on_whitespace
from .document_minhash_deduplicator import (
    MAX_HASH,
    MERSENNE_PRIME,
    _minhash_block_minima,
    _shingle_starts,
    check_band_params,
    optimal_param,
    sha1_hash32,
)

ray = LazyLoader("ray")

BATCH_SIZE = 1000
UID_DTYPE = np.dtype(np.int64)
EDGE_DTYPE = np.dtype([("u", UID_DTYPE), ("v", UID_DTYPE)])
_OBJECT_EDGE_DTYPE = np.dtype([("u", object), ("v", object)])
HASH_PAIR_BLOCK_BYTES = 8 << 20
HASH_BOUNDARY_CHUNK_ROWS = 1 << 20
HASH_SCAN_KEY_BYTES = 2 << 20

# Keep in sync with document_minhash_deduplicator._MINHASH_PERMUTATION_BLOCK_BYTES.
_MINHASH_PERMUTATION_BLOCK_BYTES = 8 * 1024 * 1024


def _minhash_values_from_tokens(tokens, perm_a, perm_b, num_permutation, block_bytes=_MINHASH_PERMUTATION_BLOCK_BYTES):
    """Compute MinHash minima without materializing the full N x P matrix.

    The permutation matrix is the dominant transient allocation for a long
    document. Fold it in bounded blocks; uint32 min is associative and
    commutative, so applying the same truncation before the minimum gives
    element-wise identical results to the full-matrix implementation.
    """
    hv = np.fromiter((sha1_hash32(token) for token in tokens), dtype=np.uint64, count=len(tokens))
    if len(hv) == 0:
        return np.full(num_permutation, MAX_HASH, dtype=np.uint32)
    bytes_per_token = num_permutation * np.dtype(np.uint64).itemsize
    tokens_per_block = max(1, block_bytes // bytes_per_token)
    hash_values = None
    for start in range(0, len(hv), tokens_per_block):
        block = hv[start : start + tokens_per_block]
        block_min = _minhash_block_minima(block, perm_a, perm_b)
        if hash_values is None:
            hash_values = block_min
        else:
            np.minimum(hash_values, block_min, out=hash_values)
    return hash_values


def _empty_edge_array():
    return np.empty(0, dtype=EDGE_DTYPE)


def _parent_to_arrays(parent):
    """Convert a parent mapping to compact, order-aligned UID arrays."""
    size = len(parent)
    try:
        uids = np.fromiter(parent.keys(), dtype=UID_DTYPE, count=size)
        parents = np.fromiter(parent.values(), dtype=UID_DTYPE, count=size)
    except OverflowError:
        uids = np.fromiter(parent.keys(), dtype=object, count=size)
        parents = np.fromiter(parent.values(), dtype=object, count=size)
    return uids, parents


def _group_contiguous_uid_ranges(uids, parallel_num):
    """Group a consecutive integer UID column into partition-local row ranges."""
    size = len(uids)
    if not size:
        return {}
    if not pa.types.is_integer(uids.type) or uids.null_count:
        return None

    first = uids[0].as_py()
    # Python integer arithmetic also covers the boundaries of int64 and uint64.
    if uids[-1].as_py() - first != size - 1:
        return None
    offset = 0
    for chunk in uids.chunks:
        if not len(chunk):
            continue
        values = chunk.to_numpy(zero_copy_only=True)
        if int(values[0]) != first + offset or np.any(np.diff(values) != 1):
            return None
        offset += len(values)

    queries = {}
    offset = 0
    while offset < size:
        uid = first + offset
        block, position = divmod(uid, BATCH_SIZE)
        length = min(size - offset, BATCH_SIZE - position)
        queries.setdefault(block % parallel_num, []).append((uid, offset, length))
        offset += length
    return queries


def _group_uid_columns(uids, parallel_num):
    """Pack non-consecutive integer UIDs and input row offsets by actor."""
    if not pa.types.is_integer(uids.type) or uids.null_count:
        return None

    values = uids.to_numpy(zero_copy_only=False)
    # Widen narrow integers for division and preserve the full unsigned domain.
    routing_values = values.astype(np.uint64 if pa.types.is_unsigned_integer(uids.type) else np.int64, copy=False)
    destinations = ((routing_values // BATCH_SIZE) % parallel_num).astype(np.intp, copy=False)
    order = np.argsort(destinations, kind="stable")
    offsets = np.empty(parallel_num + 1, dtype=np.intp)
    offsets[0] = 0
    np.cumsum(np.bincount(destinations, minlength=parallel_num), out=offsets[1:])
    queries = {}
    for owner, (start, end) in enumerate(zip(offsets[:-1], offsets[1:])):
        if start != end:
            rows = order[start:end]
            queries[owner] = (values[rows], rows)
    return queries


def _group_edges_by_destination(uids, parents, parallel_num):
    """Pack edges into one array grouped by their destination actor.

    Every edge is sent to the actor owning its source UID and, when the two
    endpoints have different owners, to the actor owning its parent UID too.
    The returned offsets delimit the slice for each destination.
    """
    if parallel_num <= 0:
        raise ValueError("parallel_num must be positive")
    if len(uids) != len(parents):
        raise ValueError("uids and parents must have the same length")
    if len(uids) == 0:
        return _empty_edge_array(), np.zeros(parallel_num + 1, dtype=np.int64)

    use_object_edges = uids.dtype.hasobject or parents.dtype.hasobject
    if use_object_edges:
        hash_u = np.fromiter((int(uid) // BATCH_SIZE % parallel_num for uid in uids), dtype=np.intp, count=len(uids))
        hash_v = np.fromiter(
            (int(parent) // BATCH_SIZE % parallel_num for parent in parents), dtype=np.intp, count=len(parents)
        )
    else:
        hash_u = (uids // BATCH_SIZE) % parallel_num
        hash_v = (parents // BATCH_SIZE) % parallel_num
    cross_partition = hash_u != hash_v
    cross_count = int(np.count_nonzero(cross_partition))

    size = len(uids) + cross_count
    destination_dtype = np.min_scalar_type(parallel_num - 1)
    destinations = np.empty(size, dtype=destination_dtype)
    destinations[: len(uids)] = hash_u
    edge_dtype = _OBJECT_EDGE_DTYPE if use_object_edges else EDGE_DTYPE
    unsorted_edges = np.empty(size, dtype=edge_dtype)
    unsorted_edges["u"][: len(uids)] = uids
    unsorted_edges["v"][: len(uids)] = parents
    if cross_count:
        destinations[len(uids) :] = hash_v[cross_partition]
        unsorted_edges["u"][len(uids) :] = uids[cross_partition]
        unsorted_edges["v"][len(uids) :] = parents[cross_partition]
    del hash_u, hash_v, cross_partition

    # Union always chooses the smaller root, so the order within a destination
    # does not affect the resulting connected components.
    counts = np.bincount(destinations, minlength=parallel_num)
    offsets = np.empty(parallel_num + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    del counts

    order = np.argsort(destinations)
    del destinations
    edges = np.empty(size, dtype=edge_dtype)
    np.take(unsorted_edges["u"], order, out=edges["u"])
    np.take(unsorted_edges["v"], order, out=edges["v"])
    return edges, offsets


def _union_edges(union_find, edges, chunk_size=1 << 18):
    """Union compact edges without materializing all Python integers at once."""
    for start in range(0, len(edges), chunk_size):
        end = min(start + chunk_size, len(edges))
        for u, v in zip(edges["u"][start:end].tolist(), edges["v"][start:end].tolist()):
            union_find.union(u, v)


def _hash_pair_dtype(key_size, uid_dtype=UID_DTYPE):
    """Return a packed dtype that preserves the complete fixed-width key."""
    if key_size <= 0:
        raise ValueError("MinHash keys must not be empty")
    return np.dtype([("key", f"S{key_size}"), ("uid", uid_dtype)])


def _route_band_columns(key_words, uid_array, live_rows, empty_rows, empty_key, empty_owner, parallel_num):
    """Return fixed-width keys and UIDs in input order for each partition."""
    _, band_count, word_count = key_words.shape
    key_dtype = np.dtype(f"S{word_count * key_words.itemsize}")
    owners = (key_words[:, :, 1].ravel() % parallel_num).astype(np.intp, copy=False)
    order = np.argsort(owners, kind="stable")
    keys = key_words.reshape(-1, word_count).view(key_dtype).ravel()
    live_rows = np.asarray(live_rows, dtype=np.intp)
    empty_rows = np.asarray(empty_rows, dtype=np.intp)
    offset = 0
    for owner, count in enumerate(np.bincount(owners, minlength=parallel_num)):
        include_empty = owner == empty_owner and len(empty_rows) > 0
        if not count and not include_empty:
            continue
        positions = order[offset : offset + count]
        offset += count
        rows = live_rows[positions // band_count]
        key_column = keys[positions]
        if include_empty:
            key_column = np.concatenate((key_column, np.full(len(empty_rows), empty_key, dtype=key_dtype)))
            rows = np.concatenate((rows, empty_rows))
            row_order = np.argsort(rows, kind="stable")
            key_column, rows = key_column[row_order], rows[row_order]
        yield owner, key_column, uid_array[rows]


def _union_uid_run(union_find, uids):
    """Union one equal-key run in chunks of at most the union threshold."""
    if len(uids) == 1:
        return int(uids[0])
    if len(uids) == 0:
        return None

    if union_find.union_threshold is None:
        chunk_size = 1 << 18
    else:
        chunk_size = max(2, union_find.union_threshold + 1)

    union_list = union_find.union_list
    current = uids.tolist()
    while len(current) > chunk_size:
        chunks = (current[start : start + chunk_size] for start in range(0, len(current), chunk_size))
        current = [union_list(chunk) if len(chunk) > 1 else chunk[0] for chunk in chunks]
    return union_list(current)


def _compact_hash_pair_block(union_find, pairs, fingerprints):
    """Reduce repeated keys in a full block to one exact-key representative."""
    if len(pairs) < 2:
        return pairs
    # Python byte hashes are only a cheap duplicate-presence filter here. A
    # collision merely triggers the exact-key path below and cannot merge keys.
    if len(np.unique(fingerprints)) == len(pairs):
        return pairs

    # Sort by key only: union_list roots every run at its minimum UID, so the
    # UID order inside an equal-key run does not change the result.
    pairs = pairs[np.argsort(pairs["key"], kind="stable")]
    boundaries = np.flatnonzero(pairs["key"][1:] != pairs["key"][:-1]) + 1
    if len(boundaries) == len(pairs) - 1:
        return pairs

    run_starts = np.empty(len(boundaries) + 1, dtype=np.int64)
    run_starts[0] = 0
    run_starts[1:] = boundaries
    run_ends = np.empty_like(run_starts)
    run_ends[:-1] = boundaries
    run_ends[-1] = len(pairs)
    repeated = run_ends - run_starts > 1
    for start, end in zip(run_starts[repeated], run_ends[repeated]):
        start = int(start)
        end = int(end)
        representative = _union_uid_run(union_find, pairs["uid"][start:end])
        pairs["uid"][start] = representative
        if union_find.union_threshold is not None and end - start > union_find.union_threshold:
            key = pairs["key"][start : start + 1].tobytes()
            union_find.hot_key_roots[key] = representative
    return pairs[run_starts]


class IdGenerator:

    def __init__(self, start_id=0):
        self.next_id = start_id

    def get_next_id(self, count):
        current_id = self.next_id
        self.next_id += count
        return (current_id, self.next_id)


class EdgeBuffer:

    def __init__(self):
        self.clear()

    def clear(self):
        self.edges = _empty_edge_array()
        self.offsets = np.zeros(1, dtype=np.int64)
        self.consumed = np.empty(0, dtype=np.bool_)
        self.remaining = 0

    def set_edges(self, edges, offsets):
        self.edges = edges
        self.offsets = offsets
        self.consumed = np.zeros(len(offsets) - 1, dtype=np.bool_)
        self.remaining = len(self.consumed)

    def get_edges(self, key):
        if key < 0 or key >= len(self.consumed) or self.consumed[key]:
            return _empty_edge_array()

        self.consumed[key] = True
        self.remaining -= 1
        start, end = self.offsets[key : key + 2]
        result = self.edges[start:end]
        if self.remaining == 0:
            self.clear()
        return result


class BTSUnionFind:
    """
    A distributed implementation of Union-Find with load balancing.

    The original paper on BTS Union-Find is available at:
    https://ieeexplore.ieee.org/document/10598116
    """

    def __init__(
        self,
        union_threshold,
        parallel_num,
        parallel_id,
        remote_edge_buffers,
        max_pending_edge_buffer_task,
        num_edge_buffer_task_returns,
    ):
        self.union_threshold = union_threshold
        self.parallel_num = parallel_num
        self.parallel_id = parallel_id
        self.hash_pair_dtype = None
        self.hash_pair_block_rows = 0
        self.hash_pair_blocks = []
        self.hash_pair_current = None
        self.hash_pair_current_size = 0
        self.hash_pair_current_fingerprints = None
        self.hot_key_roots = {}
        self.parent = {}
        self.old_parent = {}
        self.remote_edge_buffers = remote_edge_buffers
        self.max_pending_edge_buffer_task = max_pending_edge_buffer_task
        self.num_edge_buffer_task_returns = num_edge_buffer_task_returns

    def add_key_value_pairs(self, pairs):
        if not pairs:
            return

        keys = [pair[0] for pair in pairs]
        if not all(issubclass(key_type, bytes) for key_type in set(map(type, keys))):
            raise TypeError("MinHash keys must be bytes")
        key_size = len(keys[0])
        if len(set(map(len, keys))) > 1:
            raise ValueError("MinHash keys must have a fixed width")

        self._ensure_hash_pair_layout(key_size)
        uid_dtype = self.hash_pair_dtype["uid"]
        uid_values = (int(pair[1]) for pair in pairs) if uid_dtype.hasobject else (pair[1] for pair in pairs)
        try:
            uid_array = np.fromiter(uid_values, dtype=uid_dtype, count=len(pairs))
        except OverflowError:
            self._promote_hash_pair_uids()
            uid_array = np.fromiter((int(pair[1]) for pair in pairs), dtype=object, count=len(pairs))
        self._append_hash_pairs(keys, uid_array)

    def add_hash_pair_columns(self, key_array, uid_array):
        if len(key_array) == 0:
            return
        key_size = key_array.itemsize
        self._ensure_hash_pair_layout(key_size)
        if uid_array.dtype.hasobject and not self.hash_pair_dtype["uid"].hasobject:
            self._promote_hash_pair_uids()
        # The void view includes trailing zero bytes when building exact keys.
        keys = key_array.view(f"V{key_size}").tolist()
        self._append_hash_pairs(keys, uid_array, key_array)

    def _ensure_hash_pair_layout(self, key_size):
        pair_dtype = _hash_pair_dtype(key_size)
        if self.hash_pair_dtype is None:
            self.hash_pair_dtype = pair_dtype
            self.hash_pair_block_rows = max(1, HASH_PAIR_BLOCK_BYTES // pair_dtype.itemsize)
        elif key_size != self.hash_pair_dtype["key"].itemsize:
            raise ValueError("MinHash key width changed within one union-find actor")

    def _append_hash_pairs(self, keys, uid_array, key_array=None):
        uid_dtype = self.hash_pair_dtype["uid"]

        first_key = keys[0]
        if first_key in self.hot_key_roots and keys.count(first_key) == len(keys):
            values = np.empty(len(uid_array) + 1, dtype=uid_dtype)
            values[0] = self.hot_key_roots[first_key]
            values[1:] = uid_array
            self.hot_key_roots[first_key] = _union_uid_run(self, values)
            return

        if self.hot_key_roots:
            hot_values = {}
            cold_keys = []
            cold_uids = []
            for key, uid in zip(keys, uid_array.tolist()):
                if key in self.hot_key_roots:
                    if key not in hot_values:
                        hot_values[key] = [self.hot_key_roots[key]]
                    hot_values[key].append(uid)
                else:
                    cold_keys.append(key)
                    cold_uids.append(uid)
            for key, values in hot_values.items():
                self.hot_key_roots[key] = _union_uid_run(self, np.asarray(values, dtype=uid_dtype))
            if not cold_keys:
                return
            uid_array = np.asarray(cold_uids, dtype=uid_dtype)
            key_array = None
        else:
            cold_keys = keys

        if key_array is None:
            key_array = np.frombuffer(b"".join(cold_keys), dtype=self.hash_pair_dtype["key"])
        fingerprints = np.fromiter(map(hash, cold_keys), dtype=UID_DTYPE, count=len(cold_keys))
        pair_count = len(cold_keys)
        offset = 0
        while offset < pair_count:
            if self.hash_pair_current is None:
                self.hash_pair_current = np.empty(self.hash_pair_block_rows, dtype=self.hash_pair_dtype)
                self.hash_pair_current_fingerprints = np.empty(self.hash_pair_block_rows, dtype=UID_DTYPE)
                self.hash_pair_current_size = 0
            count = min(self.hash_pair_block_rows - self.hash_pair_current_size, pair_count - offset)
            destination = slice(self.hash_pair_current_size, self.hash_pair_current_size + count)
            self.hash_pair_current["key"][destination] = key_array[offset : offset + count]
            self.hash_pair_current["uid"][destination] = uid_array[offset : offset + count]
            self.hash_pair_current_fingerprints[destination] = fingerprints[offset : offset + count]
            self.hash_pair_current_size += count
            offset += count
            if self.hash_pair_current_size == self.hash_pair_block_rows:
                self.hash_pair_blocks.append(
                    _compact_hash_pair_block(self, self.hash_pair_current, self.hash_pair_current_fingerprints)
                )
                self.hash_pair_current = None
                self.hash_pair_current_fingerprints = None
                self.hash_pair_current_size = 0

    def _promote_hash_pair_uids(self):
        """Keep arbitrary Python integer UIDs exact, promoting only on overflow.

        Completed int64 blocks stay compact until flush copies them into the
        promoted destination. The fallback keeps the fixed-width key and
        stores Python integers in the UID field; its block byte budget does
        not include the referenced Python integer objects.
        """
        self.hash_pair_dtype = _hash_pair_dtype(self.hash_pair_dtype["key"].itemsize, object)
        if self.hash_pair_current is not None:
            current = np.empty(self.hash_pair_block_rows, dtype=self.hash_pair_dtype)
            size = self.hash_pair_current_size
            current[:size] = self.hash_pair_current[:size]
            self.hash_pair_current = current

    def flush_key_value_pairs(self):
        if self.hash_pair_current_size:
            self.hash_pair_blocks.append(self.hash_pair_current[: self.hash_pair_current_size])
        self.hash_pair_current = None
        self.hash_pair_current_fingerprints = None
        self.hash_pair_current_size = 0

        total = sum(len(block) for block in self.hash_pair_blocks)
        if total == 0:
            return

        # Contiguous columns avoid strided copies inside lexsort. Release each
        # compact source block as its contents are transferred.
        keys = np.empty(total, dtype=self.hash_pair_dtype["key"])
        uids = np.empty(total, dtype=self.hash_pair_dtype["uid"])
        offset = 0
        while self.hash_pair_blocks:
            block = self.hash_pair_blocks.pop()
            end = offset + len(block)
            keys[offset:end] = block["key"]
            uids[offset:end] = block["uid"]
            offset = end
            del block

        # The structured sort used UID as the secondary field. Keep that order
        # and gather UID values only for runs that need to be unioned.
        order = np.lexsort((uids, keys))
        # Leave room for the ordering indices and per-chunk boundary arrays.
        chunk_rows = min(HASH_BOUNDARY_CHUNK_ROWS, max(1, HASH_SCAN_KEY_BYTES // keys.itemsize - 1))
        run_start = 0
        for start in range(1, total, chunk_rows):
            end = min(start + chunk_rows, total)
            ordered_keys = keys[order[start - 1 : end]]
            boundaries = np.flatnonzero(ordered_keys[1:] != ordered_keys[:-1]) + start
            del ordered_keys
            if len(boundaries):
                run_starts = np.empty_like(boundaries)
                run_starts[0] = run_start
                run_starts[1:] = boundaries[:-1]
                repeated = boundaries - run_starts > 1
                for repeated_start, boundary in zip(run_starts[repeated], boundaries[repeated]):
                    _union_uid_run(self, uids[order[int(repeated_start) : int(boundary)]])
                run_start = int(boundaries[-1])
        _union_uid_run(self, uids[order[run_start:total]])

    def balanced_union_find(self):
        result_refs = []
        for remote_edge_buffer in self.remote_edge_buffers:
            if len(result_refs) > self.max_pending_edge_buffer_task:
                ready_refs, result_refs = ray.wait(result_refs, num_returns=self.num_edge_buffer_task_returns)
                for edges in ray.get(ready_refs):
                    _union_edges(self, edges)
                del ready_refs
            result_refs.append(remote_edge_buffer.get_edges.remote(self.parallel_id))
        for edges in ray.get(result_refs):
            _union_edges(self, edges)
        del result_refs
        self.rebalancing()
        return self.old_parent != self.parent

    def set_edge_buffer(self, uids, parents):
        edges, offsets = _group_edges_by_destination(uids, parents, self.parallel_num)
        ray.get(self.remote_edge_buffers[self.parallel_id].set_edges.remote(edges, offsets))

    def edge_redistribution(self):
        self.flush_key_value_pairs()
        self.rebalancing()
        uids, parents = _parent_to_arrays(self.parent)
        self.parent = {}
        self.set_edge_buffer(uids, parents)

    def communication(self):
        try:
            edge_uids, edge_parents, owned_parent = self._collect_communication_edges(UID_DTYPE)
        except OverflowError:
            edge_uids, edge_parents, owned_parent = self._collect_communication_edges(object)
        # Retain the full previous graph for the convergence check and next exchange.
        self.old_parent, self.parent = self.parent, owned_parent
        self.set_edge_buffer(edge_uids, edge_parents)

    def _collect_communication_edges(self, dtype):
        parent = self.parent
        previous = self.old_parent
        parallel_num = self.parallel_num
        parallel_id = self.parallel_id
        local_only = parallel_num == 1 and parallel_id == 0
        edge_uids = np.empty(len(parent), dtype=dtype)
        edge_parents = np.empty(len(parent), dtype=dtype)
        foreign_uids = []
        edge_count = 0
        for u, v in parent.items():
            owned = local_only or u // BATCH_SIZE % parallel_num == parallel_id
            if v != previous.get(u, u) or (not owned and v not in parent):
                edge_uids[edge_count] = u
                edge_parents[edge_count] = v
                edge_count += 1
            if not owned:
                foreign_uids.append(u)

        if len(foreign_uids) * 2 <= len(parent):
            # A copy avoids rebuilding most of the dictionary on locally dominated shards.
            owned_parent = parent.copy()
            for u in foreign_uids:
                del owned_parent[u]
        else:
            # Both iterations follow parent insertion order. Skip foreign keys without a set or a full copy.
            owned_parent = {}
            foreign_iter = iter(foreign_uids)
            next_foreign = next(foreign_iter, None)
            for u, v in parent.items():
                if u == next_foreign:
                    next_foreign = next(foreign_iter, None)
                else:
                    owned_parent[u] = v
        return edge_uids[:edge_count], edge_parents[:edge_count], owned_parent

    def find(self, x):
        parent = self.parent
        root = x
        while root in parent:
            root = parent[root]

        while x in parent:
            next_x = parent[x]
            parent[x] = root
            x = next_x
        return root

    def union(self, x, y):
        px = self.find(x)
        py = self.find(y)
        if px == py:
            return
        if px > py:
            px, py = py, px
        self.parent[py] = px

    def union_list(self, x_list):
        parent = self.parent
        find = self.find
        px_list = [find(x) if x in parent else x for x in x_list]
        p = min(px_list)
        for px in px_list:
            if p != px:
                parent[px] = p
        return p

    def rebalancing(self):
        parent = self.parent
        find = self.find
        new_px_dict = {}
        for x in parent:
            hash_x = x // BATCH_SIZE % self.parallel_num
            px = find(x)
            key = (px, hash_x)
            if key not in new_px_dict:
                new_px_dict[key] = x
            else:
                new_px_dict[key] = min(new_px_dict[key], x)
        px_set = set(px for px, _ in new_px_dict)
        for px in px_set:
            hash_px = px // BATCH_SIZE % self.parallel_num
            key = (px, hash_px)
            if key not in new_px_dict:
                new_px_dict[key] = px
            else:
                new_px_dict[key] = min(new_px_dict[key], px)

        # The first pass flattened every parent link before any shard representative is assigned.
        for x, root in parent.items():
            hash_x = x // BATCH_SIZE % self.parallel_num
            representative = new_px_dict[(root, hash_x)]
            if x != representative:
                parent[x] = representative

    def squeeze(self):
        dup_keys = {x for x in self.parent if x // BATCH_SIZE % self.parallel_num == self.parallel_id}
        self.parent = dup_keys
        self.old_parent = {}
        ray.get(self.remote_edge_buffers[self.parallel_id].clear.remote())

    def dup_idx(self, queries):
        return [idx for uid, idx in queries if uid in self.parent]

    def dup_idx_ranges(self, ranges):
        parent = self.parent
        return [
            row_start + offset
            for uid_start, row_start, length in ranges
            for offset, uid in enumerate(range(uid_start, uid_start + length))
            if uid in parent
        ]

    def dup_idx_columns(self, query):
        uids, rows = query
        parent = self.parent
        duplicates = np.fromiter((uid in parent for uid in uids.tolist()), dtype=np.bool_, count=len(uids))
        return rows[duplicates]


def get_remote_classes(actor_memory: Optional[int] = None):
    """Get remote versions of classes with Ray decorators applied at runtime.

    :param actor_memory: Memory reservation for EdgeBuffer and BTSUnionFind actors in bytes.
    """
    # Apply ray.method decorator to get_next_id at runtime
    IdGenerator.get_next_id = ray.method(num_returns=2)(IdGenerator.get_next_id)

    remote_args = {"scheduling_strategy": "SPREAD"}
    if actor_memory is not None:
        remote_args["memory"] = actor_memory

    return {
        "IdGenerator": ray.remote(IdGenerator),
        "EdgeBuffer": ray.remote(**remote_args)(EdgeBuffer),
        "BTSUnionFind": ray.remote(**remote_args)(BTSUnionFind),
    }


OP_NAME = "ray_bts_minhash_deduplicator"


class GPUMinHashActor:

    def __init__(self, width: int = 5, perm_a: np.ndarray = None, perm_b: np.ndarray = None, lowercase: bool = True):
        import cudf
        import rmm

        rmm.reinitialize(pool_allocator=True)
        self.width = width
        gen = np.random.RandomState(seed=42)
        if perm_a is None or perm_b is None:
            perm_a, perm_b = np.array(
                [
                    (
                        gen.randint(1, MERSENNE_PRIME, dtype=np.uint64),
                        gen.randint(0, MERSENNE_PRIME, dtype=np.uint64),
                    )
                    for _ in range(256)
                ],
                dtype=np.uint64,
            ).T
        self.perm_a = cudf.Series(perm_a).astype("uint32")
        self.perm_b = cudf.Series(perm_b).astype("uint32")
        self.lowercase = lowercase

    def compute_minhash(self, text_arr: pa.Array) -> pa.Array:
        """
        Compute MinHash signatures for texts in a table
        """
        import cudf

        text_df = cudf.Series.from_arrow(text_arr)
        if self.lowercase:
            text_df = text_df.str.lower()
        minhashes = text_df.str.minhash(seed=0, a=self.perm_a, b=self.perm_b, width=self.width)
        del text_df
        arrow_minhashes = minhashes.to_arrow()
        del minhashes
        return arrow_minhashes

    def __call__(self, table: pa.Table, text_key: str = "text") -> pa.Table:
        minhashes = self.compute_minhash(table[text_key])
        new_table = table.append_column("_minhash", minhashes)
        return new_table


@OPERATORS.register_module(OP_NAME)
class RayBTSMinhashDeduplicator(Deduplicator):
    """A MinhashLSH deduplicator that operates in Ray distributed mode.

    This operator uses the MinHash LSH technique to identify and remove near-duplicate
    samples from a dataset. It supports various tokenization methods, including space,
    punctuation, character, and sentencepiece. The Jaccard similarity threshold is used to
    determine if two samples are considered duplicates. If the Jaccard similarity of two
    samples is greater than or equal to the specified threshold, one of the samples is
    filtered out. The operator computes the MinHash values for each sample and uses a union-
    find algorithm to group similar samples. The key metric, Jaccard similarity, is computed
    based on the shingling of the text. The operator can run on both CPU and GPU, with
    specific batch size and memory configurations for each."""

    # TODO: Set a more reasonable value
    EMPTY_HASH_VALUE = "EMPTY"
    _batched_op = True
    _supported_exec_modes = ("ray", "ray_partitioned")

    def __init__(
        self,
        tokenization: str = "space",
        window_size: PositiveInt = 5,
        lowercase: bool = True,
        ignore_pattern: Optional[str] = None,
        num_permutations: PositiveInt = 256,
        jaccard_threshold: Annotated[float, Field(ge=0, le=1)] = 0.7,
        num_bands: Optional[PositiveInt] = None,
        num_rows_per_band: Optional[PositiveInt] = None,
        tokenizer_model: Optional[str] = None,
        union_find_parallel_num: Union[int, str] = "auto",
        union_threshold: Optional[int] = 256,
        max_pending_edge_buffer_task: Optional[int] = 20,
        num_edge_buffer_task_returns: Optional[int] = 10,
        max_pending_filter_tasks: Optional[int] = 20,
        num_filter_task_returns: Optional[int] = 10,
        merge_batch_size: Optional[int] = 1000,
        minhash_batch_size: Optional[Union[int, str]] = "auto",
        memory_per_sample: Optional[float] = 0.1,  # MB per sample
        actor_memory: Optional[int] = None,  # Memory per actor (bytes)
        task_memory: Optional[int] = None,  # Memory per map_batches task (bytes)
        *args,
        **kwargs,
    ):
        """
        Initialization method.

        :param tokenization: tokenization method for sample texts. It
            should be one of [space, punctuation, character,
            sentencepiece]. For English-like languages, we recommend
            to use 'space', for Chinese-like languages, we recommend
            to use 'character', and for multiple languages, we recommend
            to use 'sentencepiece'. If using 'sentencepiece', please
            provided the model path in the 'tokenizer_model' field.
        :param window_size: window size of shingling
        :param lowercase: whether to convert text to lower case first
        :param ignore_pattern: whether to ignore sub-strings with
            specific pattern when computing minhash
        :param num_permutations: number of permutations in minhash
            computing
        :param jaccard_threshold: the min jaccard similarity threshold
            in near-duplicate detection. When the jaccard similarity of
            two sample texts is >= this threshold, they are regarded as
            similar samples and this op will only keep one of them after
            deduplication
        :param num_bands: number of bands in LSH. Default it's None, and
            it will be determined by an optimal params computation
            algorithm by minimize the weighted sum of probs of False
            Positives and False Negatives
        :param num_rows_per_band: number of rows in each band in LSH.
            Default it's None, and it will be determined by an optimal
            params computation algorithm
        :param tokenizer_model: path for the sentencepiece model, used for
            sentencepiece tokenization.
        :param union_find_parallel_num: number of parallel workers for
            union-find algorithm. Default it's 'auto', and it will be
            determined by half of the number of CPUs.
        :param union_threshold: threshold for minhash values group to
            perform union-find algorithm. Default it's 256.
        :param max_pending_edge_buffer_task: max number of pending edge buffer
            ray tasks. Default it's 20.
        :param num_edge_buffer_task_returns: number of edge buffer tasks for
            `ray.wait` to return. Default it's 10.
        :param max_pending_filter_tasks: max number of pending filter ray
            tasks. Default it's 20.
        :param num_filter_task_returns: number of filter tasks for `ray.wait`
            to return. Default it's 10.
        :param merge_batch_size: batch size for BTS operations. Default
            it's 1000.
        :param minhash_batch_size: batch size for MinHash computation. If "auto",
            it will be set to default value on CPU(1024), or auto calculated per
            available GPU memory and memory_per_sample setting for GPU.
        :param memory_per_sample: estimated memory needed per sample in MB.
            Used to calculate batch size based on available GPU memory.
            Default is 0.1 MB per sample.
        :param actor_memory: Memory reservation per BTSUnionFind/EdgeBuffer
            actor in bytes. For billion-row scale, use 20_000_000_000 (20GB).
            Default is None (no reservation).
        :param task_memory: Memory reservation per map_batches task in bytes.
            For billion-row scale, use 2_000_000_000 (2GB).
            Default is None (no reservation).
        """

        super().__init__(*args, **kwargs)

        self.tokenization = tokenization
        self.window_size = window_size
        self.lowercase = lowercase
        self.ignore_pattern = ignore_pattern
        self.memory_per_sample = memory_per_sample
        if minhash_batch_size == "auto":
            if self.use_cuda():
                self.minhash_batch_size = 200_000
            else:
                self.minhash_batch_size = 1024
        else:
            self.minhash_batch_size = minhash_batch_size
        if self.ignore_pattern:
            self.ignore_pattern = regex.compile(self.ignore_pattern)
        if self.use_cuda() and self.tokenization != "character":
            raise ValueError("GPU MinHash computation is only supported for character tokenization")

        # check parameters
        if self.ignore_pattern and self.tokenization == "punctuation":
            logger.warning(
                "Be careful that tokenization with punctuations "
                "won't work if the ignore pattern includes "
                "punctuations."
            )
        self.punctuation_pattern = regex.compile(r"\p{P}")

        if self.tokenization == "sentencepiece":
            if tokenizer_model is None:
                raise ValueError("To use 'sentencepiece' tokenization, " "'tokenizer_model' is required.")
            self.tokenizer = prepare_sentencepiece_model(tokenizer_model)
        else:
            self.tokenizer = None

        if self.tokenization == "character":

            def tokenization_func(text):
                return {str.encode(text[i : i + self.window_size]) for i in _shingle_starts(text, self.window_size)}

        elif self.tokenization == "punctuation":

            def tokenization_func(text):
                tokens = self.punctuation_pattern.split(text)
                return {
                    str.encode(" ".join(tokens[i : i + self.window_size]))
                    for i in _shingle_starts(tokens, self.window_size)
                }

        elif self.tokenization == "space":

            def tokenization_func(text):
                tokens = split_on_whitespace(text)
                return {
                    str.encode(" ".join(tokens[i : i + self.window_size]))
                    for i in _shingle_starts(tokens, self.window_size)
                }

        elif self.tokenization == "sentencepiece":

            def tokenization_func(text):
                tokens = self.tokenizer.encode(text, out_type=str)
                return {
                    str.encode("".join(tokens[i : i + self.window_size]))
                    for i in _shingle_starts(tokens, self.window_size)
                }

        else:
            raise NotImplementedError(f"Unimplemented tokenization method [{self.tokenization}]")
        self.tokenization_func = tokenization_func

        # about deduplication
        self.num_permutation = num_permutations
        self.jaccard_threshold = jaccard_threshold
        self.num_bands = num_bands
        self.num_rows_per_band = num_rows_per_band

        # initialize deduplication parameters
        # check number of bands and rows
        if self.num_bands is None or self.num_rows_per_band is None:
            self.num_bands, self.num_rows_per_band = optimal_param(
                self.jaccard_threshold,
                self.num_permutation,
            )
        check_band_params(self.num_bands, self.num_rows_per_band, self.num_permutation)

        # compute hash ranges and create hash tables
        self.hash_ranges = [
            (i * self.num_rows_per_band, (i + 1) * self.num_rows_per_band) for i in range(self.num_bands)
        ]

        # generate permutations
        gen = np.random.RandomState(seed=42)
        self.perm_a, self.perm_b = np.array(
            [
                (
                    gen.randint(1, MERSENNE_PRIME, dtype=np.uint64),
                    gen.randint(0, MERSENNE_PRIME, dtype=np.uint64),
                )
                for _ in range(self.num_permutation)
            ],
            dtype=np.uint64,
        ).T

        # Store config for lazy initialization - don't create actors yet
        self._union_find_parallel_num_config = union_find_parallel_num
        self._merge_batch_size_config = merge_batch_size

        self.max_pending_edge_buffer_task = max_pending_edge_buffer_task
        self.num_edge_buffer_task_returns = num_edge_buffer_task_returns
        self.max_pending_filter_tasks = max_pending_filter_tasks
        self.num_filter_task_returns = num_filter_task_returns
        self.union_threshold = union_threshold
        self.actor_memory = actor_memory
        self.task_memory = task_memory

        # Lazy initialization - actors created in _ensure_actors()
        self._actors_initialized = False
        self.union_find_parallel_num = None
        self.merge_batch_size = None
        self.remote_edge_buffers = None
        self.union_find_list = None
        self.empty_hash_value = None
        self.empty_hash_table_id = None

    def _ensure_actors(self):
        """Create actors lazily on first use, when cluster has autoscaled."""
        if self._actors_initialized:
            return

        # Calculate union_find_parallel_num NOW when cluster has scaled
        if self._union_find_parallel_num_config == "auto":
            self.union_find_parallel_num = max(1, int(ray.cluster_resources().get("CPU", 1) / 2))
        else:
            self.union_find_parallel_num = int(self._union_find_parallel_num_config)

        self.merge_batch_size = min(self._merge_batch_size_config, self.union_find_parallel_num)

        logger.info(f"union_find_parallel_num = {self.union_find_parallel_num}")
        if self.actor_memory is not None:
            logger.info(f"actor_memory = {self.actor_memory}")

        # Create actors NOW when cluster has resources
        remote_classes = get_remote_classes(actor_memory=self.actor_memory)
        self.remote_edge_buffers = [remote_classes["EdgeBuffer"].remote() for _ in range(self.union_find_parallel_num)]
        self.union_find_list = [
            remote_classes["BTSUnionFind"].remote(
                self.union_threshold,
                self.union_find_parallel_num,
                i,
                self.remote_edge_buffers,
                self.max_pending_edge_buffer_task,
                self.num_edge_buffer_task_returns,
            )
            for i in range(self.union_find_parallel_num)
        ]

        # Wait for all actors to be ready before proceeding
        ray.get(
            [uf.__ray_ready__.remote() for uf in self.union_find_list]
            + [eb.__ray_ready__.remote() for eb in self.remote_edge_buffers]
        )

        empty_hash_value = np.full((self.num_rows_per_band,), MAX_HASH, dtype=np.uint32)
        self.empty_hash_value = b"\x00\x00\x00\x00" + empty_hash_value.tobytes()
        self.empty_hash_table_id = int(MAX_HASH % self.union_find_parallel_num)

        self._actors_initialized = True

    def _get_map_batches_kwargs(self):
        kwargs = {"batch_format": "pyarrow", "zero_copy_batch": True}
        if self.task_memory is not None:
            kwargs["memory"] = self.task_memory
        return kwargs

    def band_minhash(self, minhash_list, uid_list):
        """
        Logic for creating and pusing LSH bands to the union find list
        """
        pairs = {}
        minhash_list = minhash_list.to_numpy(zero_copy_only=False)
        for minhash, uid in zip(minhash_list, uid_list):
            for i, (start, end) in enumerate(self.hash_ranges):
                hash_value = i.to_bytes(4, "big") + minhash[start:end].tobytes()
                hash_table_id = minhash[start] % self.union_find_parallel_num
                if hash_table_id not in pairs:
                    pairs[hash_table_id] = []
                pairs[hash_table_id].append((hash_value, uid))
        result_refs = []
        for i, p in pairs.items():
            if len(result_refs) > self.max_pending_filter_tasks:
                ready_refs, result_refs = ray.wait(result_refs, num_returns=self.num_filter_task_returns)
                ray.get(ready_refs)
            result_refs.append(self.union_find_list[i].add_key_value_pairs.remote(p))
        ray.get(result_refs)

    def calc_minhash(self, text_list: pa.Array, uid_list: List) -> pa.Table:
        """
        Logic for computing minhash values for each text in the input table
        """
        batch_uids = []
        band_count = self.num_bands
        band_rows = self.num_rows_per_band
        # Grow with nonempty documents. Empty documents have only one band.
        key_words = np.empty((0, band_count, band_rows + 1), dtype=np.uint32)
        live_rows = []
        empty_rows = []
        for row, (text, uid) in enumerate(zip(text_list, uid_list)):
            batch_uids.append(uid)
            text = text.as_py()
            if self.lowercase:
                text = text.lower()
            if self.ignore_pattern:
                text = self.ignore_pattern.sub("", text)

            tokens = self.tokenization_func(text)
            if len(tokens) > 0:
                hash_values = _minhash_values_from_tokens(tokens, self.perm_a, self.perm_b, self.num_permutation)
                index = len(live_rows)
                if index == len(key_words):
                    new_capacity = min(max(1024, 2 * index), len(text_list))
                    larger = np.empty((new_capacity, band_count, band_rows + 1), dtype=np.uint32)
                    larger[:index, :, 1:] = key_words[:, :, 1:]
                    key_words = larger
                key_words[index, :, 1:] = hash_values[: band_count * band_rows].reshape(band_count, band_rows)
                live_rows.append(row)
            else:
                empty_rows.append(row)
        try:
            uid_array = np.fromiter(batch_uids, dtype=UID_DTYPE, count=len(batch_uids))
        except OverflowError:
            uid_array = np.fromiter(map(int, batch_uids), dtype=object, count=len(batch_uids))
        result_refs = []
        key_words = key_words[: len(live_rows)]
        key_words[:, :, 0] = np.arange(band_count, dtype=">u4").view(np.uint32)
        for i, keys, uids in _route_band_columns(
            key_words,
            uid_array,
            live_rows,
            empty_rows,
            self.empty_hash_value,
            self.empty_hash_table_id,
            self.union_find_parallel_num,
        ):
            if len(result_refs) > self.max_pending_filter_tasks:
                ready_refs, result_refs = ray.wait(result_refs, num_returns=self.num_filter_task_returns)
                ray.get(ready_refs)
            result_refs.append(self.union_find_list[i].add_hash_pair_columns.remote(keys, uids))
        ray.get(result_refs)

    def merge_op_batch(self, object_refs):
        results = []
        while object_refs:
            ready_refs, object_refs = ray.wait(object_refs, num_returns=min(self.merge_batch_size, len(object_refs)))
            results.extend(ray.get(ready_refs))
        return results

    def merge(self):
        self.merge_op_batch([union_find.edge_redistribution.remote() for union_find in self.union_find_list])
        while any(
            self.merge_op_batch([union_find.balanced_union_find.remote() for union_find in self.union_find_list])
        ):
            self.merge_op_batch([union_find.communication.remote() for union_find in self.union_find_list])
        self.merge_op_batch([union_find.squeeze.remote() for union_find in self.union_find_list])

    def filter_with_union_find(self, samples: pa.Table) -> pa.Table:
        uids = samples[HashKeys.uid]
        query_dict = _group_contiguous_uid_ranges(uids, self.union_find_parallel_num)
        query_method = "dup_idx_ranges"
        if query_dict is None:
            query_method = "dup_idx_columns"
            query_dict = _group_uid_columns(uids, self.union_find_parallel_num)
        if query_dict is None:
            query_method = "dup_idx"
            query_dict = {}
            for idx, uid in enumerate(uids):
                uid = uid.as_py()
                hash_id = uid // BATCH_SIZE % self.union_find_parallel_num
                if hash_id not in query_dict:
                    query_dict[hash_id] = []
                query_dict[hash_id].append((uid, idx))
        mask = np.ones(len(samples), dtype=np.bool_)
        result_refs = []
        for hash_id, query in query_dict.items():
            if len(result_refs) > self.max_pending_filter_tasks:
                ready_refs, result_refs = ray.wait(result_refs, num_returns=self.num_filter_task_returns)
                results = ray.get(ready_refs)
                for result in results:
                    mask[result] = False
                del ready_refs
            result_refs.append(getattr(self.union_find_list[hash_id], query_method).remote(query))
        results = ray.get(result_refs)
        for result in results:
            mask[result] = False
        del query_dict, results
        columns_to_keep = [name for name in samples.column_names if name != HashKeys.uid]
        return samples.select(columns_to_keep).filter(mask)

    def run(self, dataset, **kwargs):
        # A result can be consumed after another call to run(). Its filter must
        # keep the actors that merged its own input, including their state.
        execution = copy(self)
        execution._actors_initialized = False
        return execution._run(dataset)

    def _run(self, dataset):
        # Ignore additional parameters like exporter, tracer, etc.
        # Initialize actors lazily - now cluster has had time to autoscale
        self._ensure_actors()

        start_time = time.time()
        # Get remote IdGenerator only when needed
        remote_classes = get_remote_classes()
        id_generator = remote_classes["IdGenerator"].remote()

        def band_with_uid(table: pa.Table) -> pa.Table:
            num_rows = len(table)
            min_id, max_id = ray.get(id_generator.get_next_id.remote(num_rows))
            uid_list = range(min_id, max_id)
            self.band_minhash(table["_minhash"], uid_list)
            new_table = table.append_column(HashKeys.uid, pa.array(list(uid_list)))
            new_table = new_table.drop_columns(["_minhash"])
            return new_table

        def minhash_with_uid(table: pa.Table) -> pa.Table:
            num_rows = len(table)
            min_id, max_id = ray.get(id_generator.get_next_id.remote(num_rows))
            uid_list = range(min_id, max_id)
            self.calc_minhash(table[self.text_key], uid_list)
            new_table = table.append_column(HashKeys.uid, pa.array(list(uid_list)))
            return new_table

        # Parquet writes append by default. Keep each run's generated UIDs and
        # input rows in its own directory until the executor finishes exporting.
        tmp_dir = os.path.join(self.work_dir, ".tmp", ray.get_runtime_context().get_job_id(), uuid4().hex)
        if self.use_cuda():
            logger.info("Using GPU for MinHash computation")
            # Get available GPU count and set concurrency
            gpu_count = ray_gpu_count()
            if gpu_count == 0:
                logger.error("No GPUs available in Ray cluster")
                raise RuntimeError("No GPUs available in Ray cluster")

            concurrency = max(1, gpu_count)  # Ensure at least 1 concurrent task
            logger.info(f"Setting GPU concurrency to {concurrency} based on available GPUs")

            # Get available GPU memory and set batch size
            gpu_memory = ray_available_gpu_memories()
            if len(gpu_memory):
                min_memory = min(gpu_memory)
                # Use 80% of available memory to leave room for overhead
                safe_memory = min_memory * 0.8
                estimated_batch_size = int(safe_memory / self.memory_per_sample)

                # For very large GPUs, cap at 2M samples to maintain reasonable processing time
                # This is a soft cap - can be adjusted based on performance testing
                max_reasonable_batch = 2_000_000
                batch_size = max(10_000, min(estimated_batch_size, max_reasonable_batch))

                logger.info(
                    f"Setting batch size to {batch_size} based on available GPU memory "
                    f"({min_memory}MB), memory per sample ({self.memory_per_sample}MB), "
                    f"and safe memory limit ({safe_memory}MB)"
                )
            else:
                batch_size = self.minhash_batch_size
                logger.info(f"Using default batch size of {batch_size}")

            dataset = dataset.map_batches(
                GPUMinHashActor,
                batch_format="pyarrow",
                zero_copy_batch=True,
                num_gpus=1,
                compute=ray.data.ActorPoolStrategy(size=concurrency),
                batch_size=batch_size,
            )
            dataset.map_batches(band_with_uid, **self._get_map_batches_kwargs()).write_parquet(tmp_dir)
            del dataset
        else:
            logger.info("Using CPU for MinHash computation")
            dataset.map_batches(minhash_with_uid, **self._get_map_batches_kwargs()).write_parquet(tmp_dir)
        end_time = time.time()
        logger.info(f"MinHash time = {end_time - start_time}")
        new_dataset = ray.data.read_parquet(tmp_dir)
        start_time = time.time()
        self.merge()
        end_time = time.time()
        logger.info(f"merge time = {end_time - start_time}")
        start_time = time.time()
        result = new_dataset.map_batches(self.filter_with_union_find, **self._get_map_batches_kwargs())
        end_time = time.time()
        logger.info(f"filter time = {end_time - start_time}")
        return result


@OPERATORS.register_module(f"{OP_NAME}_with_uid")
class RayBTSMinhashDeduplicatorWithUid(RayBTSMinhashDeduplicator):
    """
    A MinhashLSH deduplicator based on RAY.

    Unlike `RayBTSMinhashDeduplicator`, this class requires the input dataset to contain an additional column
    named '__dj__uid' of type int, where each value is unique across samples. This column serves two main purposes:

    1. **Reduced I/O Overhead**: Compared to RayBTSMinhashDeduplicator, this class does not persist intermediate
    results, thereby reducing disk read and write operations.

    2. **Support for Incremental Deduplication**: The '__dj__uid' column enables the deduplicator to perform
    incremental deduplication. This is particularly useful in scenarios where you already have a deduplicated dataset
    (e.g., dataset A) and want to add a new dataset (e.g., dataset B) while ensuring that duplicates are resolved
    in favor of the original data.

        For example, consider a scenario where you have an already deduplicated dataset A and a new dataset B that
        you wish to add. If you want to perform joint deduplication on both A and B while prioritizing the retention
        of data from A, you can ensure that all '__dj__uid' values in B are greater than those in A. Then, by applying
        this deduplicator to the combined dataset, duplicates will be resolved in favor of the entries from A.
    """

    def _run(self, dataset):
        # Ignore additional parameters like exporter, tracer, etc.
        # Initialize actors lazily - now cluster has had time to autoscale
        self._ensure_actors()

        start_time = time.time()

        def minhash_with_uid(table: pa.Table) -> pa.Table:
            uid_list = table[HashKeys.uid].to_pylist()
            self.calc_minhash(table[self.text_key], uid_list)
            return table

        # Filter the same rows whose hashes populated the union-find actors.
        hashed_rows = dataset.map_batches(minhash_with_uid, **self._get_map_batches_kwargs()).materialize()
        end_time = time.time()
        logger.info(f"MinHash time = {end_time - start_time}")

        start_time = time.time()
        self.merge()
        end_time = time.time()
        logger.info(f"merge time = {end_time - start_time}")
        result = hashed_rows.map_batches(self.filter_with_union_find, **self._get_map_batches_kwargs())
        return result
