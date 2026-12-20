"""Out-of-core multi-pass finalize engine for :class:`CSRGraphDataBase`."""

from __future__ import annotations

import errno
import itertools
import logging
import math
import os
import shutil
import threading
import time
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.lib.format import open_memmap

from .csr_graph_database import (
    ID_DTYPE,
    ROW_DTYPE,
    CSRGraphDataBase,
    _field,
    _interleave,
    _last_present,
    _missing,
)

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

_SORT_OVERHEAD = 3
_MAX_INITIAL_PARTITIONS = 2048
_MAX_SAMPLE_SIZE = 1_000_000
_HIST_BINS = 4096


def _iter_segment_batches(path: Path) -> Iterator[np.ndarray]:
    """Stream ``numpy.save`` batches from a ``.npys`` segment file one at a time."""
    size = path.stat().st_size
    with open(path, "rb") as f:
        while f.tell() < size:
            try:
                yield np.load(f, allow_pickle=False)
            except (ValueError, EOFError, OSError):
                logger.warning("ignoring a truncated record in %s", path)
                break


def _load_slice(path: Path, start: int, stop: int) -> np.ndarray:
    """Read ``arr[start:stop]`` from a ``.npy`` file and release the mmap FD immediately."""
    mm = np.load(path, mmap_mode="r")
    try:
        return np.array(mm[start:stop], copy=True)
    finally:
        del mm


def _hardlink_or_copy(src: Path, dst: Path) -> None:
    """Hard-link ``src`` to ``dst``, falling back to ``shutil.copy2`` on ``EXDEV``."""
    try:
        os.link(src, dst)
    except OSError as err:
        if err.errno != errno.EXDEV:
            raise
        shutil.copy2(src, dst)


def _pack_present_mask(present_cols: list[np.ndarray], count: int) -> np.ndarray:
    """Pack per-attribute boolean presence flags into ``uint8`` bitmask bytes."""
    n_bytes = max(1, math.ceil(len(present_cols) / 8))
    mask = np.zeros((count, n_bytes), dtype=np.uint8)
    for idx, col in enumerate(present_cols):
        if np.any(col):
            mask[col, idx // 8] |= np.uint8(1 << (idx % 8))
    return mask


def _unpack_present_mask(mask: np.ndarray, idx: int) -> np.ndarray:
    """Unpack boolean presence flag for attribute ``idx``."""
    return ((mask[:, idx // 8] >> np.uint8(idx % 8)) & np.uint8(1)).astype(bool)


def _quantile_splits(
    values: np.ndarray, num_parts: int, *, assume_sorted: bool = False
) -> np.ndarray:
    """Compute strictly increasing ``side='right'`` split keys from sample ``values``."""
    if num_parts <= 1 or len(values) == 0:
        return np.empty(0, dtype=values.dtype)
    sorted_vals = values if assume_sorted else np.sort(values)
    idx = np.linspace(0, len(sorted_vals), num_parts + 1, dtype=np.int64)[1:-1]
    splits = np.unique(sorted_vals[idx])
    # Drop split equal to minimum if any so bucket 0 stays meaningful when possible
    if len(splits) and splits[0] == sorted_vals[0]:
        splits = splits[1:]
    return splits


class _BucketSpillWriter:
    """Buffered bucket writer using open-append-close flushes (at most 1 open FD)."""

    def __init__(
        self,
        folder: Path,
        prefix: str,
        num_buckets: int,
        dtype: np.dtype,
        buffer_bytes: int,
    ) -> None:
        self.folder = folder
        self.prefix = prefix
        self.num_buckets = num_buckets
        self.dtype = dtype
        self.buffer_bytes = max(4096, buffer_bytes)
        self._buffers: list[list[np.ndarray]] = [[] for _ in range(num_buckets)]
        self._buffered_bytes = 0
        self.counts = np.zeros(num_buckets, dtype=np.int64)
        self.paths = [folder / f"{prefix}_{b:05d}.bin" for b in range(num_buckets)]

    def append_grouped(self, bucket_ids: np.ndarray, records: np.ndarray) -> None:
        if len(records) == 0:
            return
        if self.num_buckets == 1:
            chunk = np.ascontiguousarray(records, dtype=self.dtype)
            self._buffers[0].append(chunk)
            self._buffered_bytes += chunk.nbytes
            self.counts[0] += len(chunk)
        else:
            order = np.argsort(bucket_ids, kind="mergesort")
            sb = bucket_ids[order]
            sr = np.ascontiguousarray(records[order], dtype=self.dtype)
            cuts = np.flatnonzero(sb[1:] != sb[:-1]) + 1
            starts = np.r_[0, cuts]
            ends = np.r_[cuts, len(sb)]
            for s, e in zip(starts.tolist(), ends.tolist(), strict=True):
                b = int(sb[s])
                part = np.ascontiguousarray(sr[s:e], dtype=self.dtype)
                self._buffers[b].append(part)
                self._buffered_bytes += part.nbytes
                self.counts[b] += e - s
        if self._buffered_bytes >= self.buffer_bytes:
            self.flush()

    def flush(self) -> None:
        for b in range(self.num_buckets):
            chunks = self._buffers[b]
            if not chunks:
                continue
            with open(self.paths[b], "ab") as f:
                for chunk in chunks:
                    f.write(memoryview(chunk))
            chunks.clear()
        self._buffered_bytes = 0


@dataclass
class _NodeLeaf:
    path: Path
    count: int
    min_pos: np.ndarray
    max_pos: np.ndarray
    cell_keys: np.ndarray
    cell_counts: np.ndarray


@dataclass
class _IdDedupChunk:
    path: Path
    count: int
    min_valid_pos: np.ndarray | None
    has_nan_pos: bool
    sample_pos: np.ndarray


@dataclass
class _EdgeKeepChunk:
    path: Path
    count: int


def _build_node_record_dtype(db: CSRGraphDataBase) -> tuple[np.dtype, np.dtype]:
    """Return ``(spill_dtype, leaf_dtype)`` for Pass 1 node records."""
    attr_fields = [
        (name, *_field(spec)) for name, spec in db.meta["node_attrs"].items()
    ]
    mask_bytes = max(1, math.ceil(len(attr_fields) / 8))
    spill_fields: list[Any] = [
        ("id", ID_DTYPE),
        ("seq", np.uint64),
        ("key", np.uint64),
        ("_present", np.uint8, (mask_bytes,)),
        *attr_fields,
    ]
    leaf_fields: list[Any] = [("id", ID_DTYPE), *attr_fields]
    return np.dtype(spill_fields), np.dtype(leaf_fields)


def _build_edge_record_dtype(
    db: CSRGraphDataBase,
) -> tuple[np.dtype, np.dtype, np.dtype]:
    """Return ``(spill_2a_dtype, kept_2b_dtype, half_edge_dtype)`` for Pass 2/3."""
    attr_fields = [
        (name, *_field(spec)) for name, spec in db.meta["edge_attrs"].items()
    ]
    mask_bytes = max(1, math.ceil(len(attr_fields) / 8))
    spill_fields: list[Any] = [
        ("u", ID_DTYPE),
        ("v", ID_DTYPE),
        ("seq", np.uint64),
        ("_present", np.uint8, (mask_bytes,)),
        *attr_fields,
    ]
    kept_fields: list[Any] = [("ru", ROW_DTYPE), ("rv", ROW_DTYPE), *attr_fields]
    he_fields: list[Any] = [("src", ROW_DTYPE), ("dst", ROW_DTYPE), *attr_fields]
    return np.dtype(spill_fields), np.dtype(kept_fields), np.dtype(he_fields)


def _budget_params(
    db: CSRGraphDataBase,
    memory_budget: int,
    num_workers: int,
) -> dict[str, int]:
    node_attr_bytes = sum(
        np.dtype(s["dtype"]).itemsize * max(1, int(s["size"]))
        for s in db.meta["node_attrs"].values()
    )
    edge_attr_bytes = sum(
        np.dtype(s["dtype"]).itemsize * max(1, int(s["size"]))
        for s in db.meta["edge_attrs"].values()
    )
    node_mask_bytes = max(1, math.ceil(len(db.meta["node_attrs"]) / 8))
    edge_mask_bytes = max(1, math.ceil(len(db.meta["edge_attrs"]) / 8))
    r_n = 24 + node_attr_bytes + node_mask_bytes
    r_e = 24 + edge_attr_bytes + edge_mask_bytes
    r_he = 16 + edge_attr_bytes
    min_record_bytes = max(r_n, r_e, r_he, 64)
    min_bucket_bytes = max(8 * min_record_bytes, 512)
    min_io_buffers = 1024
    return {
        "r_n": r_n,
        "r_e": r_e,
        "r_he": r_he,
        "min_bucket_bytes": min_bucket_bytes,
        "min_io_buffers": min_io_buffers,
        "num_workers": num_workers,
    }


def _check_min_budget(
    memory_budget: int, n_nodes: int, params: dict[str, int], label: str
) -> None:
    min_required = (
        16 * n_nodes + 2 * params["min_bucket_bytes"] + params["min_io_buffers"]
    )
    if memory_budget < min_required:
        raise ValueError(
            f"memory_budget ({memory_budget} bytes) is below minimum required "
            f"({min_required} bytes for {n_nodes} {label}: "
            f"16 * {n_nodes} + 2 * {params['min_bucket_bytes']} + "
            f"{params['min_io_buffers']})"
        )


def _reservoir_add(
    sample: np.ndarray,
    seen: int,
    values: np.ndarray,
    rng: np.random.Generator,
) -> int:
    cap = len(sample)
    if cap == 0 or len(values) == 0:
        return seen
    if seen < cap:
        take = min(len(values), cap - seen)
        sample[seen : seen + take] = values[:take]
        seen += take
        values = values[take:]
    rem = len(values)
    if rem > 0:
        idx = rng.integers(0, seen + np.arange(1, rem + 1))
        for h in np.flatnonzero(idx < cap).tolist():
            sample[int(idx[h])] = values[h]
        seen += rem
    return seen


def _make_node_records(
    spill_dtype: np.dtype,
    ids: np.ndarray,
    seq: np.ndarray,
    keys: np.ndarray,
    attr_values: dict[str, tuple[np.ndarray, np.ndarray]],
    node_attr_names: list[str],
) -> np.ndarray:
    count = len(ids)
    recs = np.empty(count, dtype=spill_dtype)
    recs["id"] = ids
    recs["seq"] = seq
    recs["key"] = keys
    present_cols: list[np.ndarray] = []
    for name in node_attr_names:
        vals, pres = attr_values[name]
        recs[name] = vals
        present_cols.append(pres)
    recs["_present"] = _pack_present_mask(present_cols, count)
    return recs


def _reduce_single_id_node_file(
    path: Path,
    spill_dtype: np.dtype,
    leaf_dtype: np.dtype,
    node_attr_names: list[str],
    chunk_rows: int,
    origin: np.ndarray,
    cell_size: np.ndarray,
    pos_attr: str,
    ndims: int,
    leaf_path: Path,
) -> _NodeLeaf:
    """Streaming O(1) reduction when a single node ID exceeds ``worker_budget``."""
    best_seq: dict[str, int] = dict.fromkeys(node_attr_names, -1)
    best_val: dict[str, np.ndarray] = {}
    node_id: np.uint64 | None = None
    with open(path, "rb") as f:
        while True:
            chunk = np.fromfile(f, dtype=spill_dtype, count=chunk_rows)
            if len(chunk) == 0:
                break
            if node_id is None:
                node_id = chunk["id"][0]
            seqs = chunk["seq"]
            for idx, name in enumerate(node_attr_names):
                pres = _unpack_present_mask(chunk["_present"], idx)
                if not np.any(pres):
                    continue
                valid_idx = np.flatnonzero(pres)
                winner = int(valid_idx[int(np.argmax(seqs[valid_idx]))])
                w_seq = int(seqs[winner])
                if w_seq > best_seq[name]:
                    best_seq[name] = w_seq
                    best_val[name] = np.array(chunk[name][winner], copy=True)
    path.unlink(missing_ok=True)
    assert node_id is not None
    leaf = np.empty(1, dtype=leaf_dtype)
    leaf["id"][0] = node_id
    for name in node_attr_names:
        if name in best_val:
            leaf[name][0] = best_val[name]
        else:
            leaf[name][0] = _missing(leaf_dtype[name].base)
    pos = np.asarray(leaf[pos_attr], dtype=np.float64).reshape(1, ndims)
    cells = np.floor((pos - origin) / cell_size).astype(np.int64)
    key = _interleave(cells)
    with open(leaf_path, "wb") as f:
        f.write(memoryview(leaf))
    return _NodeLeaf(
        path=leaf_path,
        count=1,
        min_pos=pos[0].copy(),
        max_pos=pos[0].copy(),
        cell_keys=key,
        cell_counts=np.array([1], dtype=ROW_DTYPE),
    )


def _process_node_bucket(
    path: Path,
    count: int,
    spill_dtype: np.dtype,
    leaf_dtype: np.dtype,
    node_attr_names: list[str],
    worker_budget: int,
    io_buffer_budget: int,
    origin: np.ndarray,
    cell_size: np.ndarray,
    pos_attr: str,
    ndims: int,
    scratch: Path,
    next_id: itertools.count,
    counter_lock: threading.Lock,
) -> list[_NodeLeaf]:
    if count == 0 or not path.exists():
        path.unlink(missing_ok=True)
        return []

    def _alloc_id() -> int:
        with counter_lock:
            return next(next_id)

    file_bytes = count * spill_dtype.itemsize
    if file_bytes * _SORT_OVERHEAD <= worker_budget:
        recs = np.fromfile(path, dtype=spill_dtype)
        path.unlink(missing_ok=True)
        recs = recs[np.argsort(recs["seq"], kind="mergesort")]
        fields: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for idx, name in enumerate(node_attr_names):
            pres = _unpack_present_mask(recs["_present"], idx)
            fields[name] = (recs[name], pres)
        (out_ids,), out_fields = _last_present([recs["id"]], fields)
        del recs, fields
        pos = np.asarray(out_fields[pos_attr], dtype=np.float64).reshape(
            len(out_ids), ndims
        )
        cells = np.floor((pos - origin) / cell_size).astype(np.int64)
        keys = _interleave(cells)
        order = np.lexsort((out_ids, keys))
        out_ids = out_ids[order]
        keys = keys[order]
        pos = pos[order]
        n_out = len(out_ids)
        leaf = np.empty(n_out, dtype=leaf_dtype)
        leaf["id"] = out_ids
        for name, vals in out_fields.items():
            leaf[name] = vals[order]
        del out_fields
        first = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
        local_cell_keys = keys[first]
        local_cell_counts = np.diff(np.r_[first, n_out]).astype(ROW_DTYPE)
        leaf_path = scratch / f"p1_leaf_{_alloc_id():06d}.bin"
        with open(leaf_path, "wb") as f:
            f.write(memoryview(leaf))
        return [
            _NodeLeaf(
                path=leaf_path,
                count=n_out,
                min_pos=pos.min(axis=0),
                max_pos=pos.max(axis=0),
                cell_keys=local_cell_keys,
                cell_counts=local_cell_counts,
            )
        ]

    # Bucket exceeds worker_budget: sample to subdivide by Morton key, else by id
    chunk_rows = max(64, worker_budget // (4 * spill_dtype.itemsize))
    sample_cap = min(8192, count)
    sample_keys = np.empty(sample_cap, dtype=np.uint64)
    sample_ids = np.empty(sample_cap, dtype=ID_DTYPE)
    rng = np.random.default_rng(0)
    seen = 0
    min_key = max_key = 0
    min_id = max_id = 0
    first_chunk = True
    with open(path, "rb") as f:
        while True:
            chunk = np.fromfile(f, dtype=spill_dtype, count=chunk_rows)
            if len(chunk) == 0:
                break
            ck_min = int(chunk["key"].min())
            ck_max = int(chunk["key"].max())
            ci_min = int(chunk["id"].min())
            ci_max = int(chunk["id"].max())
            if first_chunk:
                min_key, max_key = ck_min, ck_max
                min_id, max_id = ci_min, ci_max
                first_chunk = False
            else:
                min_key = min(min_key, ck_min)
                max_key = max(max_key, ck_max)
                min_id = min(min_id, ci_min)
                max_id = max(max_id, ci_max)
            # Reservoir update keeping (key, id) aligned
            rem_seen = seen
            if seen < sample_cap:
                take = min(len(chunk), sample_cap - seen)
                sample_keys[seen : seen + take] = chunk["key"][:take]
                sample_ids[seen : seen + take] = chunk["id"][:take]
                seen += take
                rem_slice = chunk[take:]
            else:
                rem_slice = chunk
            if len(rem_slice) > 0:
                idx = rng.integers(0, rem_seen + np.arange(1, len(rem_slice) + 1))
                for h in np.flatnonzero(idx < sample_cap).tolist():
                    sample_keys[int(idx[h])] = rem_slice["key"][h]
                    sample_ids[int(idx[h])] = rem_slice["id"][h]
                seen += len(rem_slice)

    if min_key == max_key and min_id == max_id:
        leaf_path = scratch / f"p1_leaf_{_alloc_id():06d}.bin"
        return [
            _reduce_single_id_node_file(
                path,
                spill_dtype,
                leaf_dtype,
                node_attr_names,
                chunk_rows,
                origin,
                cell_size,
                pos_attr,
                ndims,
                leaf_path,
            )
        ]

    sub_b = max(2, min(64, math.ceil(file_bytes * _SORT_OVERHEAD / worker_budget)))
    split_on_key = min_key != max_key
    if split_on_key:
        splits = _quantile_splits(sample_keys[:seen], sub_b)
        if len(splits) == 0:
            mid = np.uint64(min_key + (max_key - min_key + 1) // 2)
            splits = np.array([mid], dtype=np.uint64)
    else:
        splits = _quantile_splits(sample_ids[:seen], sub_b)
        if len(splits) == 0:
            mid = np.uint64(min_id + (max_id - min_id + 1) // 2)
            splits = np.array([mid], dtype=ID_DTYPE)

    num_sub = len(splits) + 1
    sub_prefix = f"p1_sub_{_alloc_id():06d}"
    writer = _BucketSpillWriter(
        scratch,
        sub_prefix,
        num_sub,
        spill_dtype,
        max(4096, min(io_buffer_budget, worker_budget // 4)),
    )
    with open(path, "rb") as f:
        while True:
            chunk = np.fromfile(f, dtype=spill_dtype, count=chunk_rows)
            if len(chunk) == 0:
                break
            vals = chunk["key"] if split_on_key else chunk["id"]
            bids = np.searchsorted(splits, vals, side="right")
            writer.append_grouped(bids, chunk)
    writer.flush()
    path.unlink(missing_ok=True)

    leaves: list[_NodeLeaf] = []
    for sb_idx in range(num_sub):
        leaves.extend(
            _process_node_bucket(
                writer.paths[sb_idx],
                int(writer.counts[sb_idx]),
                spill_dtype,
                leaf_dtype,
                node_attr_names,
                worker_budget,
                io_buffer_budget,
                origin,
                cell_size,
                pos_attr,
                ndims,
                scratch,
                next_id,
                counter_lock,
            )
        )
    return leaves


def _dedup_id_bucket(
    path: Path,
    count: int,
    spill_dtype: np.dtype,
    leaf_dtype: np.dtype,
    node_attr_names: list[str],
    worker_budget: int,
    io_buffer_budget: int,
    pos_attr: str,
    ndims: int,
    scratch: Path,
    next_id: itertools.count,
    counter_lock: threading.Lock,
) -> list[_IdDedupChunk]:
    """Deduplicate node records by ``id`` (handling missing/NaN positions)."""
    if count == 0 or not path.exists():
        path.unlink(missing_ok=True)
        return []

    def _alloc_id() -> int:
        with counter_lock:
            return next(next_id)

    def _summarize_leaf(dedup_recs: np.ndarray, dedup_path: Path) -> _IdDedupChunk:
        pos = np.asarray(dedup_recs[pos_attr], dtype=np.float64).reshape(
            len(dedup_recs), ndims
        )
        pres = CSRGraphDataBase._present(pos)
        has_nan = not bool(np.all(pres))
        valid = pos[pres]
        min_vp = valid.min(axis=0) if len(valid) > 0 else None
        if len(valid) > 4096:
            step = max(1, len(valid) // 4096)
            s_pos = np.ascontiguousarray(valid[::step][:4096], dtype=np.float64)
        else:
            s_pos = np.ascontiguousarray(valid, dtype=np.float64)
        return _IdDedupChunk(
            path=dedup_path,
            count=len(dedup_recs),
            min_valid_pos=min_vp,
            has_nan_pos=has_nan,
            sample_pos=s_pos,
        )

    file_bytes = count * spill_dtype.itemsize
    if file_bytes * _SORT_OVERHEAD <= worker_budget:
        recs = np.fromfile(path, dtype=spill_dtype)
        path.unlink(missing_ok=True)
        recs = recs[np.argsort(recs["seq"], kind="mergesort")]
        fields: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for idx, name in enumerate(node_attr_names):
            pres = _unpack_present_mask(recs["_present"], idx)
            fields[name] = (recs[name], pres)
        (out_ids,), out_fields = _last_present([recs["id"]], fields)
        del recs, fields
        dedup = np.empty(len(out_ids), dtype=leaf_dtype)
        dedup["id"] = out_ids
        for name, vals in out_fields.items():
            dedup[name] = vals
        del out_fields
        dedup_path = scratch / f"p1a_dedup_{_alloc_id():06d}.bin"
        with open(dedup_path, "wb") as f:
            f.write(memoryview(dedup))
        return [_summarize_leaf(dedup, dedup_path)]

    # Subdivide by id quantile
    chunk_rows = max(64, worker_budget // (4 * spill_dtype.itemsize))
    sample_cap = min(8192, count)
    sample_ids = np.empty(sample_cap, dtype=ID_DTYPE)
    rng = np.random.default_rng(0)
    seen = 0
    min_id = max_id = 0
    first_chunk = True
    with open(path, "rb") as f:
        while True:
            chunk = np.fromfile(f, dtype=spill_dtype, count=chunk_rows)
            if len(chunk) == 0:
                break
            ci_min = int(chunk["id"].min())
            ci_max = int(chunk["id"].max())
            if first_chunk:
                min_id, max_id = ci_min, ci_max
                first_chunk = False
            else:
                min_id = min(min_id, ci_min)
                max_id = max(max_id, ci_max)
            seen = _reservoir_add(sample_ids, seen, chunk["id"], rng)

    if min_id == max_id:
        best_seq: dict[str, int] = dict.fromkeys(node_attr_names, -1)
        best_val: dict[str, np.ndarray] = {}
        node_id: np.uint64 | None = None
        with open(path, "rb") as f:
            while True:
                chunk = np.fromfile(f, dtype=spill_dtype, count=chunk_rows)
                if len(chunk) == 0:
                    break
                if node_id is None:
                    node_id = chunk["id"][0]
                seqs = chunk["seq"]
                for idx, name in enumerate(node_attr_names):
                    pres = _unpack_present_mask(chunk["_present"], idx)
                    if not np.any(pres):
                        continue
                    valid_idx = np.flatnonzero(pres)
                    winner = int(valid_idx[int(np.argmax(seqs[valid_idx]))])
                    w_seq = int(seqs[winner])
                    if w_seq > best_seq[name]:
                        best_seq[name] = w_seq
                        best_val[name] = np.array(chunk[name][winner], copy=True)
        path.unlink(missing_ok=True)
        assert node_id is not None
        dedup = np.empty(1, dtype=leaf_dtype)
        dedup["id"][0] = node_id
        for name in node_attr_names:
            if name in best_val:
                dedup[name][0] = best_val[name]
            else:
                dedup[name][0] = _missing(leaf_dtype[name].base)
        dedup_path = scratch / f"p1a_dedup_{_alloc_id():06d}.bin"
        with open(dedup_path, "wb") as f:
            f.write(memoryview(dedup))
        return [_summarize_leaf(dedup, dedup_path)]

    sub_b = max(2, min(64, math.ceil(file_bytes * _SORT_OVERHEAD / worker_budget)))
    splits = _quantile_splits(sample_ids[:seen], sub_b)
    if len(splits) == 0:
        mid = np.uint64(min_id + (max_id - min_id + 1) // 2)
        splits = np.array([mid], dtype=ID_DTYPE)
    num_sub = len(splits) + 1
    writer = _BucketSpillWriter(
        scratch,
        f"p1a_sub_{_alloc_id():06d}",
        num_sub,
        spill_dtype,
        max(4096, min(io_buffer_budget, worker_budget // 4)),
    )
    with open(path, "rb") as f:
        while True:
            chunk = np.fromfile(f, dtype=spill_dtype, count=chunk_rows)
            if len(chunk) == 0:
                break
            bids = np.searchsorted(splits, chunk["id"], side="right")
            writer.append_grouped(bids, chunk)
    writer.flush()
    path.unlink(missing_ok=True)

    out_chunks: list[_IdDedupChunk] = []
    for sb_idx in range(num_sub):
        out_chunks.extend(
            _dedup_id_bucket(
                writer.paths[sb_idx],
                int(writer.counts[sb_idx]),
                spill_dtype,
                leaf_dtype,
                node_attr_names,
                worker_budget,
                io_buffer_budget,
                pos_attr,
                ndims,
                scratch,
                next_id,
                counter_lock,
            )
        )
    return out_chunks


def _sort_morton_leaf_bucket(
    path: Path,
    count: int,
    morton_dtype: np.dtype,
    leaf_dtype: np.dtype,
    node_attr_names: list[str],
    worker_budget: int,
    io_buffer_budget: int,
    pos_attr: str,
    ndims: int,
    scratch: Path,
    next_id: itertools.count,
    counter_lock: threading.Lock,
) -> list[_NodeLeaf]:
    """Sort already-deduplicated node records by ``(key, id)``."""
    if count == 0 or not path.exists():
        path.unlink(missing_ok=True)
        return []

    def _alloc_id() -> int:
        with counter_lock:
            return next(next_id)

    file_bytes = count * morton_dtype.itemsize
    if file_bytes * _SORT_OVERHEAD <= worker_budget or count <= 1:
        recs = np.fromfile(path, dtype=morton_dtype)
        path.unlink(missing_ok=True)
        order = np.lexsort((recs["id"], recs["key"]))
        recs = recs[order]
        n_out = len(recs)
        keys = recs["key"]
        pos = np.asarray(recs[pos_attr], dtype=np.float64).reshape(n_out, ndims)
        leaf = np.empty(n_out, dtype=leaf_dtype)
        leaf["id"] = recs["id"]
        for name in node_attr_names:
            leaf[name] = recs[name]
        del recs
        first = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
        local_cell_keys = keys[first]
        local_cell_counts = np.diff(np.r_[first, n_out]).astype(ROW_DTYPE)
        leaf_path = scratch / f"p1_leaf_{_alloc_id():06d}.bin"
        with open(leaf_path, "wb") as f:
            f.write(memoryview(leaf))
        return [
            _NodeLeaf(
                path=leaf_path,
                count=n_out,
                min_pos=pos.min(axis=0),
                max_pos=pos.max(axis=0),
                cell_keys=local_cell_keys,
                cell_counts=local_cell_counts,
            )
        ]

    chunk_rows = max(64, worker_budget // (4 * morton_dtype.itemsize))
    sample_cap = min(8192, count)
    sample_keys = np.empty(sample_cap, dtype=np.uint64)
    sample_ids = np.empty(sample_cap, dtype=ID_DTYPE)
    rng = np.random.default_rng(0)
    seen = 0
    min_key = max_key = 0
    min_id = max_id = 0
    first_chunk = True
    with open(path, "rb") as f:
        while True:
            chunk = np.fromfile(f, dtype=morton_dtype, count=chunk_rows)
            if len(chunk) == 0:
                break
            ck_min, ck_max = int(chunk["key"].min()), int(chunk["key"].max())
            ci_min, ci_max = int(chunk["id"].min()), int(chunk["id"].max())
            if first_chunk:
                min_key, max_key = ck_min, ck_max
                min_id, max_id = ci_min, ci_max
                first_chunk = False
            else:
                min_key, max_key = min(min_key, ck_min), max(max_key, ck_max)
                min_id, max_id = min(min_id, ci_min), max(max_id, ci_max)
            rem_seen = seen
            if seen < sample_cap:
                take = min(len(chunk), sample_cap - seen)
                sample_keys[seen : seen + take] = chunk["key"][:take]
                sample_ids[seen : seen + take] = chunk["id"][:take]
                seen += take
                rem_slice = chunk[take:]
            else:
                rem_slice = chunk
            if len(rem_slice) > 0:
                idx = rng.integers(0, rem_seen + np.arange(1, len(rem_slice) + 1))
                for h in np.flatnonzero(idx < sample_cap).tolist():
                    sample_keys[int(idx[h])] = rem_slice["key"][h]
                    sample_ids[int(idx[h])] = rem_slice["id"][h]
                seen += len(rem_slice)

    sub_b = max(2, min(64, math.ceil(file_bytes * _SORT_OVERHEAD / worker_budget)))
    split_on_key = min_key != max_key
    if split_on_key:
        splits = _quantile_splits(sample_keys[:seen], sub_b)
        if len(splits) == 0:
            splits = np.array(
                [np.uint64(min_key + (max_key - min_key + 1) // 2)], dtype=np.uint64
            )
    else:
        splits = _quantile_splits(sample_ids[:seen], sub_b)
        if len(splits) == 0:
            splits = np.array(
                [np.uint64(min_id + (max_id - min_id + 1) // 2)], dtype=ID_DTYPE
            )

    num_sub = len(splits) + 1
    writer = _BucketSpillWriter(
        scratch,
        f"p1b_sub_{_alloc_id():06d}",
        num_sub,
        morton_dtype,
        max(4096, min(io_buffer_budget, worker_budget // 4)),
    )
    with open(path, "rb") as f:
        while True:
            chunk = np.fromfile(f, dtype=morton_dtype, count=chunk_rows)
            if len(chunk) == 0:
                break
            vals = chunk["key"] if split_on_key else chunk["id"]
            bids = np.searchsorted(splits, vals, side="right")
            writer.append_grouped(bids, chunk)
    writer.flush()
    path.unlink(missing_ok=True)

    leaves: list[_NodeLeaf] = []
    for sb_idx in range(num_sub):
        leaves.extend(
            _sort_morton_leaf_bucket(
                writer.paths[sb_idx],
                int(writer.counts[sb_idx]),
                morton_dtype,
                leaf_dtype,
                node_attr_names,
                worker_budget,
                io_buffer_budget,
                pos_attr,
                ndims,
                scratch,
                next_id,
                counter_lock,
            )
        )
    return leaves


def _reduce_single_edge_file(
    path: Path,
    spill_dtype: np.dtype,
    kept_dtype: np.dtype,
    edge_attr_names: list[str],
    chunk_rows: int,
    sorted_ids: np.ndarray,
    by_id: np.ndarray,
    n_nodes: int,
    hist_bins: int,
    bin_size: int,
    kept_path: Path,
) -> tuple[int, np.ndarray, list[_EdgeKeepChunk]]:
    """Streaming O(1) reduction when a single ``(u, v)`` pair exceeds ``part_budget``."""
    best_seq: dict[str, int] = dict.fromkeys(edge_attr_names, -1)
    best_val: dict[str, np.ndarray] = {}
    u_val = v_val = np.uint64(0)
    have_uv = False
    with open(path, "rb") as f:
        while True:
            chunk = np.fromfile(f, dtype=spill_dtype, count=chunk_rows)
            if len(chunk) == 0:
                break
            if not have_uv:
                u_val = chunk["u"][0]
                v_val = chunk["v"][0]
                have_uv = True
            seqs = chunk["seq"]
            for idx, name in enumerate(edge_attr_names):
                pres = _unpack_present_mask(chunk["_present"], idx)
                if not np.any(pres):
                    continue
                valid_idx = np.flatnonzero(pres)
                winner = int(valid_idx[int(np.argmax(seqs[valid_idx]))])
                w_seq = int(seqs[winner])
                if w_seq > best_seq[name]:
                    best_seq[name] = w_seq
                    best_val[name] = np.array(chunk[name][winner], copy=True)
    path.unlink(missing_ok=True)
    deg_hist = np.zeros(hist_bins, dtype=np.int64)
    if not have_uv:
        return 0, deg_hist, []

    u_arr = np.array([u_val], dtype=ID_DTYPE)
    v_arr = np.array([v_val], dtype=ID_DTYPE)
    at_u = np.searchsorted(sorted_ids, u_arr)
    at_u[at_u == n_nodes] = 0
    known_u = sorted_ids[at_u] == u_arr
    at_v = np.searchsorted(sorted_ids, v_arr)
    at_v[at_v == n_nodes] = 0
    known_v = sorted_ids[at_v] == v_arr
    if not (bool(known_u[0]) and bool(known_v[0]) and u_val != v_val):
        return 1, deg_hist, []

    ru = int(by_id[int(at_u[0])])
    rv = int(by_id[int(at_v[0])])
    deg_hist[ru // bin_size] += 1
    deg_hist[rv // bin_size] += 1
    rec = np.empty(1, dtype=kept_dtype)
    rec["ru"][0] = ru
    rec["rv"][0] = rv
    for name in edge_attr_names:
        if name in best_val:
            rec[name][0] = best_val[name]
        else:
            rec[name][0] = _missing(kept_dtype[name].base)
    with open(kept_path, "wb") as f:
        f.write(memoryview(rec))
    return 0, deg_hist, [_EdgeKeepChunk(path=kept_path, count=1)]


def _process_edge_partition(
    path: Path,
    count: int,
    spill_dtype: np.dtype,
    kept_dtype: np.dtype,
    edge_attr_names: list[str],
    part_budget: int,
    io_buffer_budget: int,
    sorted_ids: np.ndarray,
    by_id: np.ndarray,
    n_nodes: int,
    hist_bins: int,
    bin_size: int,
    scratch: Path,
    next_id: itertools.count,
    counter_lock: threading.Lock,
) -> tuple[int, np.ndarray, list[_EdgeKeepChunk]]:
    deg_hist = np.zeros(hist_bins, dtype=np.int64)
    if count == 0 or not path.exists():
        path.unlink(missing_ok=True)
        return 0, deg_hist, []

    def _alloc_id() -> int:
        with counter_lock:
            return next(next_id)

    file_bytes = count * spill_dtype.itemsize
    if file_bytes * _SORT_OVERHEAD <= part_budget:
        recs = np.fromfile(path, dtype=spill_dtype)
        path.unlink(missing_ok=True)
        recs = recs[np.argsort(recs["seq"], kind="mergesort")]
        fields: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for idx, name in enumerate(edge_attr_names):
            pres = _unpack_present_mask(recs["_present"], idx)
            fields[name] = (recs[name], pres)
        (u_d, v_d), out_fields = _last_present([recs["u"], recs["v"]], fields)
        del recs, fields

        at_u = np.searchsorted(sorted_ids, u_d)
        at_u[at_u == n_nodes] = 0
        known_u = sorted_ids[at_u] == u_d
        ru_all = by_id[at_u]

        at_v = np.searchsorted(sorted_ids, v_d)
        at_v[at_v == n_nodes] = 0
        known_v = sorted_ids[at_v] == v_d
        rv_all = by_id[at_v]

        keep = known_u & known_v & (u_d != v_d)
        n_keep = int(keep.sum())
        dropped = len(u_d) - n_keep
        if n_keep == 0:
            return dropped, deg_hist, []

        ru = ru_all[keep]
        rv = rv_all[keep]
        deg_hist += np.bincount(ru // bin_size, minlength=hist_bins)
        deg_hist += np.bincount(rv // bin_size, minlength=hist_bins)

        kept = np.empty(n_keep, dtype=kept_dtype)
        kept["ru"] = ru
        kept["rv"] = rv
        for name, vals in out_fields.items():
            kept[name] = vals[keep]
        kept_path = scratch / f"p2_kept_{_alloc_id():06d}.bin"
        with open(kept_path, "wb") as f:
            f.write(memoryview(kept))
        return dropped, deg_hist, [_EdgeKeepChunk(path=kept_path, count=n_keep)]

    # Subdivide over-budget edge partition by u range, else by v range
    chunk_rows = max(64, part_budget // (4 * spill_dtype.itemsize))
    sample_cap = min(8192, count)
    sample_u = np.empty(sample_cap, dtype=ID_DTYPE)
    sample_v = np.empty(sample_cap, dtype=ID_DTYPE)
    rng = np.random.default_rng(0)
    seen = 0
    min_u = max_u = min_v = max_v = 0
    first_chunk = True
    with open(path, "rb") as f:
        while True:
            chunk = np.fromfile(f, dtype=spill_dtype, count=chunk_rows)
            if len(chunk) == 0:
                break
            cu_min, cu_max = int(chunk["u"].min()), int(chunk["u"].max())
            cv_min, cv_max = int(chunk["v"].min()), int(chunk["v"].max())
            if first_chunk:
                min_u, max_u, min_v, max_v = cu_min, cu_max, cv_min, cv_max
                first_chunk = False
            else:
                min_u, max_u = min(min_u, cu_min), max(max_u, cu_max)
                min_v, max_v = min(min_v, cv_min), max(max_v, cv_max)
            rem_seen = seen
            if seen < sample_cap:
                take = min(len(chunk), sample_cap - seen)
                sample_u[seen : seen + take] = chunk["u"][:take]
                sample_v[seen : seen + take] = chunk["v"][:take]
                seen += take
                rem_slice = chunk[take:]
            else:
                rem_slice = chunk
            if len(rem_slice) > 0:
                idx = rng.integers(0, rem_seen + np.arange(1, len(rem_slice) + 1))
                for h in np.flatnonzero(idx < sample_cap).tolist():
                    sample_u[int(idx[h])] = rem_slice["u"][h]
                    sample_v[int(idx[h])] = rem_slice["v"][h]
                seen += len(rem_slice)

    if min_u == max_u and min_v == max_v:
        kept_path = scratch / f"p2_kept_{_alloc_id():06d}.bin"
        return _reduce_single_edge_file(
            path,
            spill_dtype,
            kept_dtype,
            edge_attr_names,
            chunk_rows,
            sorted_ids,
            by_id,
            n_nodes,
            hist_bins,
            bin_size,
            kept_path,
        )

    sub_q = max(2, min(64, math.ceil(file_bytes * _SORT_OVERHEAD / part_budget)))
    split_on_u = min_u != max_u
    if split_on_u:
        splits = _quantile_splits(sample_u[:seen], sub_q)
        if len(splits) == 0:
            splits = np.array(
                [np.uint64(min_u + (max_u - min_u + 1) // 2)], dtype=ID_DTYPE
            )
    else:
        splits = _quantile_splits(sample_v[:seen], sub_q)
        if len(splits) == 0:
            splits = np.array(
                [np.uint64(min_v + (max_v - min_v + 1) // 2)], dtype=ID_DTYPE
            )

    num_sub = len(splits) + 1
    sub_prefix = f"p2_sub_{_alloc_id():06d}"
    writer = _BucketSpillWriter(
        scratch,
        sub_prefix,
        num_sub,
        spill_dtype,
        max(4096, min(io_buffer_budget, part_budget // 4)),
    )
    with open(path, "rb") as f:
        while True:
            chunk = np.fromfile(f, dtype=spill_dtype, count=chunk_rows)
            if len(chunk) == 0:
                break
            vals = chunk["u"] if split_on_u else chunk["v"]
            bids = np.searchsorted(splits, vals, side="right")
            writer.append_grouped(bids, chunk)
    writer.flush()
    path.unlink(missing_ok=True)

    total_dropped = 0
    all_chunks: list[_EdgeKeepChunk] = []
    for sq_idx in range(num_sub):
        d_sub, h_sub, c_sub = _process_edge_partition(
            writer.paths[sq_idx],
            int(writer.counts[sq_idx]),
            spill_dtype,
            kept_dtype,
            edge_attr_names,
            part_budget,
            io_buffer_budget,
            sorted_ids,
            by_id,
            n_nodes,
            hist_bins,
            bin_size,
            scratch,
            next_id,
            counter_lock,
        )
        total_dropped += d_sub
        deg_hist += h_sub
        all_chunks.extend(c_sub)
    return total_dropped, deg_hist, all_chunks


def _write_single_row_dst(
    path: Path,
    count: int,
    r0: int,
    e0: int,
    he_dtype: np.dtype,
    edge_attr_names: list[str],
    folder: Path,
    part_budget: int,
    io_buffer_budget: int,
    scratch: Path,
    next_id: itertools.count,
    counter_lock: threading.Lock,
) -> None:
    if count == 0 or not path.exists():
        path.unlink(missing_ok=True)
        return
    file_bytes = count * he_dtype.itemsize
    if file_bytes * _SORT_OVERHEAD <= part_budget or count <= 1:
        part = np.fromfile(path, dtype=he_dtype)
        path.unlink(missing_ok=True)
        order = np.argsort(part["dst"], kind="mergesort")
        e1 = e0 + len(part)
        mm_nbr = open_memmap(folder / "nbr.npy", mode="r+")
        try:
            mm_nbr[e0:e1] = part["dst"][order]
        finally:
            del mm_nbr
        for name in edge_attr_names:
            mm_attr = open_memmap(folder / f"edge_{name}.npy", mode="r+")
            try:
                mm_attr[e0:e1] = part[name][order]
            finally:
                del mm_attr
        return

    chunk_rows = max(64, part_budget // (4 * he_dtype.itemsize))
    sample_cap = min(8192, count)
    sample_dst = np.empty(sample_cap, dtype=ROW_DTYPE)
    rng = np.random.default_rng(0)
    seen = 0
    min_d = max_d = 0
    first_c = True
    with open(path, "rb") as f:
        while True:
            chunk = np.fromfile(f, dtype=he_dtype, count=chunk_rows)
            if len(chunk) == 0:
                break
            cd_min, cd_max = int(chunk["dst"].min()), int(chunk["dst"].max())
            if first_c:
                min_d, max_d = cd_min, cd_max
                first_c = False
            else:
                min_d, max_d = min(min_d, cd_min), max(max_d, cd_max)
            seen = _reservoir_add(sample_dst, seen, chunk["dst"], rng)

    if min_d >= max_d:
        part = np.fromfile(path, dtype=he_dtype)
        path.unlink(missing_ok=True)
        e1 = e0 + len(part)
        mm_nbr = open_memmap(folder / "nbr.npy", mode="r+")
        try:
            mm_nbr[e0:e1] = part["dst"]
        finally:
            del mm_nbr
        for name in edge_attr_names:
            mm_attr = open_memmap(folder / f"edge_{name}.npy", mode="r+")
            try:
                mm_attr[e0:e1] = part[name]
            finally:
                del mm_attr
        return

    sub_d = max(2, min(64, math.ceil(file_bytes * _SORT_OVERHEAD / part_budget)))
    splits = _quantile_splits(sample_dst[:seen], sub_d)
    if len(splits) == 0:
        splits = np.array([min_d + (max_d - min_d + 1) // 2], dtype=ROW_DTYPE)
    num_sub = len(splits) + 1
    with counter_lock:
        sub_id = next(next_id)
    writer = _BucketSpillWriter(
        scratch,
        f"p3_dst_{sub_id:06d}",
        num_sub,
        he_dtype,
        max(4096, min(io_buffer_budget, part_budget // 4)),
    )
    with open(path, "rb") as f:
        while True:
            chunk = np.fromfile(f, dtype=he_dtype, count=chunk_rows)
            if len(chunk) == 0:
                break
            bids = np.searchsorted(splits, chunk["dst"], side="right")
            writer.append_grouped(bids, chunk)
    writer.flush()
    path.unlink(missing_ok=True)

    cur_e = e0
    for sd_idx in range(num_sub):
        sd_count = int(writer.counts[sd_idx])
        _write_single_row_dst(
            writer.paths[sd_idx],
            sd_count,
            r0,
            cur_e,
            he_dtype,
            edge_attr_names,
            folder,
            part_budget,
            io_buffer_budget,
            scratch,
            next_id,
            counter_lock,
        )
        cur_e += sd_count


def _write_csr_partition(
    path: Path,
    count: int,
    r0: int,
    r1: int,
    e0: int,
    he_dtype: np.dtype,
    edge_attr_names: list[str],
    folder: Path,
    part_budget: int,
    io_buffer_budget: int,
    scratch: Path,
    next_id: itertools.count,
    counter_lock: threading.Lock,
) -> None:
    rows_p = r1 - r0
    if count == 0 or not path.exists():
        path.unlink(missing_ok=True)
        if rows_p > 0:
            mm_ind = open_memmap(folder / "indptr.npy", mode="r+")
            try:
                mm_ind[r0 + 1 : r1 + 1] = e0
            finally:
                del mm_ind
        return

    file_bytes = count * he_dtype.itemsize
    if file_bytes * _SORT_OVERHEAD > part_budget and rows_p > 1:
        # Subdivide by source row range so each sub-partition fits in part_budget
        chunk_rows = max(64, part_budget // (4 * he_dtype.itemsize))
        sub_p = max(
            2, min(rows_p, math.ceil(file_bytes * _SORT_OVERHEAD / part_budget))
        )
        bounds = np.unique(np.linspace(r0, r1, sub_p + 1, dtype=ROW_DTYPE))
        if len(bounds) < 2:
            bounds = np.array([r0, r1], dtype=ROW_DTYPE)
        num_sub = len(bounds) - 1
        with counter_lock:
            sub_id = next(next_id)
        writer = _BucketSpillWriter(
            scratch,
            f"p3_sub_{sub_id:06d}",
            num_sub,
            he_dtype,
            max(4096, min(io_buffer_budget, part_budget // 4)),
        )
        with open(path, "rb") as f:
            while True:
                chunk = np.fromfile(f, dtype=he_dtype, count=chunk_rows)
                if len(chunk) == 0:
                    break
                bids = np.searchsorted(bounds[1:-1], chunk["src"], side="right")
                writer.append_grouped(bids, chunk)
        writer.flush()
        path.unlink(missing_ok=True)

        sub_e = e0
        for sp_idx in range(num_sub):
            sp_count = int(writer.counts[sp_idx])
            _write_csr_partition(
                writer.paths[sp_idx],
                sp_count,
                int(bounds[sp_idx]),
                int(bounds[sp_idx + 1]),
                sub_e,
                he_dtype,
                edge_attr_names,
                folder,
                part_budget,
                io_buffer_budget,
                scratch,
                next_id,
                counter_lock,
            )
            sub_e += sp_count
        return

    # Base case: single row exceeding part_budget -> subdivide by dst range
    if file_bytes * _SORT_OVERHEAD > part_budget and rows_p == 1:
        mm_ind = open_memmap(folder / "indptr.npy", mode="r+")
        try:
            mm_ind[r0 + 1 : r1 + 1] = e0 + count
        finally:
            del mm_ind
        _write_single_row_dst(
            path,
            count,
            r0,
            e0,
            he_dtype,
            edge_attr_names,
            folder,
            part_budget,
            io_buffer_budget,
            scratch,
            next_id,
            counter_lock,
        )
        return

    # Base case: fits in part_budget (or single row)
    part = np.fromfile(path, dtype=he_dtype)
    path.unlink(missing_ok=True)
    order = np.lexsort((part["dst"], part["src"]))
    src_sorted = part["src"][order]
    counts = np.bincount(src_sorted - r0, minlength=rows_p)
    mm_ind = open_memmap(folder / "indptr.npy", mode="r+")
    try:
        mm_ind[r0 + 1 : r1 + 1] = np.cumsum(counts, dtype=ROW_DTYPE) + e0
    finally:
        del mm_ind

    e1 = e0 + len(part)
    mm_nbr = open_memmap(folder / "nbr.npy", mode="r+")
    try:
        mm_nbr[e0:e1] = part["dst"][order]
    finally:
        del mm_nbr

    for name in edge_attr_names:
        mm_attr = open_memmap(folder / f"edge_{name}.npy", mode="r+")
        try:
            mm_attr[e0:e1] = part[name][order]
        finally:
            del mm_attr


def finalize_out_of_core(
    db: CSRGraphDataBase,
    paths: list[Path],
    memory_budget: int,
    *,
    num_workers: int = 1,
) -> None:
    """Execute the 4-pass out-of-core CSR finalize under ``db``'s lock."""
    t_start = time.perf_counter()
    db._arrays = None
    db._reload_meta()

    params = _budget_params(db, memory_budget, num_workers)
    prev_gen = db.meta.get("generation")
    prev_folder = db.path / str(prev_gen) if prev_gen is not None else None
    n_existing = int(db.meta["num_nodes"]) if prev_folder is not None else 0
    m_existing = int(db.meta["num_edges"]) if prev_folder is not None else 0

    _check_min_budget(memory_budget, n_existing, params, "existing nodes")

    ndims = db.ndims
    pos_attr = db.position_attribute
    node_attr_names = list(db.meta["node_attrs"])
    edge_attr_names = list(db.meta["edge_attrs"])

    node_paths = [
        (ord_idx, p) for ord_idx, p in enumerate(paths) if p.name.startswith("nodes-")
    ]
    edge_paths = [
        (ord_idx, p) for ord_idx, p in enumerate(paths) if p.name.startswith("edges-")
    ]

    # Reserve IO buffer budget scaled cleanly to budget
    rem_existing = max(0, memory_budget - 16 * n_existing)
    io_buffer_budget = max(1024, min(32 * 1024 * 1024, rem_existing // 8))
    stream_chunk_rows = max(
        256, min(1_000_000, io_buffer_budget // max(params["r_n"], params["r_e"], 64))
    )

    scratch = db.path / f".finalize-{uuid.uuid4().hex}"
    scratch.mkdir(parents=True, exist_ok=True)
    generation = f"arrays-{uuid.uuid4().hex[:12]}"
    out_folder = db.path / generation
    committed = False

    try:
        # -----------------------------------------------------------------
        # Pass 0: Stream node segments (if any) for origin, counts & sample
        # -----------------------------------------------------------------
        t0 = time.perf_counter()
        n_pending_nodes = 0
        min_pos: np.ndarray | None = None
        has_missing_pos = False
        reservoir_cap = min(
            _MAX_SAMPLE_SIZE,
            max(256, io_buffer_budget // max(8 * ndims * 2, 16)),
        )
        sample_pos = np.empty((reservoir_cap, ndims), dtype=np.float64)
        sample_ids = np.empty(reservoir_cap, dtype=ID_DTYPE)
        sample_seen = 0
        sample_id_seen = 0
        rng = np.random.default_rng(0)
        rng_id = np.random.default_rng(1)

        for _, p in node_paths:
            for batch in _iter_segment_batches(p):
                if len(batch) == 0:
                    continue
                n_pending_nodes += len(batch)
                pos_b = np.asarray(batch[pos_attr], dtype=np.float64).reshape(
                    len(batch), ndims
                )
                pres_pos = CSRGraphDataBase._present(pos_b)
                if not bool(np.all(pres_pos)):
                    has_missing_pos = True
                    valid_pos = pos_b[pres_pos]
                else:
                    valid_pos = pos_b
                if len(valid_pos) > 0:
                    bmin = valid_pos.min(axis=0)
                    min_pos = bmin if min_pos is None else np.minimum(min_pos, bmin)
                    sample_seen = _reservoir_add(
                        sample_pos, sample_seen, valid_pos, rng
                    )
                sample_id_seen = _reservoir_add(
                    sample_ids,
                    sample_id_seen,
                    np.asarray(batch["id"], dtype=ID_DTYPE),
                    rng_id,
                )

        has_node_records = n_pending_nodes > 0
        edges_only = (
            prev_folder is not None
            and not has_node_records
            and db.meta.get("origin") is not None
        )

        if (
            not edges_only
            and has_node_records
            and prev_folder is not None
            and n_existing > 0
        ):
            pos_file = prev_folder / f"node_{pos_attr}.npy"
            ids_file_p0 = prev_folder / "ids.npy"
            for start in range(0, n_existing, stream_chunk_rows):
                stop = min(n_existing, start + stream_chunk_rows)
                pos_c = (
                    _load_slice(pos_file, start, stop)
                    .reshape(-1, ndims)
                    .astype(np.float64)
                )
                pres_pos = CSRGraphDataBase._present(pos_c)
                if not bool(np.all(pres_pos)):
                    has_missing_pos = True
                    valid_pos = pos_c[pres_pos]
                else:
                    valid_pos = pos_c
                if len(valid_pos) > 0:
                    cmin = valid_pos.min(axis=0)
                    min_pos = cmin if min_pos is None else np.minimum(min_pos, cmin)
                    sample_seen = _reservoir_add(
                        sample_pos, sample_seen, valid_pos, rng
                    )
                id_c = _load_slice(ids_file_p0, start, stop)
                sample_id_seen = _reservoir_add(
                    sample_ids, sample_id_seen, id_c, rng_id
                )

        logger.debug(
            "Pass 0 scan: existing_nodes=%d pending_nodes=%d edges_only=%s missing_pos=%s elapsed=%.4fs",
            n_existing,
            n_pending_nodes,
            edges_only,
            has_missing_pos,
            time.perf_counter() - t0,
        )

        out_folder.mkdir(parents=True, exist_ok=True)

        # -----------------------------------------------------------------
        # Pass 1: Nodes (or Edges-Only Hard-Link Fast Path)
        # -----------------------------------------------------------------
        t1 = time.perf_counter()
        if edges_only:
            del sample_ids
            assert prev_folder is not None
            for fname in (
                "ids.npy",
                "cell_keys.npy",
                "cell_start.npy",
                *(f"node_{name}.npy" for name in node_attr_names),
            ):
                _hardlink_or_copy(prev_folder / fname, out_folder / fname)
            origin = np.asarray(db.meta["origin"], dtype=np.float64)
            bounds = db.meta.get("bounds")
            n = n_existing
        else:
            origin = (
                np.floor(min_pos / db.cell_size) * db.cell_size
                if min_pos is not None
                else np.zeros(ndims, dtype=np.float64)
            )
            n_raw_nodes = n_existing + n_pending_nodes
            if n_raw_nodes == 0:
                del sample_ids
                n = 0
                bounds = None
                np.save(out_folder / "ids.npy", np.zeros(0, dtype=ID_DTYPE))
                np.save(out_folder / "cell_keys.npy", np.zeros(0, dtype=np.uint64))
                np.save(out_folder / "cell_start.npy", np.zeros(1, dtype=ROW_DTYPE))
                for name in node_attr_names:
                    dtype, *shape = _field(db.meta["node_attrs"][name])
                    np.save(
                        out_folder / f"node_{name}.npy",
                        np.zeros((0, *(shape[0] if shape else ())), dtype=dtype),
                    )
            else:
                # Compute Pass 1 worker budget and initial bucket splits
                n_budget_hint = max(
                    n_existing,
                    min(
                        n_raw_nodes,
                        max(
                            0,
                            (
                                memory_budget
                                - params["min_io_buffers"]
                                - 2 * params["min_bucket_bytes"]
                            )
                            // 32,
                        ),
                    ),
                )
                p1_avail = max(
                    params["min_bucket_bytes"],
                    memory_budget - 16 * n_budget_hint - io_buffer_budget,
                )
                p1_workers = min(num_workers, 4)
                p1_worker_budget = max(
                    params["min_bucket_bytes"], p1_avail // p1_workers
                )
                est_b = max(
                    1,
                    math.ceil(
                        _SORT_OVERHEAD * n_raw_nodes * params["r_n"] / p1_worker_budget
                    ),
                )
                est_b = min(est_b, _MAX_INITIAL_PARTITIONS)

                if has_missing_pos:
                    splits = _quantile_splits(sample_ids[:sample_id_seen], est_b)
                else:
                    sample_cells = np.floor(
                        (sample_pos[:sample_seen] - origin) / db.cell_size
                    ).astype(np.int64)
                    sample_keys = _interleave(sample_cells)
                    splits = _quantile_splits(sample_keys, est_b)
                    del sample_cells, sample_keys
                del sample_ids
                num_buckets = len(splits) + 1

                spill_dtype, leaf_dtype = _build_node_record_dtype(db)
                node_writer = _BucketSpillWriter(
                    scratch,
                    "p1a_b" if has_missing_pos else "p1_b",
                    num_buckets,
                    spill_dtype,
                    max(4096, min(io_buffer_budget, p1_worker_budget // 4)),
                )

                # Stream existing nodes (seq = 0 .. n_existing - 1)
                if prev_folder is not None and n_existing > 0:
                    for start in range(0, n_existing, stream_chunk_rows):
                        stop = min(n_existing, start + stream_chunk_rows)
                        c_ids = _load_slice(prev_folder / "ids.npy", start, stop)
                        c_seq = np.arange(start, stop, dtype=np.uint64)
                        attr_vals: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                        for name in node_attr_names:
                            vals = _load_slice(
                                prev_folder / f"node_{name}.npy", start, stop
                            )
                            attr_vals[name] = (vals, CSRGraphDataBase._present(vals))
                        if has_missing_pos:
                            c_keys = np.zeros(len(c_ids), dtype=np.uint64)
                            route_vals = c_ids
                        else:
                            c_pos = np.asarray(
                                attr_vals[pos_attr][0], dtype=np.float64
                            ).reshape(len(c_ids), ndims)
                            c_keys = _interleave(
                                np.floor((c_pos - origin) / db.cell_size).astype(
                                    np.int64
                                )
                            )
                            route_vals = c_keys
                        recs = _make_node_records(
                            spill_dtype,
                            c_ids,
                            c_seq,
                            c_keys,
                            attr_vals,
                            node_attr_names,
                        )
                        bids = (
                            np.searchsorted(splits, route_vals, side="right")
                            if len(splits)
                            else np.zeros(len(c_ids), dtype=np.int64)
                        )
                        node_writer.append_grouped(bids, recs)

                # Stream pending node segments
                for ord_idx, p in node_paths:
                    rec_offset = 0
                    hi_seq = np.uint64(ord_idx + 1) << np.uint64(40)
                    for batch in _iter_segment_batches(p):
                        blen = len(batch)
                        if blen == 0:
                            continue
                        bnames = set(batch.dtype.names or ())
                        for s in range(0, blen, stream_chunk_rows):
                            e = min(blen, s + stream_chunk_rows)
                            sub = batch[s:e]
                            slen = len(sub)
                            c_ids = np.asarray(sub["id"], dtype=ID_DTYPE)
                            c_seq = hi_seq | (
                                np.arange(slen, dtype=np.uint64)
                                + np.uint64(rec_offset + s)
                            )
                            attr_vals = {}
                            for name in node_attr_names:
                                dtype, *shape = _field(db.meta["node_attrs"][name])
                                if name in bnames:
                                    vals = np.asarray(sub[name], dtype=dtype)
                                    pres = CSRGraphDataBase._present(vals)
                                else:
                                    vals = np.full(
                                        (slen, *(shape[0] if shape else ())),
                                        _missing(dtype),
                                        dtype=dtype,
                                    )
                                    pres = np.zeros(slen, dtype=bool)
                                attr_vals[name] = (vals, pres)
                            if has_missing_pos:
                                c_keys = np.zeros(slen, dtype=np.uint64)
                                route_vals = c_ids
                            else:
                                c_pos = np.asarray(
                                    attr_vals[pos_attr][0], dtype=np.float64
                                ).reshape(slen, ndims)
                                c_keys = _interleave(
                                    np.floor((c_pos - origin) / db.cell_size).astype(
                                        np.int64
                                    )
                                )
                                route_vals = c_keys
                            recs = _make_node_records(
                                spill_dtype,
                                c_ids,
                                c_seq,
                                c_keys,
                                attr_vals,
                                node_attr_names,
                            )
                            bids = (
                                np.searchsorted(splits, route_vals, side="right")
                                if len(splits)
                                else np.zeros(slen, dtype=np.int64)
                            )
                            node_writer.append_grouped(bids, recs)
                        rec_offset += blen

                node_writer.flush()

                next_leaf_id = itertools.count()
                counter_lock = threading.Lock()
                if has_missing_pos:
                    # Stage 1A: Deduplicate by id across id-range buckets
                    id_args = [
                        (
                            node_writer.paths[b],
                            int(node_writer.counts[b]),
                            spill_dtype,
                            leaf_dtype,
                            node_attr_names,
                            p1_worker_budget,
                            io_buffer_budget,
                            pos_attr,
                            ndims,
                            scratch,
                            next_leaf_id,
                            counter_lock,
                        )
                        for b in range(num_buckets)
                    ]
                    if p1_workers > 1 and num_buckets > 1:
                        with ThreadPoolExecutor(max_workers=p1_workers) as pool:
                            id_chunks_nested = list(
                                pool.map(lambda a: _dedup_id_bucket(*a), id_args)
                            )
                    else:
                        id_chunks_nested = [_dedup_id_bucket(*a) for a in id_args]
                    dedup_chunks = [c for sub in id_chunks_nested for c in sub]
                    n_dedup = sum(c.count for c in dedup_chunks)
                    _check_min_budget(memory_budget, n_dedup, params, "nodes")

                    if n_dedup == 0:
                        leaves = []
                    else:
                        still_nan = any(c.has_nan_pos for c in dedup_chunks)
                        if still_nan:
                            origin = np.full(ndims, np.nan, dtype=np.float64)
                            morton_splits = np.empty(0, dtype=np.uint64)
                        else:
                            valid_mins = [
                                c.min_valid_pos
                                for c in dedup_chunks
                                if c.min_valid_pos is not None
                            ]
                            dedup_min = np.min(np.stack(valid_mins, axis=0), axis=0)
                            origin = np.floor(dedup_min / db.cell_size) * db.cell_size
                            est_b2 = min(
                                _MAX_INITIAL_PARTITIONS,
                                max(
                                    1,
                                    math.ceil(
                                        _SORT_OVERHEAD
                                        * n_dedup
                                        * params["r_n"]
                                        / p1_worker_budget
                                    ),
                                ),
                            )
                            s_parts = [
                                c.sample_pos
                                for c in dedup_chunks
                                if len(c.sample_pos) > 0
                            ]
                            if s_parts:
                                dedup_sample = np.concatenate(s_parts, axis=0)
                                s_cells = np.floor(
                                    (dedup_sample - origin) / db.cell_size
                                ).astype(np.int64)
                                morton_splits = _quantile_splits(
                                    _interleave(s_cells), est_b2
                                )
                                del dedup_sample, s_cells
                            else:
                                morton_splits = np.empty(0, dtype=np.uint64)

                        morton_dtype = np.dtype(
                            [
                                ("key", np.uint64),
                                ("id", ID_DTYPE),
                                *[
                                    (nm, *_field(db.meta["node_attrs"][nm]))
                                    for nm in node_attr_names
                                ],
                            ]
                        )
                        num_m_buckets = len(morton_splits) + 1
                        m_writer = _BucketSpillWriter(
                            scratch,
                            "p1b_b",
                            num_m_buckets,
                            morton_dtype,
                            max(4096, min(io_buffer_budget, p1_worker_budget // 4)),
                        )
                        for dc in dedup_chunks:
                            with open(dc.path, "rb") as f:
                                while True:
                                    chunk = np.fromfile(
                                        f, dtype=leaf_dtype, count=stream_chunk_rows
                                    )
                                    if len(chunk) == 0:
                                        break
                                    c_pos = np.asarray(
                                        chunk[pos_attr], dtype=np.float64
                                    ).reshape(len(chunk), ndims)
                                    c_keys = _interleave(
                                        np.floor(
                                            (c_pos - origin) / db.cell_size
                                        ).astype(np.int64)
                                    )
                                    m_recs = np.empty(len(chunk), dtype=morton_dtype)
                                    m_recs["key"] = c_keys
                                    m_recs["id"] = chunk["id"]
                                    for nm in node_attr_names:
                                        m_recs[nm] = chunk[nm]
                                    bids = (
                                        np.searchsorted(
                                            morton_splits, c_keys, side="right"
                                        )
                                        if len(morton_splits)
                                        else np.zeros(len(chunk), dtype=np.int64)
                                    )
                                    m_writer.append_grouped(bids, m_recs)
                            dc.path.unlink(missing_ok=True)
                        m_writer.flush()

                        m_args = [
                            (
                                m_writer.paths[b],
                                int(m_writer.counts[b]),
                                morton_dtype,
                                leaf_dtype,
                                node_attr_names,
                                p1_worker_budget,
                                io_buffer_budget,
                                pos_attr,
                                ndims,
                                scratch,
                                next_leaf_id,
                                counter_lock,
                            )
                            for b in range(num_m_buckets)
                        ]
                        if p1_workers > 1 and num_m_buckets > 1:
                            with ThreadPoolExecutor(max_workers=p1_workers) as pool:
                                bucket_leaves = list(
                                    pool.map(
                                        lambda a: _sort_morton_leaf_bucket(*a), m_args
                                    )
                                )
                        else:
                            bucket_leaves = [
                                _sort_morton_leaf_bucket(*a) for a in m_args
                            ]
                        leaves = [leaf for sublist in bucket_leaves for leaf in sublist]
                else:
                    # Standard single-stage Morton-bucketed dedup & sort
                    bucket_args = [
                        (
                            node_writer.paths[b],
                            int(node_writer.counts[b]),
                            spill_dtype,
                            leaf_dtype,
                            node_attr_names,
                            p1_worker_budget,
                            io_buffer_budget,
                            origin,
                            db.cell_size,
                            pos_attr,
                            ndims,
                            scratch,
                            next_leaf_id,
                            counter_lock,
                        )
                        for b in range(num_buckets)
                    ]
                    if p1_workers > 1 and num_buckets > 1:
                        with ThreadPoolExecutor(max_workers=p1_workers) as pool:
                            bucket_leaves = list(
                                pool.map(
                                    lambda a: _process_node_bucket(*a), bucket_args
                                )
                            )
                    else:
                        bucket_leaves = [_process_node_bucket(*a) for a in bucket_args]

                    leaves = [leaf for sublist in bucket_leaves for leaf in sublist]

                # Aggregate exact n, bounds, and cell counts across ordered leaves
                n = sum(leaf.count for leaf in leaves)
                _check_min_budget(memory_budget, n, params, "nodes")

                if n == 0:
                    bounds = None
                    np.save(out_folder / "ids.npy", np.zeros(0, dtype=ID_DTYPE))
                    np.save(out_folder / "cell_keys.npy", np.zeros(0, dtype=np.uint64))
                    np.save(out_folder / "cell_start.npy", np.zeros(1, dtype=ROW_DTYPE))
                    for name in node_attr_names:
                        dtype, *shape = _field(db.meta["node_attrs"][name])
                        np.save(
                            out_folder / f"node_{name}.npy",
                            np.zeros((0, *(shape[0] if shape else ())), dtype=dtype),
                        )
                else:
                    global_min_pos = np.min(
                        np.stack([leaf.min_pos for leaf in leaves], axis=0), axis=0
                    )
                    global_max_pos = np.max(
                        np.stack([leaf.max_pos for leaf in leaves], axis=0), axis=0
                    )
                    bounds = [global_min_pos.tolist(), global_max_pos.tolist()]

                    # Merge adjacent cell boundaries (single-cell id-subdivision shares keys)
                    merged_cell_keys: list[int] = []
                    merged_cell_counts: list[int] = []
                    for leaf in leaves:
                        for ck, cc in zip(
                            leaf.cell_keys.tolist(),
                            leaf.cell_counts.tolist(),
                            strict=True,
                        ):
                            if merged_cell_keys and merged_cell_keys[-1] == ck:
                                merged_cell_counts[-1] += cc
                            else:
                                merged_cell_keys.append(ck)
                                merged_cell_counts.append(cc)

                    np.save(
                        out_folder / "cell_keys.npy",
                        np.asarray(merged_cell_keys, dtype=np.uint64),
                    )
                    cell_starts = np.empty(len(merged_cell_keys) + 1, dtype=ROW_DTYPE)
                    cell_starts[0] = 0
                    np.cumsum(
                        np.asarray(merged_cell_counts, dtype=ROW_DTYPE),
                        out=cell_starts[1:],
                    )
                    np.save(out_folder / "cell_start.npy", cell_starts)
                    del merged_cell_keys, merged_cell_counts, cell_starts

                    # Preallocate output .npy files via open_memmap
                    mm_ids = open_memmap(
                        out_folder / "ids.npy", mode="w+", dtype=ID_DTYPE, shape=(n,)
                    )
                    del mm_ids
                    for name in node_attr_names:
                        dtype, *shape = _field(db.meta["node_attrs"][name])
                        mm_node = open_memmap(
                            out_folder / f"node_{name}.npy",
                            mode="w+",
                            dtype=dtype,
                            shape=(n, *(shape[0] if shape else ())),
                        )
                        del mm_node

                    # Copy leaves into disjoint slices (1 memmap open at a time)
                    array_targets = [
                        ("id", out_folder / "ids.npy"),
                        *(
                            (name, out_folder / f"node_{name}.npy")
                            for name in node_attr_names
                        ),
                    ]
                    offset = 0
                    for leaf in leaves:
                        recs = np.fromfile(leaf.path, dtype=leaf_dtype)
                        leaf.path.unlink(missing_ok=True)
                        cnt = len(recs)
                        for fld, fpath in array_targets:
                            mm = open_memmap(fpath, mode="r+")
                            try:
                                mm[offset : offset + cnt] = recs[fld]
                            finally:
                                del mm
                        del recs
                        offset += cnt

        del sample_pos
        _check_min_budget(memory_budget, n, params, "nodes")

        logger.debug(
            "Pass 1 nodes: n=%d edges_only=%s elapsed=%.4fs",
            n,
            edges_only,
            time.perf_counter() - t1,
        )

        # Build global 16*n index and detect moved node position across buckets
        t_idx = time.perf_counter()
        if n > 0:
            ids_mm = np.load(out_folder / "ids.npy", mmap_mode="r")
            try:
                by_id = np.argsort(ids_mm, kind="stable").astype(ROW_DTYPE, copy=False)
                sorted_ids = np.asarray(ids_mm[by_id], dtype=ID_DTYPE)
            finally:
                del ids_mm
            # Check duplicate IDs in chunks to avoid allocating full diff array
            for s in range(0, max(0, n - 1), 1_000_000):
                e = min(n - 1, s + 1_000_000)
                if np.any(sorted_ids[s + 1 : e + 1] == sorted_ids[s:e]):
                    raise ValueError(
                        "duplicate node id found across Morton buckets in "
                        f"{db.path}: a node's position changed between writes"
                    )
        else:
            by_id = np.zeros(0, dtype=ROW_DTYPE)
            sorted_ids = np.zeros(0, dtype=ID_DTYPE)

        logger.debug(
            "Global id index built: n=%d elapsed=%.4fs",
            n,
            time.perf_counter() - t_idx,
        )

        # -----------------------------------------------------------------
        # Pass 2 & Pass 3: Edges + CSR Construction
        # -----------------------------------------------------------------
        t2 = time.perf_counter()
        has_existing_edges = prev_folder is not None and m_existing > 0
        has_edge_work = n > 0 and (has_existing_edges or bool(edge_paths))

        if not has_edge_work:
            dropped_edges = 0
            num_edges = 0
            np.save(out_folder / "indptr.npy", np.zeros(n + 1, dtype=ROW_DTYPE))
            np.save(out_folder / "nbr.npy", np.zeros(0, dtype=ROW_DTYPE))
            for name in edge_attr_names:
                dtype, *shape = _field(db.meta["edge_attrs"][name])
                np.save(
                    out_folder / f"edge_{name}.npy",
                    np.zeros((0, *(shape[0] if shape else ())), dtype=dtype),
                )
        else:
            rem_after_index = max(
                params["min_bucket_bytes"] * 2,
                memory_budget - 16 * n - io_buffer_budget,
            )
            p2_workers = min(num_workers, 4)
            part_budget = max(params["min_bucket_bytes"], rem_after_index // p2_workers)

            pending_edge_bytes = sum(p.stat().st_size for _, p in edge_paths)
            est_edge_bytes = m_existing * params["r_e"] + pending_edge_bytes * max(
                1, params["r_e"] // 16
            )
            est_q = max(
                1,
                min(
                    _MAX_INITIAL_PARTITIONS,
                    math.ceil(_SORT_OVERHEAD * est_edge_bytes / part_budget),
                ),
            )
            u_splits = _quantile_splits(sorted_ids, est_q, assume_sorted=True)
            num_q = len(u_splits) + 1

            edge_spill_dtype, edge_kept_dtype, he_dtype = _build_edge_record_dtype(db)
            edge_writer = _BucketSpillWriter(
                scratch,
                "p2_q",
                num_q,
                edge_spill_dtype,
                max(4096, min(io_buffer_budget, part_budget // 4)),
            )

            # Pass 2a: Stream existing edges in row order (ids[owner] < ids[nbr])
            if has_existing_edges and prev_folder is not None:
                indptr_file = prev_folder / "indptr.npy"
                nbr_file = prev_folder / "nbr.npy"
                ids_file = prev_folder / "ids.npy"
                # Load ids once? No, sorted_ids/by_id is already 16*n; we can read
                # prev_folder/ids.npy slices or if prev == current (edges_only) reuse!
                existing_seq = 0
                r0 = 0
                indptr_mm = np.load(indptr_file, mmap_mode="r")
                try:
                    n_prev = len(indptr_mm) - 1
                    while r0 < n_prev:
                        e_start = int(indptr_mm[r0])
                        target_e = e_start + stream_chunk_rows
                        r1 = int(
                            np.searchsorted(indptr_mm[r0 + 1 :], target_e, side="right")
                            + r0
                        )
                        r1 = min(n_prev, max(r0 + 1, r1))
                        e_end = int(indptr_mm[r1])
                        if e_end > e_start:
                            if r1 == r0 + 1 and (e_end - e_start) > stream_chunk_rows:
                                slices = [
                                    (
                                        se0,
                                        min(e_end, se0 + stream_chunk_rows),
                                        np.full(
                                            min(e_end, se0 + stream_chunk_rows) - se0,
                                            r0,
                                            dtype=ROW_DTYPE,
                                        ),
                                    )
                                    for se0 in range(e_start, e_end, stream_chunk_rows)
                                ]
                            else:
                                counts = np.diff(
                                    np.asarray(indptr_mm[r0 : r1 + 1], dtype=ROW_DTYPE)
                                )
                                slices = [
                                    (
                                        e_start,
                                        e_end,
                                        np.repeat(
                                            np.arange(r0, r1, dtype=ROW_DTYPE), counts
                                        ),
                                    )
                                ]
                            for se0, se1, owner in slices:
                                nbr_slice = _load_slice(nbr_file, se0, se1)
                                ids_mm = np.load(ids_file, mmap_mode="r")
                                try:
                                    u_ids = np.asarray(ids_mm[owner], dtype=ID_DTYPE)
                                    v_ids = np.asarray(
                                        ids_mm[nbr_slice], dtype=ID_DTYPE
                                    )
                                finally:
                                    del ids_mm
                                once = np.flatnonzero(u_ids < v_ids)
                                if len(once) > 0:
                                    u_once = u_ids[once]
                                    v_once = v_ids[once]
                                    seq_once = np.arange(
                                        existing_seq,
                                        existing_seq + len(once),
                                        dtype=np.uint64,
                                    )
                                    existing_seq += len(once)
                                    recs = np.empty(len(once), dtype=edge_spill_dtype)
                                    recs["u"] = u_once
                                    recs["v"] = v_once
                                    recs["seq"] = seq_once
                                    pres_cols: list[np.ndarray] = []
                                    for name in edge_attr_names:
                                        e_vals = _load_slice(
                                            prev_folder / f"edge_{name}.npy",
                                            se0,
                                            se1,
                                        )[once]
                                        recs[name] = e_vals
                                        pres_cols.append(
                                            CSRGraphDataBase._present(e_vals)
                                        )
                                    recs["_present"] = _pack_present_mask(
                                        pres_cols, len(once)
                                    )
                                    qids = (
                                        np.searchsorted(u_splits, u_once, side="right")
                                        if len(u_splits)
                                        else np.zeros(len(once), dtype=np.int64)
                                    )
                                    edge_writer.append_grouped(qids, recs)
                        r0 = r1
                finally:
                    del indptr_mm

            # Stream pending edge segments
            for ord_idx, p in edge_paths:
                rec_offset = 0
                hi_seq = np.uint64(ord_idx + 1) << np.uint64(40)
                for batch in _iter_segment_batches(p):
                    blen = len(batch)
                    if blen == 0:
                        continue
                    bnames = set(batch.dtype.names or ())
                    for s in range(0, blen, stream_chunk_rows):
                        e = min(blen, s + stream_chunk_rows)
                        sub = batch[s:e]
                        slen = len(sub)
                        u_c = np.asarray(sub["u"], dtype=ID_DTYPE)
                        v_c = np.asarray(sub["v"], dtype=ID_DTYPE)
                        recs = np.empty(slen, dtype=edge_spill_dtype)
                        recs["u"] = u_c
                        recs["v"] = v_c
                        recs["seq"] = hi_seq | (
                            np.arange(slen, dtype=np.uint64) + np.uint64(rec_offset + s)
                        )
                        pres_cols = []
                        for name in edge_attr_names:
                            dtype, *shape = _field(db.meta["edge_attrs"][name])
                            if name in bnames:
                                vals = np.asarray(sub[name], dtype=dtype)
                                pres = CSRGraphDataBase._present(vals)
                            else:
                                vals = np.full(
                                    (slen, *(shape[0] if shape else ())),
                                    _missing(dtype),
                                    dtype=dtype,
                                )
                                pres = np.zeros(slen, dtype=bool)
                            recs[name] = vals
                            pres_cols.append(pres)
                        recs["_present"] = _pack_present_mask(pres_cols, slen)
                        qids = (
                            np.searchsorted(u_splits, u_c, side="right")
                            if len(u_splits)
                            else np.zeros(slen, dtype=np.int64)
                        )
                        edge_writer.append_grouped(qids, recs)
                    rec_offset += blen

            edge_writer.flush()

            # Pass 2b: Per-Q-partition canonical dedup, ID->row, dropped & degree hist
            hist_bins = min(n, _HIST_BINS)
            bin_size = math.ceil(n / hist_bins)
            next_p2_id = itertools.count()
            p2_lock = threading.Lock()
            q_args = [
                (
                    edge_writer.paths[q],
                    int(edge_writer.counts[q]),
                    edge_spill_dtype,
                    edge_kept_dtype,
                    edge_attr_names,
                    part_budget,
                    io_buffer_budget,
                    sorted_ids,
                    by_id,
                    n,
                    hist_bins,
                    bin_size,
                    scratch,
                    next_p2_id,
                    p2_lock,
                )
                for q in range(num_q)
            ]
            if p2_workers > 1 and num_q > 1:
                with ThreadPoolExecutor(max_workers=p2_workers) as pool:
                    q_results = list(
                        pool.map(lambda a: _process_edge_partition(*a), q_args)
                    )
            else:
                q_results = [_process_edge_partition(*a) for a in q_args]

            dropped_edges = 0
            deg_hist = np.zeros(hist_bins, dtype=np.int64)
            kept_chunks: list[_EdgeKeepChunk] = []
            for d_q, h_q, c_q in q_results:
                dropped_edges += d_q
                deg_hist += h_q
                kept_chunks.extend(c_q)

            num_edges = sum(c.count for c in kept_chunks)
            total_he = 2 * num_edges

            # Free 16*n index before Pass 2c/3 to leave maximum headroom
            del sorted_ids, by_id

            logger.debug(
                "Pass 2a/2b edges: kept=%d dropped=%d elapsed=%.4fs",
                num_edges,
                dropped_edges,
                time.perf_counter() - t2,
            )

            # Pass 2c + Pass 3
            t3 = time.perf_counter()
            if num_edges == 0:
                np.save(out_folder / "indptr.npy", np.zeros(n + 1, dtype=ROW_DTYPE))
                np.save(out_folder / "nbr.npy", np.zeros(0, dtype=ROW_DTYPE))
                for name in edge_attr_names:
                    dtype, *shape = _field(db.meta["edge_attrs"][name])
                    np.save(
                        out_folder / f"edge_{name}.npy",
                        np.zeros((0, *(shape[0] if shape else ())), dtype=dtype),
                    )
            else:
                # Choose P half-edge partitions balanced via coarse degree histogram
                p_target = max(
                    1,
                    min(
                        n,
                        _MAX_INITIAL_PARTITIONS,
                        math.ceil(
                            _SORT_OVERHEAD * total_he * params["r_he"] / part_budget
                        ),
                    ),
                )
                cum_deg = np.cumsum(deg_hist)
                bound_list = [0]
                for p_idx in range(1, p_target):
                    target_he = (total_he * p_idx) // p_target
                    b_idx = int(np.searchsorted(cum_deg, target_he, side="left"))
                    row_b = min(n, max(bound_list[-1] + 1, b_idx * bin_size))
                    if row_b < n and row_b > bound_list[-1]:
                        bound_list.append(row_b)
                bound_list.append(n)
                row_bounds = np.asarray(bound_list, dtype=ROW_DTYPE)
                num_p = len(row_bounds) - 1

                he_writer = _BucketSpillWriter(
                    scratch,
                    "p3_he",
                    num_p,
                    he_dtype,
                    max(4096, min(io_buffer_budget, part_budget // 4)),
                )
                for kc in kept_chunks:
                    with open(kc.path, "rb") as f:
                        while True:
                            chunk = np.fromfile(
                                f, dtype=edge_kept_dtype, count=stream_chunk_rows
                            )
                            if len(chunk) == 0:
                                break
                            clen = len(chunk)
                            he_buf = np.empty(2 * clen, dtype=he_dtype)
                            he_buf["src"][:clen] = chunk["ru"]
                            he_buf["dst"][:clen] = chunk["rv"]
                            he_buf["src"][clen:] = chunk["rv"]
                            he_buf["dst"][clen:] = chunk["ru"]
                            for name in edge_attr_names:
                                he_buf[name][:clen] = chunk[name]
                                he_buf[name][clen:] = chunk[name]
                            pids = (
                                np.searchsorted(
                                    row_bounds[1:-1], he_buf["src"], side="right"
                                )
                                if num_p > 1
                                else np.zeros(2 * clen, dtype=np.int64)
                            )
                            he_writer.append_grouped(pids, he_buf)
                    kc.path.unlink(missing_ok=True)
                he_writer.flush()

                # Preallocate CSR output arrays via open_memmap
                mm_ind = open_memmap(
                    out_folder / "indptr.npy",
                    mode="w+",
                    dtype=ROW_DTYPE,
                    shape=(n + 1,),
                )
                mm_ind[0] = 0
                del mm_ind
                mm_nbr = open_memmap(
                    out_folder / "nbr.npy",
                    mode="w+",
                    dtype=ROW_DTYPE,
                    shape=(total_he,),
                )
                del mm_nbr
                for name in edge_attr_names:
                    dtype, *shape = _field(db.meta["edge_attrs"][name])
                    mm_attr = open_memmap(
                        out_folder / f"edge_{name}.npy",
                        mode="w+",
                        dtype=dtype,
                        shape=(total_he, *(shape[0] if shape else ())),
                    )
                    del mm_attr

                part_counts = he_writer.counts
                edge_offsets = np.empty(num_p + 1, dtype=ROW_DTYPE)
                edge_offsets[0] = 0
                np.cumsum(part_counts, dtype=ROW_DTYPE, out=edge_offsets[1:])

                next_p3_id = itertools.count()
                p3_lock = threading.Lock()
                p_args = [
                    (
                        he_writer.paths[p],
                        int(part_counts[p]),
                        int(row_bounds[p]),
                        int(row_bounds[p + 1]),
                        int(edge_offsets[p]),
                        he_dtype,
                        edge_attr_names,
                        out_folder,
                        part_budget,
                        io_buffer_budget,
                        scratch,
                        next_p3_id,
                        p3_lock,
                    )
                    for p in range(num_p)
                ]
                if p2_workers > 1 and num_p > 1:
                    with ThreadPoolExecutor(max_workers=p2_workers) as pool:
                        list(pool.map(lambda a: _write_csr_partition(*a), p_args))
                else:
                    for a in p_args:
                        _write_csr_partition(*a)

            logger.debug(
                "Pass 3 CSR build: num_edges=%d elapsed=%.4fs",
                num_edges,
                time.perf_counter() - t3,
            )

        if dropped_edges:
            logger.warning(
                "%d edges dropped: an endpoint is not a node of %s",
                dropped_edges,
                db.path,
            )

        # Atomic commit via factored helper
        db._commit_generation(
            generation,
            origin=origin.tolist(),
            bounds=bounds,
            num_nodes=n,
            num_edges=num_edges,
            dropped_edges=dropped_edges,
        )
        committed = True
        for path in paths:
            path.unlink(missing_ok=True)
        logger.debug(
            "Out-of-core finalize complete: n=%d m=%d dropped=%d total_elapsed=%.4fs",
            n,
            num_edges,
            dropped_edges,
            time.perf_counter() - t_start,
        )
    finally:
        if not committed:
            shutil.rmtree(out_folder, ignore_errors=True)
        shutil.rmtree(scratch, ignore_errors=True)
