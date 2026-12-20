"""Tests for the out-of-core CSR finalize engine."""

from __future__ import annotations

import errno
import json
import os
import shutil
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from funlib.geometry import Roi

from funlib.persistence.graphs import CSRGraphDataBase
from funlib.persistence.graphs._out_of_core import _BucketSpillWriter, _load_slice
from funlib.persistence.graphs.graph_database import AttributeType
from funlib.persistence.types import Vec


def _compare_dbs(pa: Path, pb: Path, seed: int = 0) -> None:
    meta_a = json.loads((pa / "meta.json").read_text())
    meta_b = json.loads((pb / "meta.json").read_text())
    assert set(meta_a) == set(meta_b)
    for k in meta_a:
        if k == "generation":
            continue
        if k in ("origin", "bounds") and meta_a[k] is not None:
            assert meta_b[k] is not None
            assert np.array_equal(
                np.asarray(meta_a[k], dtype=float),
                np.asarray(meta_b[k], dtype=float),
                equal_nan=True,
            ), f"meta[{k!r}] mismatch"
        else:
            assert meta_a[k] == meta_b[k], f"meta[{k!r}] mismatch"

    gen_a = meta_a["generation"]
    gen_b = meta_b["generation"]
    if gen_a is None:
        assert gen_b is None
    else:
        assert gen_b is not None
        da = pa / gen_a
        db = pb / gen_b
        files_a = sorted(p.name for p in da.glob("*.npy"))
        files_b = sorted(p.name for p in db.glob("*.npy"))
        assert files_a == files_b
        for name in files_a:
            aa = np.load(da / name)
            ab = np.load(db / name)
            assert aa.dtype == ab.dtype and aa.shape == ab.shape, name
            assert np.array_equal(aa, ab, equal_nan=True), name

    ga = CSRGraphDataBase(pa, mode="r")
    gb = CSRGraphDataBase(pb, mode="r")
    try:
        na, ea = ga.read_arrays()
        nb, eb = gb.read_arrays()
        assert set(na) == set(nb) and set(ea) == set(eb)
        for k in na:
            assert np.array_equal(na[k], nb[k], equal_nan=True)
        for k in ea:
            assert np.array_equal(ea[k], eb[k], equal_nan=True)

        bounds = meta_a.get("bounds")
        rng = np.random.default_rng(seed + 17)
        if bounds is not None and np.all(np.isfinite(bounds)):
            lo = np.asarray(bounds[0], dtype=float)
            hi = np.asarray(bounds[1], dtype=float)
            span = np.maximum(hi - lo, 1.0)
            for idx in range(3):
                begin = lo + rng.uniform(-0.1, 0.7, size=len(lo)) * span
                shape = np.maximum(rng.uniform(0.1, 0.8, size=len(lo)) * span, 1.0)
                roi = Roi(tuple(begin.tolist()), tuple(shape.tolist()))
                edge_ends = ("both", "u", "either")[idx % 3]
                ba_n, ba_e = ga.read_block(
                    roi,
                    context=float(meta_a["cell_size"][0]) * 0.5,
                    num_steps=idx,
                    edge_ends=edge_ends,
                )
                bb_n, bb_e = gb.read_block(
                    roi,
                    context=float(meta_b["cell_size"][0]) * 0.5,
                    num_steps=idx,
                    edge_ends=edge_ends,
                )
                for k in ba_n:
                    assert np.array_equal(ba_n[k], bb_n[k], equal_nan=True)
                for k in ba_e:
                    assert np.array_equal(ba_e[k], bb_e[k], equal_nan=True)
    finally:
        ga.close()
        gb.close()


def _write_pid(path: Path, pid: int, fn) -> None:
    with patch("os.getpid", return_value=pid):
        db = CSRGraphDataBase(path, mode="r+")
        with db.bulk_write_mode(worker=True):
            fn(db)
        db.close()


_VARIANTS = (
    "dup_pids",
    "partial_nan_vs_zero",
    "dropped_dups",
    "isolated_high_ids",
    "single_cell",
    "skewed_hubs",
    "vec_attrs",
    "multi_round",
    "edges_only",
    "empty",
    "edges_on_empty",
    "zero_edges",
    "neg_anisotropic",
    "ndims_1_no_edge_attrs",
)


def _populate_variant(path: Path, seed: int, variant: str) -> None:
    rng = np.random.default_rng(seed)
    if variant == "ndims_1_no_edge_attrs":
        db = CSRGraphDataBase(
            path,
            mode="w",
            node_attrs={"position": float, "val": int},
            edge_attrs={},
            cell_size=5.0,
        )
        db.close()
        ids = np.arange(1, 51, dtype=np.uint64)
        pos = rng.uniform(-20.0, 40.0, size=50)

        def w(d: CSRGraphDataBase) -> None:
            d.write_node_arrays(ids, position=pos, val=rng.integers(0, 10, size=50))
            d.write_edge_arrays(ids[:-1], ids[1:])

        _write_pid(path, 5, w)
        return

    node_attrs: dict[str, AttributeType]
    edge_attrs: dict[str, AttributeType]
    if variant == "vec_attrs":
        node_attrs = {
            "position": Vec(float, 3),
            "emb": Vec("float32", 3),
            "cnt": Vec("int64", 2),
        }
        edge_attrs = {"feats": Vec(float, 2), "flags": Vec(bool, 2)}
        cell_size: float | tuple[float, ...] = 15.0
    elif variant == "neg_anisotropic":
        node_attrs = {"position": Vec(float, 3), "size": int, "w": float, "ok": bool}
        edge_attrs = {"adj": float, "tag": int}
        cell_size = (5.0, 11.0, 20.0)
    elif variant == "single_cell":
        node_attrs = {"position": Vec(float, 3), "size": int, "w": float, "ok": bool}
        edge_attrs = {"adj": float, "tag": int}
        cell_size = 1000.0
    else:
        node_attrs = {"position": Vec(float, 3), "size": int, "w": float, "ok": bool}
        edge_attrs = {"adj": float, "tag": int}
        cell_size = 10.0

    db = CSRGraphDataBase(
        path,
        mode="w",
        node_attrs=node_attrs,
        edge_attrs=edge_attrs,
        cell_size=cell_size,
    )
    db.close()

    if variant == "empty":
        return

    if variant == "edges_on_empty":

        def w(d: CSRGraphDataBase) -> None:
            u = np.array([1, 2, 1], dtype=np.uint64)
            v = np.array([2, 3, 2], dtype=np.uint64)
            d.write_edge_arrays(
                u, v, adj=np.array([0.1, 0.2, 0.3]), tag=np.array([1, 2, 3])
            )

        _write_pid(path, 3, w)
        return

    if variant == "dup_pids":
        n = int(rng.integers(30, 80))
        ids = np.arange(10, 10 + n, dtype=np.uint64)
        pos = rng.uniform(0.0, 50.0, size=(n, 3))

        def w1(d: CSRGraphDataBase) -> None:
            idx = np.concatenate([np.arange(n), np.arange(5)])
            d.write_node_arrays(
                ids[idx],
                position=pos[idx],
                size=rng.integers(1, 50, size=len(idx)),
                w=rng.random(len(idx)),
                ok=np.ones(len(idx), dtype=bool),
            )
            a, b = rng.integers(0, n, size=(2, n * 3))
            d.write_edge_arrays(
                ids[a], ids[b], adj=rng.random(len(a)), tag=np.arange(len(a))
            )

        def w2(d: CSRGraphDataBase) -> None:
            sub = rng.choice(n, size=n // 2, replace=False)
            d.write_node_arrays(
                ids[sub],
                position=pos[sub],
                size=rng.integers(100, 200, size=len(sub)),
                w=np.full(len(sub), np.nan),
                ok=np.zeros(len(sub), dtype=bool),
            )
            a, b = rng.integers(0, n, size=(2, n * 2))
            d.write_edge_arrays(
                ids[b],
                ids[a],
                adj=rng.random(len(a)),
                tag=np.arange(1000, 1000 + len(a)),
            )

        # pid 100 sorts alphabetically before pid 99
        _write_pid(path, 100, w1)
        _write_pid(path, 99, w2)
        return

    if variant == "partial_nan_vs_zero":
        n = 35
        ids = np.arange(1, n + 1, dtype=np.uint64)
        pos = rng.uniform(0.0, 30.0, size=(n, 3))

        def w1(d: CSRGraphDataBase) -> None:
            d.write_node_arrays(
                ids,
                position=pos,
                size=np.full(n, 77),
                w=np.full(n, 2.5),
                ok=np.ones(n, dtype=bool),
            )
            d.write_edge_arrays(
                ids[:-1], ids[1:], adj=np.full(n - 1, 0.5), tag=np.full(n - 1, 9)
            )

        def w2(d: CSRGraphDataBase) -> None:
            w_arr = np.full(n, np.nan)
            w_arr[::2] = 0.0
            d.write_node_arrays(
                ids,
                position=pos,
                size=np.zeros(n, dtype=np.int64),
                w=w_arr,
                ok=np.zeros(n, dtype=bool),
            )
            d.bulk_write_nodes(
                {int(ids[0]): {"position": tuple(pos[0].tolist()), "size": 999}}
            )
            ew = np.full(n - 1, np.nan)
            ew[::3] = 0.0
            d.write_edge_arrays(
                ids[:-1], ids[1:], adj=ew, tag=np.zeros(n - 1, dtype=np.int64)
            )

        _write_pid(path, 10, w1)
        _write_pid(path, 20, w2)
        return

    if variant == "dropped_dups":
        ids = np.arange(1, 21, dtype=np.uint64)
        pos = rng.uniform(0.0, 30.0, size=(20, 3))

        def w1(d: CSRGraphDataBase) -> None:
            d.write_node_arrays(
                ids,
                position=pos,
                size=np.ones(20, dtype=np.int64),
                w=np.ones(20),
                ok=np.ones(20, dtype=bool),
            )
            u = np.array([1, 2, 1, 999, 999, 888], dtype=np.uint64)
            v = np.array([2, 3, 1, 1, 1, 777], dtype=np.uint64)
            d.write_edge_arrays(u, v, adj=rng.random(len(u)), tag=np.arange(len(u)))

        def w2(d: CSRGraphDataBase) -> None:
            u = np.array([1, 999, 555], dtype=np.uint64)
            v = np.array([1, 1, 2], dtype=np.uint64)
            d.write_edge_arrays(
                u, v, adj=rng.random(len(u)), tag=np.arange(10, 10 + len(u))
            )

        _write_pid(path, 1, w1)
        _write_pid(path, 2, w2)
        return

    if variant == "isolated_high_ids":
        base = np.uint64(1 << 40)
        ids = base + rng.choice(1 << 18, size=45, replace=False).astype(np.uint64)
        pos = rng.uniform(0.0, 80.0, size=(45, 3))

        def w(d: CSRGraphDataBase) -> None:
            d.write_node_arrays(
                ids,
                position=pos,
                size=np.arange(45, dtype=np.int64),
                w=rng.random(45),
                ok=np.ones(45, dtype=bool),
            )
            d.write_edge_arrays(ids[:8], ids[1:9], adj=rng.random(8), tag=np.arange(8))

        _write_pid(path, 4, w)
        return

    if variant == "single_cell":
        n = 110
        ids = np.uint64(1 << 34) + rng.choice(500_000, size=n, replace=False).astype(
            np.uint64
        )
        pos = rng.uniform(0.0, 10.0, size=(n, 3))

        def w(d: CSRGraphDataBase) -> None:
            d.write_node_arrays(
                ids,
                position=pos,
                size=np.ones(n, dtype=np.int64),
                w=rng.random(n),
                ok=np.ones(n, dtype=bool),
            )
            a, b = rng.integers(0, n, size=(2, 220))
            d.write_edge_arrays(ids[a], ids[b], adj=rng.random(220), tag=np.arange(220))

        _write_pid(path, 6, w)
        return

    if variant == "skewed_hubs":
        n = 100
        ids = np.arange(1, n + 1, dtype=np.uint64)
        pos = rng.uniform(0.0, 40.0, size=(n, 3))

        def w(d: CSRGraphDataBase) -> None:
            d.write_node_arrays(
                ids,
                position=pos,
                size=np.ones(n, dtype=np.int64),
                w=rng.random(n),
                ok=np.ones(n, dtype=bool),
            )
            u = np.concatenate([np.full(n - 1, ids[0]), np.full(n - 2, ids[1])])
            v = np.concatenate([ids[1:], ids[2:]])
            d.write_edge_arrays(u, v, adj=rng.random(len(u)), tag=np.arange(len(u)))

        _write_pid(path, 7, w)
        return

    node_attrs: dict[str, AttributeType]
    edge_attrs: dict[str, AttributeType]
    if variant == "vec_attrs":
        n = 40
        ids = np.arange(100, 100 + n, dtype=np.uint64)
        pos = rng.uniform(-10.0, 30.0, size=(n, 3))

        def w(d: CSRGraphDataBase) -> None:
            emb = rng.random((n, 3)).astype(np.float32)
            emb[0, :] = np.nan
            emb[1, 0] = np.nan
            d.write_node_arrays(
                ids,
                position=pos,
                emb=emb,
                cnt=rng.integers(0, 10, size=(n, 2), dtype=np.int64),
            )
            feats = rng.random((n - 1, 2))
            feats[2, :] = np.nan
            feats[3, 1] = np.nan
            d.write_edge_arrays(
                ids[:-1],
                ids[1:],
                feats=feats,
                flags=rng.integers(0, 2, size=(n - 1, 2), dtype=bool),
            )

        _write_pid(path, 8, w)
        return

    if variant == "multi_round":
        ids1 = np.arange(1, 30, dtype=np.uint64)
        pos1 = rng.uniform(0.0, 30.0, size=(29, 3))

        def r1(d: CSRGraphDataBase) -> None:
            d.write_node_arrays(
                ids1,
                position=pos1,
                size=np.arange(29),
                w=rng.random(29),
                ok=np.ones(29, dtype=bool),
            )
            d.write_edge_arrays(
                ids1[:-1], ids1[1:], adj=rng.random(28), tag=np.arange(28)
            )

        _write_pid(path, 1, r1)
        f = CSRGraphDataBase(path, mode="r+")
        f.finalize()
        f.close()

        ids2 = np.arange(20, 45, dtype=np.uint64)
        pos2 = np.vstack([pos1[19:], rng.uniform(0.0, 30.0, size=(15, 3))])

        def r2(d: CSRGraphDataBase) -> None:
            d.write_node_arrays(
                ids2,
                position=pos2,
                size=np.full(25, 500),
                w=np.full(25, np.nan),
                ok=np.zeros(25, dtype=bool),
            )
            d.write_edge_arrays(
                np.array([1, 25, 9999], dtype=np.uint64),
                np.array([2, 30, 1], dtype=np.uint64),
                adj=np.array([0.88, np.nan, 0.2]),
                tag=np.array([9, 8, 7]),
            )

        _write_pid(path, 2, r2)
        return

    if variant == "edges_only":
        n = 30
        ids = np.arange(1, n + 1, dtype=np.uint64)
        pos = rng.uniform(0.0, 40.0, size=(n, 3))

        def r1(d: CSRGraphDataBase) -> None:
            d.write_node_arrays(
                ids,
                position=pos,
                size=np.arange(n),
                w=rng.random(n),
                ok=np.ones(n, dtype=bool),
            )
            d.write_edge_arrays(
                ids[:-1], ids[1:], adj=rng.random(n - 1), tag=np.arange(n - 1)
            )

        _write_pid(path, 1, r1)
        f = CSRGraphDataBase(path, mode="r+")
        f.finalize()
        f.close()

        def r2(d: CSRGraphDataBase) -> None:
            d.write_edge_arrays(
                np.array([1, 5, 10, 999], dtype=np.uint64),
                np.array([2, 5, 20, 1], dtype=np.uint64),
                adj=np.array([0.1, 0.2, np.nan, 0.4]),
                tag=np.array([10, 20, 30, 40]),
            )

        _write_pid(path, 9, r2)
        return

    if variant == "zero_edges":
        ids = np.arange(1, 20, dtype=np.uint64)
        pos = rng.uniform(0.0, 30.0, size=(19, 3))

        def w(d: CSRGraphDataBase) -> None:
            d.write_node_arrays(
                ids,
                position=pos,
                size=np.arange(19),
                w=rng.random(19),
                ok=np.ones(19, dtype=bool),
            )

        _write_pid(path, 3, w)
        return

    # neg_anisotropic
    n = 45
    ids = np.arange(1, n + 1, dtype=np.uint64)
    pos = rng.uniform(-80.0, 75.0, size=(n, 3))

    def w_neg(d: CSRGraphDataBase) -> None:
        d.write_node_arrays(
            ids,
            position=pos,
            size=np.arange(n),
            w=rng.random(n),
            ok=np.ones(n, dtype=bool),
        )
        a, b = rng.integers(0, n, size=(2, 70))
        d.write_edge_arrays(ids[a], ids[b], adj=rng.random(70), tag=np.arange(70))

    _write_pid(path, 12, w_neg)


@pytest.mark.parametrize("v_idx,variant", list(enumerate(_VARIANTS)))
def test_equivalence_210_seeded_cases(tmp_path: Path, v_idx: int, variant: str) -> None:
    budgets = (6144, 12288, 32768, 65536, 1_048_576)
    for round_idx in range(15):
        case_idx = v_idx + round_idx * len(_VARIANTS)
        budget = budgets[round_idx % len(budgets)]

        cdir = tmp_path / f"c_{case_idx}"
        src = cdir / "src"
        dir_a = cdir / "a"
        dir_b = cdir / "b"
        _populate_variant(src, seed=case_idx, variant=variant)
        shutil.copytree(src, dir_a)
        shutil.copytree(src, dir_b)

        da = CSRGraphDataBase(dir_a, mode="r+")
        try:
            da.finalize()
        finally:
            da.close()

        db = CSRGraphDataBase(dir_b, mode="r+")
        try:
            db.finalize(memory_budget=budget)
        finally:
            db.close()

        _compare_dbs(dir_a, dir_b, seed=case_idx)
        shutil.rmtree(cdir, ignore_errors=True)


def test_tiny_budgets_force_multiple_b_and_p_partitions(tmp_path: Path) -> None:
    """Verify tiny budgets exercise B, P in {1, 2, 7, 16} and match in-memory."""
    rng = np.random.default_rng(42)
    n = 500
    ids = np.arange(1, n + 1, dtype=np.uint64)
    pos = rng.uniform(0.0, 200.0, size=(n, 3))
    a = rng.integers(0, n, size=2500)
    b = rng.integers(0, n, size=2500)

    src = tmp_path / "src"
    db = CSRGraphDataBase(
        src,
        mode="w",
        node_attrs={"position": Vec(float, 3), "size": int},
        edge_attrs={"adj": float},
        cell_size=20.0,
    )
    with db.bulk_write_mode(worker=True):
        db.write_node_arrays(ids, position=pos, size=np.arange(n))
        db.write_edge_arrays(ids[a], ids[b], adj=rng.random(len(a)))
    db.close()

    dir_ref = tmp_path / "ref"
    shutil.copytree(src, dir_ref)
    dref = CSRGraphDataBase(dir_ref, mode="r+")
    dref.finalize()
    dref.close()

    observed_splits: list[tuple[str, int]] = []
    orig_init = _BucketSpillWriter.__init__

    def spy_init(self, folder, prefix, num_buckets, dtype, buffer_bytes):
        if prefix in ("p1_b", "p3_he"):
            observed_splits.append((prefix, num_buckets))
        orig_init(self, folder, prefix, num_buckets, dtype, buffer_bytes)

    # Budgets chosen so B and P span small (1, 2) and larger (7+, 16+)
    with patch.object(_BucketSpillWriter, "__init__", spy_init):
        for budget in (10_000_000, 180_000, 45_000, 18_000):
            target = tmp_path / f"ooc_{budget}"
            shutil.copytree(src, target)
            d = CSRGraphDataBase(target, mode="r+")
            d.finalize(memory_budget=budget)
            d.close()
            _compare_dbs(dir_ref, target, seed=budget)

    p1_counts = [c for pfx, c in observed_splits if pfx == "p1_b"]
    p3_counts = [c for pfx, c in observed_splits if pfx == "p3_he"]
    assert min(p1_counts) == 1 and max(p1_counts) >= 7
    assert min(p3_counts) == 1 and max(p3_counts) >= 16


def test_budget_validation_errors(tmp_path: Path) -> None:
    path = tmp_path / "g.csr"
    db = CSRGraphDataBase(
        path,
        mode="w",
        node_attrs={"position": Vec(float, 3)},
        edge_attrs={"adj": float},
        cell_size=10.0,
    )
    with db.bulk_write_mode(worker=True):
        db.write_node_arrays(
            np.arange(1, 201, dtype=np.uint64), position=np.zeros((200, 3))
        )

    for bad in (0, -1, -1024, False):
        with pytest.raises(ValueError, match="memory_budget"):
            db.finalize(memory_budget=bad)  # type: ignore[arg-type]

    for bad_w in (0, -2, False):
        with pytest.raises(ValueError, match="num_workers"):
            db.finalize(memory_budget=100_000, num_workers=bad_w)  # type: ignore[arg-type]

    # 16 * 200 = 3200 bytes -> budget of 2048 must fail post-Pass-1 with minimum required
    with pytest.raises(ValueError, match="minimum required"):
        db.finalize(memory_budget=2048)

    # Segments remain intact after rejected budget
    assert len(list((path / "segments").glob("*.npys"))) == 1
    db.finalize(memory_budget=100_000)
    assert db.num_nodes == 200

    # Upfront rejection on existing nodes: 16 * 200 = 3200
    with db.bulk_write_mode(worker=True):
        db.write_edge_arrays(
            np.array([1], dtype=np.uint64),
            np.array([2], dtype=np.uint64),
            adj=np.array([1.0]),
        )
    with pytest.raises(ValueError, match="minimum required"):
        db.finalize(memory_budget=3000)
    db.close()


def test_extra_fields_delegates_regardless_of_memory_budget(tmp_path: Path) -> None:
    path = tmp_path / "g.csr"
    db = CSRGraphDataBase(
        path,
        mode="w",
        node_attrs={"position": Vec(float, 3)},
        edge_attrs={},
        cell_size=10.0,
    )
    db.write_node_arrays(np.array([1, 2], dtype=np.uint64), position=np.zeros((2, 3)))
    db.close()

    extra_dir = tmp_path / "extra"
    ext = CSRGraphDataBase(path, mode="r+", extra_fields=extra_dir)
    with ext.bulk_write_mode(worker=True):
        ext.write_node_arrays(
            np.array([1, 2], dtype=np.uint64), score=np.array([1.5, 2.5])
        )
    ext.finalize(memory_budget=1024)
    nodes, _ = ext.read_arrays()
    assert np.array_equal(nodes["score"], np.array([1.5, 2.5]))
    ext.close()


def test_edges_only_preserves_inodes_and_skips_node_arrays(tmp_path: Path) -> None:
    path = tmp_path / "g.csr"
    db = CSRGraphDataBase(
        path,
        mode="w",
        node_attrs={"position": Vec(float, 3), "size": int},
        edge_attrs={"adj": float},
        cell_size=10.0,
    )
    n = 50
    ids = np.arange(1, n + 1, dtype=np.uint64)
    pos = np.random.default_rng(1).uniform(0, 30, size=(n, 3))
    with db.bulk_write_mode():
        db.write_node_arrays(ids, position=pos, size=np.arange(n))
        db.write_edge_arrays(ids[:-1], ids[1:], adj=np.ones(n - 1))

    prev_gen = path / db.meta["generation"]
    node_files = (
        "ids.npy",
        "cell_keys.npy",
        "cell_start.npy",
        "node_position.npy",
        "node_size.npy",
    )
    old_inodes = {f: os.stat(prev_gen / f).st_ino for f in node_files}

    # Write an edge segment and an empty/truncated node segment (0 node records)
    with db.bulk_write_mode(worker=True):
        db.write_edge_arrays(
            np.array([1], dtype=np.uint64),
            np.array([10], dtype=np.uint64),
            adj=np.array([0.5]),
        )
    (path / "segments" / "nodes-0-empty.npys").write_bytes(b"")

    forbidden = {
        str(prev_gen / "cell_keys.npy"),
        str(prev_gen / "cell_start.npy"),
        str(prev_gen / "node_position.npy"),
        str(prev_gen / "node_size.npy"),
    }
    orig_open = open
    orig_load = np.load

    def guarded_open(file, *args, **kwargs):
        assert str(file) not in forbidden, f"unexpected open of {file}"
        return orig_open(file, *args, **kwargs)

    def guarded_load(file, *args, **kwargs):
        assert str(file) not in forbidden, f"unexpected np.load of {file}"
        return orig_load(file, *args, **kwargs)

    with patch("builtins.open", guarded_open), patch("numpy.load", guarded_load):
        db.finalize(memory_budget=32768)

    new_gen = path / db.meta["generation"]
    new_inodes = {f: os.stat(new_gen / f).st_ino for f in node_files}
    assert new_inodes == old_inodes
    assert db.num_edges == n
    db.close()


def test_edges_only_exdev_copy_fallback(tmp_path: Path) -> None:
    path = tmp_path / "g.csr"
    db = CSRGraphDataBase(
        path,
        mode="w",
        node_attrs={"position": Vec(float, 3)},
        edge_attrs={"adj": float},
        cell_size=10.0,
    )
    db.write_node_arrays(
        np.array([1, 2], dtype=np.uint64),
        position=np.array([[0, 0, 0], [5, 5, 5]], float),
    )
    with db.bulk_write_mode(worker=True):
        db.write_edge_arrays(
            np.array([1], dtype=np.uint64),
            np.array([2], dtype=np.uint64),
            adj=np.array([1.0]),
        )

    def raise_exdev(src, dst):
        raise OSError(errno.EXDEV, "cross-device link")

    with patch(
        "funlib.persistence.graphs._out_of_core.os.link", side_effect=raise_exdev
    ):
        db.finalize(memory_budget=32768)
    assert db.num_edges == 1
    db.close()


def test_moved_node_position_across_buckets_raises(tmp_path: Path) -> None:
    path = tmp_path / "g.csr"
    db = CSRGraphDataBase(
        path,
        mode="w",
        node_attrs={"position": Vec(float, 3)},
        edge_attrs={},
        cell_size=10.0,
    )
    # Write 200 spread nodes so B >= 2 buckets at small budget, and move node 1 far away
    n = 200
    ids = np.arange(1, n + 1, dtype=np.uint64)
    pos = np.column_stack([np.arange(n, dtype=float) * 20.0, np.zeros(n), np.zeros(n)])
    with db.bulk_write_mode(worker=True):
        db.write_node_arrays(ids, position=pos)
    db2 = CSRGraphDataBase(path, mode="r+")
    with db2.bulk_write_mode(worker=True):
        db2.write_node_arrays(
            np.array([1], dtype=np.uint64), position=np.array([[3980.0, 0.0, 0.0]])
        )
    db2.close()

    with pytest.raises(ValueError, match="position changed"):
        db.finalize(memory_budget=16384)
    assert len(list((path / "segments").glob("*.npys"))) == 2
    db.close()


def test_crash_resume_idempotency(tmp_path: Path) -> None:
    src = tmp_path / "src"
    _populate_variant(src, seed=7, variant="dup_pids")
    ref = tmp_path / "ref"
    shutil.copytree(src, ref)
    dref = CSRGraphDataBase(ref, mode="r+")
    dref.finalize()
    dref.close()

    target = tmp_path / "target"
    shutil.copytree(src, target)
    db = CSRGraphDataBase(target, mode="r+")
    segs_before = sorted(p.name for p in (target / "segments").glob("*.npys"))

    with patch.object(
        CSRGraphDataBase,
        "_commit_generation",
        side_effect=RuntimeError("simulated crash"),
    ):
        with pytest.raises(RuntimeError, match="simulated crash"):
            db.finalize(memory_budget=16384)

    # Scratch and partial generation cleaned, segments and meta untouched
    assert not list(target.glob(".finalize-*"))
    assert not list(target.glob("arrays-*"))
    assert db.meta["generation"] is None
    assert sorted(p.name for p in (target / "segments").glob("*.npys")) == segs_before

    # Re-run succeeds cleanly
    db.finalize(memory_budget=16384)
    db.close()
    _compare_dbs(ref, target, seed=7)


def test_open_fd_bound_during_out_of_core_finalize(tmp_path: Path) -> None:
    fd_dir = Path("/proc/self/fd")
    if not fd_dir.is_dir():
        pytest.skip("/proc/self/fd not available")

    path = tmp_path / "g.csr"
    n = 400
    rng = np.random.default_rng(11)
    node_attrs: dict[str, AttributeType] = {
        "position": Vec(float, 3),
        **{f"n{i}": float for i in range(10)},
    }
    edge_attrs: dict[str, AttributeType] = {f"e{i}": float for i in range(10)}
    db = CSRGraphDataBase(
        path, mode="w", node_attrs=node_attrs, edge_attrs=edge_attrs, cell_size=15.0
    )
    with db.bulk_write_mode(worker=True):
        db.write_node_arrays(
            np.arange(1, n + 1, dtype=np.uint64),
            position=rng.uniform(0, 100, size=(n, 3)),
            **{f"n{i}": rng.random(n) for i in range(10)},
        )
        a, b = rng.integers(1, n + 1, size=(2, 1000)).astype(np.uint64)
        db.write_edge_arrays(a, b, **{f"e{i}": rng.random(1000) for i in range(10)})

    baseline = len(os.listdir(fd_dir))
    peak_delta = 0
    orig_open = open

    def tracking_open(*args, **kwargs):
        nonlocal peak_delta
        f = orig_open(*args, **kwargs)
        peak_delta = max(peak_delta, len(os.listdir(fd_dir)) - baseline)
        return f

    with patch("builtins.open", tracking_open):
        db.finalize(memory_budget=32768)

    assert peak_delta <= 8, f"net delta open FDs {peak_delta} exceeded 8"
    assert len(os.listdir(fd_dir)) - baseline <= 1
    db.close()


def test_parallel_num_workers_matches_in_memory(tmp_path: Path) -> None:
    src = tmp_path / "src"
    rng = np.random.default_rng(99)
    n = 250
    ids = np.arange(1, n + 1, dtype=np.uint64)
    db = CSRGraphDataBase(
        src,
        mode="w",
        node_attrs={"position": Vec(float, 3), "size": int},
        edge_attrs={"adj": float},
        cell_size=15.0,
    )
    with db.bulk_write_mode(worker=True):
        db.write_node_arrays(
            ids, position=rng.uniform(0, 100, size=(n, 3)), size=np.arange(n)
        )
        a, b = rng.integers(0, n, size=(2, 1200))
        db.write_edge_arrays(ids[a], ids[b], adj=rng.random(1200))
    db.close()

    ref = tmp_path / "ref"
    ooc = tmp_path / "ooc"
    shutil.copytree(src, ref)
    shutil.copytree(src, ooc)

    dref = CSRGraphDataBase(ref, mode="r+")
    dref.finalize()
    dref.close()

    dooc = CSRGraphDataBase(ooc, mode="r+")
    dooc.finalize(memory_budget=24_000, num_workers=4)
    dooc.close()
    _compare_dbs(ref, ooc, seed=99)


def test_vec_edge_attrs_with_no_edges_preserves_shape(tmp_path: Path) -> None:
    """Demonstrates and verifies fix for _build lines 2257-2258 (Vec edge attrs with edges=None)."""
    for use_budget in (None, 32768):
        path = tmp_path / f"vec_{use_budget}"
        db = CSRGraphDataBase(
            path,
            mode="w",
            node_attrs={"position": Vec(float, 3)},
            edge_attrs={"offset": Vec("float32", 3)},
            cell_size=10.0,
        )
        with db.bulk_write_mode(worker=True):
            db.write_node_arrays(
                np.array([1, 2], dtype=np.uint64),
                position=np.array([[0.0, 0.0, 0.0], [5.0, 5.0, 5.0]]),
            )
        db.finalize(memory_budget=use_budget)
        _, edges = db.read_arrays()
        assert edges["offset"].shape == (0, 3)
        assert edges["offset"].dtype == np.float32

        # Also after drop_edges()
        with db.bulk_write_mode():
            db.write_edge_arrays(
                np.array([1], dtype=np.uint64),
                np.array([2], dtype=np.uint64),
                offset=np.ones((1, 3), dtype=np.float32),
            )
        db.drop_edges()
        _, edges_after = db.read_arrays()
        assert edges_after["offset"].shape == (0, 3)
        db.close()


def test_single_id_and_single_edge_over_budget_and_truncated_segment(
    tmp_path: Path,
) -> None:
    path = tmp_path / "adv"
    db = CSRGraphDataBase(
        path,
        mode="w",
        node_attrs={"position": Vec(float, 3), "w": float, "tag": int},
        edge_attrs={"ew": float, "et": int},
        cell_size=100.0,
    )
    # Write the exact same node ID 300 times and exact same edge 300 times
    with db.bulk_write_mode(worker=True):
        n_rep = 300
        db.write_node_arrays(
            np.ones(n_rep, dtype=np.uint64),
            position=np.zeros((n_rep, 3)),
            w=np.arange(n_rep, dtype=float),
            tag=np.arange(n_rep, dtype=np.int64),
        )
        db.write_node_arrays(
            np.array([2], dtype=np.uint64),
            position=np.array([[1.0, 1.0, 1.0]]),
            w=np.array([9.0]),
            tag=np.array([9]),
        )
        db.write_edge_arrays(
            np.ones(n_rep, dtype=np.uint64),
            np.full(n_rep, 2, dtype=np.uint64),
            ew=np.arange(n_rep, dtype=float),
            et=np.arange(n_rep, dtype=np.int64),
        )
    # Append truncated tail to one segment file
    seg = sorted((path / "segments").glob("nodes-*.npys"))[0]
    with open(seg, "ab") as f:
        f.write(b"\x93NUMPY\x01\x00trunc")
    db.close()

    ref = tmp_path / "ref"
    ooc = tmp_path / "ooc"
    shutil.copytree(path, ref)
    shutil.copytree(path, ooc)

    dr = CSRGraphDataBase(ref, mode="r+")
    dr.finalize()
    dr.close()

    do = CSRGraphDataBase(ooc, mode="r+")
    do.finalize(memory_budget=4096)
    do.close()
    _compare_dbs(ref, ooc, seed=1)


def test_pass2a_hub_node_following_normal_node_is_chunked(tmp_path: Path) -> None:
    """Pass 2a isolates a high-degree hub following a normal-degree row and chunks it."""
    path = tmp_path / "hub"
    db = CSRGraphDataBase(
        path,
        mode="w",
        node_attrs={"position": Vec(float, 3)},
        edge_attrs={"adj": float},
        cell_size=10.0,
    )
    n = 450
    ids = np.arange(1, n + 1, dtype=np.uint64)
    # Place node 1..9 in cell 0 (normal degree 1) and hub node 10 in cell 1 connected to 11..450
    pos = np.zeros((n, 3), dtype=float)
    pos[9:, 0] = 15.0  # cell 1
    with db.bulk_write_mode(worker=True):
        db.write_node_arrays(ids, position=pos)
        u = np.concatenate(
            [np.array([1], dtype=np.uint64), np.full(n - 10, 10, dtype=np.uint64)]
        )
        v = np.concatenate([np.array([2], dtype=np.uint64), ids[10:]])
        db.write_edge_arrays(u, v, adj=np.ones(len(u)))
    db.finalize()

    # Round 2: edges-only update under tight budget (stream_chunk_rows == 256)
    with db.bulk_write_mode(worker=True):
        db.write_edge_arrays(
            np.array([2, 10], dtype=np.uint64),
            np.array([3, 11], dtype=np.uint64),
            adj=np.array([0.25, 0.75]),
        )
    db.close()

    ref = tmp_path / "ref"
    ooc = tmp_path / "ooc"
    shutil.copytree(path, ref)
    shutil.copytree(path, ooc)

    dr = CSRGraphDataBase(ref, mode="r+")
    dr.finalize()
    dr.close()

    nbr_slice_lengths: list[int] = []

    def spy_load_slice(fpath: Path, start: int, stop: int) -> np.ndarray:
        if fpath.name == "nbr.npy":
            nbr_slice_lengths.append(stop - start)
        return _load_slice(fpath, start, stop)

    do = CSRGraphDataBase(ooc, mode="r+")
    with patch("funlib.persistence.graphs._out_of_core._load_slice", spy_load_slice):
        do.finalize(memory_budget=16384)
    do.close()

    assert nbr_slice_lengths, "expected Pass 2a to stream existing nbr.npy"
    assert max(nbr_slice_lengths) <= 256
    assert len(nbr_slice_lengths) >= 2
    _compare_dbs(ref, ooc, seed=10)


@pytest.mark.parametrize(
    "n_nodes,budget,workers,two_rounds",
    [
        (5, 16384, 1, False),
        (5, 16384, 1, True),
        (200, 16384, 1, False),
        (200, 16384, 4, False),
        (200, 16384, 4, True),
    ],
)
def test_partial_node_update_with_nan_position(
    tmp_path: Path, n_nodes: int, budget: int, workers: int, two_rounds: bool
) -> None:
    """Partial updates with all-NaN position preserve prior position and origin without warnings."""
    path = tmp_path / "src"
    db = CSRGraphDataBase(
        path,
        mode="w",
        node_attrs={"position": Vec(float, 3), "size": int},
        edge_attrs={"adj": float},
        cell_size=10.0,
    )
    ids = np.arange(1, n_nodes + 1, dtype=np.uint64)
    pos = np.column_stack(
        [np.arange(n_nodes, dtype=float) * 2.0, np.zeros(n_nodes), np.zeros(n_nodes)]
    )
    with db.bulk_write_mode(worker=True):
        db.write_node_arrays(ids, position=pos, size=np.arange(n_nodes, dtype=np.int64))
        if n_nodes >= 2:
            db.write_edge_arrays(ids[:-1], ids[1:], adj=np.ones(n_nodes - 1))
    if two_rounds:
        db.finalize()
    db.close()

    # Partial update from a separate handle writing NaN positions for a subset
    upd_ids = ids[:: max(1, n_nodes // 5)]
    nan_pos = np.full((len(upd_ids), 3), np.nan)
    db2 = CSRGraphDataBase(path, mode="r+")
    with db2.bulk_write_mode(worker=True):
        db2.write_node_arrays(
            upd_ids,
            position=nan_pos,
            size=np.full(len(upd_ids), 999, dtype=np.int64),
        )
    db2.close()

    ref = tmp_path / "ref"
    ooc = tmp_path / "ooc"
    shutil.copytree(path, ref)
    shutil.copytree(path, ooc)

    dr = CSRGraphDataBase(ref, mode="r+")
    dr.finalize()
    dr.close()

    do = CSRGraphDataBase(ooc, mode="r+")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        do.finalize(memory_budget=budget, num_workers=workers)
    do.close()

    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert not runtime_warnings, [str(w.message) for w in runtime_warnings]
    _compare_dbs(ref, ooc, seed=n_nodes + workers)
    meta = json.loads((ooc / "meta.json").read_text())
    assert meta["origin"] == [0.0, 0.0, 0.0]


def test_all_nan_new_node_position_matches_in_memory(tmp_path: Path) -> None:
    """Brand-new node with only NaN position matches _build bit-for-bit."""
    path = tmp_path / "all_nan"
    db = CSRGraphDataBase(
        path,
        mode="w",
        node_attrs={"position": Vec(float, 3), "size": int},
        edge_attrs={},
        cell_size=10.0,
    )
    with db.bulk_write_mode(worker=True):
        db.write_node_arrays(
            np.array([1, 2], dtype=np.uint64),
            position=np.array([[np.nan, np.nan, np.nan], [1.0, 2.0, 3.0]]),
            size=np.array([10, 20]),
        )
    db.close()

    ref = tmp_path / "ref"
    ooc = tmp_path / "ooc"
    shutil.copytree(path, ref)
    shutil.copytree(path, ooc)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        dr = CSRGraphDataBase(ref, mode="r+")
        dr.finalize()
        dr.close()

        do = CSRGraphDataBase(ooc, mode="r+")
        do.finalize(memory_budget=16384)
        do.close()

    _compare_dbs(ref, ooc, seed=55)
