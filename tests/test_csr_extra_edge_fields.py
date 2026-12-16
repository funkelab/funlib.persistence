"""Extra edge attributes of a CSR graph, kept in directories of their own."""

import json
import multiprocessing as mp

import networkx as nx
import numpy as np
import pytest
from funlib.geometry import Roi

from funlib.persistence.graphs import CSRGraphDataBase
from funlib.persistence.graphs.csr_graph_database import (
    GraphIsReadOnly,
    UnfinalizedWrites,
)
from funlib.persistence.types import Vec

from .test_csr_extra_fields import (
    N,
    files_under,
    graph_arrays,
    make_graph,
    opened,
    part_files,
    snapshot,
    with_extra_fields,
)

E = N - 1  # make_graph joins the nodes into a path


def edge_arrays(n=N, seed=0):
    """The ends of every edge of ``make_graph``."""
    _, _, u, v = graph_arrays(n, seed)
    return u, v


def score_of(u, v):
    """A value that tells an edge from every other, whichever way round."""
    return (np.minimum(u, v) * 3 + np.maximum(u, v)).astype(np.float32)


def pair_of(u, v):
    return np.stack([np.minimum(u, v), np.maximum(u, v)], axis=1).astype(np.int64)


def by_edge(edges, name):
    keys = zip(edges["u"].tolist(), edges["v"].tolist(), strict=True)
    return dict(zip(keys, edges[name].tolist(), strict=True))


def test_extra_edge_attributes_are_written_and_read_through_the_graph(tmp_path):
    make_graph(tmp_path / "g.csr")
    before = snapshot(tmp_path / "g.csr")
    u, v = edge_arrays()
    half = slice(0, E // 2)
    db = opened(tmp_path, "r+")
    with db.bulk_write_mode():
        db.write_edge_arrays(
            u[half],
            v[half],
            score=score_of(u[half], v[half]),
            ends=pair_of(u[half], v[half]),
            cut=np.ones(E // 2, dtype=bool),
        )

    # the graph's own directory: no file added, removed or changed
    assert snapshot(tmp_path / "g.csr") == before
    # the extra directory: meta.json, the lock, one array per attribute
    names = sorted(p.name.split("-")[0] for p in (tmp_path / "pred").iterdir())
    assert names == [
        "edge_cut",
        "edge_ends",
        "edge_score",
        "finalize.lock",
        "meta.json",
        "segments",
    ]
    assert list((tmp_path / "pred" / "segments").iterdir()) == []
    assert CSRGraphDataBase.stored_extra_edge_fields(tmp_path / "pred") == {
        "score": "float32",
        "ends": Vec("int64", 2),
        "cut": "bool",
    }
    assert CSRGraphDataBase.stored_extra_fields(tmp_path / "pred") == {}

    # read back, by a new handle that is given the path alone
    db = opened(tmp_path)
    assert db.edge_attrs == {
        "weight": "float32",
        "score": "float32",
        "ends": Vec("int64", 2),
        "cut": "bool",
    }
    nodes, edges = db.read_arrays()
    assert len(nodes["id"]) == N and len(edges["u"]) == E
    assert sorted(edges) == ["cut", "ends", "score", "u", "v", "weight"]
    wrote = set(map(tuple, pair_of(u[half], v[half]).tolist()))
    written = np.array([pair in wrote for pair in by_edge(edges, "score")])
    assert written.sum() == E // 2
    eu, ev = edges["u"], edges["v"]
    assert edges["score"][written].tolist() == score_of(eu, ev)[written].tolist()
    assert edges["ends"][written].tolist() == pair_of(eu, ev)[written].tolist()
    assert edges["cut"][written].all()
    # an edge that was never written: NaN for a float, 0 for an integer or bool
    assert np.isnan(edges["score"][~written]).all()
    assert not edges["ends"][~written].any() and not edges["cut"][~written].any()
    assert (edges["weight"] == 1).all()
    # values are in the order of the graph's edges: an entry under each end
    nbr = np.load(tmp_path / "g.csr" / db.meta["generation"] / "nbr.npy")
    (file,) = (tmp_path / "pred").glob("edge_score-*.npy")
    stored = np.load(file)
    assert stored.shape == nbr.shape == (2 * E,)
    assert int((~np.isnan(stored)).sum()) == 2 * (E // 2)

    # the reads that give edges as dictionaries, and as a graph
    listed = {(e["u"], e["v"]): e for e in db.read_edges()}
    assert len(listed) == E
    for key, value in by_edge(edges, "score").items():
        assert listed[key]["score"] == (None if value != value else value)
        assert listed[key]["ends"] == (key if key in wrote else (0, 0))
    graph = db.read_graph(edge_attrs=["score"])
    a, b = int(u[0]), int(v[0])
    assert graph.edges[a, b] == {"score": float(score_of(u[:1], v[:1])[0])}
    only = db.read_edges(attr_filter={"cut": True}, read_attrs=["weight"])
    assert len(only) == E // 2 and set(only[0]) == {"u", "v", "weight"}


def test_an_edge_is_the_same_whichever_end_is_given_first(tmp_path):
    make_graph(tmp_path / "g.csr")
    u, v = edge_arrays()
    db = opened(tmp_path, "r+")
    with db.bulk_write_mode():
        # every other edge from its larger end
        flip = np.arange(E) % 2 == 0
        db.write_edge_arrays(
            np.where(flip, v, u), np.where(flip, u, v), score=score_of(u, v)
        )
    nodes, edges = db.read_arrays()
    assert (edges["u"] < edges["v"]).all()
    assert edges["score"].tolist() == score_of(edges["u"], edges["v"]).tolist()
    # written again the other way round: the edge keeps its last value
    db.write_edge_arrays(v[:3], u[:3], score=np.full(3, -1, np.float32))
    again = by_edge(db.read_arrays()[1], "score")
    for a, b in pair_of(u[:3], v[:3]).tolist():
        assert again[a, b] == -1
    assert sum(value == -1 for value in again.values()) == 3


def test_region_and_block_reads_return_extra_edge_attributes(tmp_path):
    make_graph(tmp_path / "g.csr")
    u, v = edge_arrays()
    db = opened(tmp_path, "r+")
    db.write_edge_arrays(u, v, score=score_of(u, v))
    db = opened(tmp_path)
    plain = CSRGraphDataBase(tmp_path / "g.csr")
    roi = Roi((20, 20, 20), (40, 40, 40))
    for ends in ("both", "u", "either"):
        for steps in (0, 2):
            nodes, edges = db.read_arrays(roi, num_steps=steps, edge_ends=ends)
            _, expected = plain.read_arrays(roi, num_steps=steps, edge_ends=ends)
            assert len(edges["u"]) > 0
            assert edges["u"].tolist() == expected["u"].tolist()
            assert edges["v"].tolist() == expected["v"].tolist()
            assert edges["score"].tolist() == score_of(edges["u"], edges["v"]).tolist()
    nodes, edges = db.read_block(roi, context=10, num_steps=1, edge_attrs=["score"])
    assert sorted(edges) == ["score", "u", "v"] and len(edges["u"]) > 0
    assert edges["score"].tolist() == score_of(edges["u"], edges["v"]).tolist()
    assert nodes["own"].any() and not nodes["own"].all()
    # a float extra attribute says which edges are steps, as a stored one does
    few = opened(tmp_path, "r+")
    few.write_edge_arrays(u[:50], v[:50], seen=np.ones(50))
    nodes, _ = few.read_arrays(roi, num_steps=3, step_edges=["seen"])
    everywhere, _ = few.read_arrays(roi, num_steps=3)
    assert len(nodes["id"]) < len(everywhere["id"])
    with pytest.raises(ValueError, match="unknown edge attribute 'other'"):
        db.read_arrays(edge_attrs=["other"])
    with pytest.raises(ValueError, match="unknown edge attribute 'other'"):
        db.read_edges(read_attrs=["other"])


def _worker(root, part, parts, start):
    u, v = edge_arrays()
    # the path alone: every worker creates the attributes with its first write
    db = CSRGraphDataBase(root / "g.csr", mode="r+", extra_fields=root / "pred")
    start.wait()
    with db.bulk_write_mode(worker=True):
        mine = np.arange(len(u))[part::parts]
        for block in np.array_split(mine, 10):
            db.write_edge_arrays(
                u[block],
                v[block],
                score=score_of(u[block], v[block]),
                ends=pair_of(u[block], v[block]),
            )


def test_several_processes_create_and_write_the_same_edge_attributes(tmp_path):
    make_graph(tmp_path / "g.csr")
    before = snapshot(tmp_path / "g.csr")
    assert not (tmp_path / "pred").exists()
    parts = 4
    ctx = mp.get_context("spawn")
    start = ctx.Barrier(parts)
    procs = [
        ctx.Process(target=_worker, args=(tmp_path, part, parts, start))
        for part in range(parts)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    assert [p.exitcode for p in procs] == [0] * parts
    assert len(list((tmp_path / "pred" / "segments").glob("edges-*.npys"))) == parts
    # they agreed on one declaration, the type of the values written
    assert CSRGraphDataBase.stored_extra_edge_fields(tmp_path / "pred") == {
        "score": "float32",
        "ends": Vec("int64", 2),
    }

    db = opened(tmp_path, "r+")
    # until the finalize a read of the extra attributes is refused, a read
    # of the graph's own is not
    with pytest.raises(UnfinalizedWrites, match="pred has writes"):
        db.read_arrays()
    with pytest.raises(UnfinalizedWrites, match="pred has writes"):
        db.read_edges()
    assert len(db.read_arrays(edge_attrs=["weight"])[1]["u"]) == E
    db.finalize()
    _, edges = db.read_arrays()
    assert len(edges["u"]) == E
    assert edges["score"].tolist() == score_of(edges["u"], edges["v"]).tolist()
    assert edges["ends"].tolist() == pair_of(edges["u"], edges["v"]).tolist()
    assert list((tmp_path / "pred" / "segments").iterdir()) == []
    assert snapshot(tmp_path / "g.csr") == before


def test_a_later_finalize_adds_to_the_edge_values_that_are_there(tmp_path):
    make_graph(tmp_path / "g.csr")
    u, v = edge_arrays()
    db = opened(tmp_path, "r+")
    db.write_edge_arrays(u[:100], v[:100], score=score_of(u[:100], v[:100]))
    db = opened(tmp_path, "r+")
    db.write_edge_arrays(u[100:], v[100:], score=score_of(u[100:], v[100:]))
    _, edges = opened(tmp_path).read_arrays()
    assert edges["score"].tolist() == score_of(edges["u"], edges["v"]).tolist()
    # a written NaN counts as not written
    db.write_edge_arrays(u[:1], v[:1], score=np.full(1, np.nan, np.float32))
    assert not np.isnan(db.read_arrays()[1]["score"]).any()
    assert len(list((tmp_path / "pred").glob("edge_score-*.npy"))) == 1


def test_a_directory_holds_node_attributes_edge_attributes_or_both(tmp_path):
    ids, _ = make_graph(tmp_path / "g.csr")
    u, v = edge_arrays()
    before = snapshot(tmp_path / "g.csr")
    db = opened(tmp_path, "r+")
    with db.bulk_write_mode():
        # one name for a value on the nodes and one on the edges, as a
        # graph may store them
        db.write_node_arrays(ids, score=(ids % 7).astype(np.int32))
        db.write_edge_arrays(u, v, score=score_of(u, v))
        assert len(db.pending_paths()) == 2
    assert db.node_attrs["score"] == "int32" and db.edge_attrs["score"] == "float32"
    nodes, edges = opened(tmp_path).read_arrays()
    assert nodes["score"].tolist() == (nodes["id"] % 7).tolist()
    assert edges["score"].tolist() == score_of(edges["u"], edges["v"]).tolist()
    assert snapshot(tmp_path / "g.csr") == before
    meta = json.loads((tmp_path / "pred" / "meta.json").read_text())
    assert meta["version"] == 2
    assert sorted(meta) == [
        "arrays",
        "edge_arrays",
        "edge_attrs",
        "extends",
        "node_attrs",
        "version",
    ]
    assert sorted(meta["extends"]) == [
        "edges_crc32",
        "generation",
        "ids_crc32",
        "num_edges",
        "num_nodes",
    ]
    assert meta["extends"]["num_edges"] == E


def test_a_directory_of_node_attributes_alone_is_as_it_always_was(tmp_path):
    ids, _ = make_graph(tmp_path / "g.csr")
    u, v = edge_arrays()
    db = opened(tmp_path, "r+")
    db.write_node_arrays(ids, label=(ids % 9).astype(np.int32))
    # what a directory held before there were extra edge attributes:
    # version 1, nothing of the edges
    file = tmp_path / "pred" / "meta.json"
    meta = json.loads(file.read_text())
    assert meta["version"] == 1
    assert sorted(meta) == ["arrays", "extends", "node_attrs", "version"]
    assert sorted(meta["extends"]) == ["generation", "ids_crc32", "num_nodes"]

    db = opened(tmp_path)
    assert db.edge_attrs == {"weight": "float32"}
    assert CSRGraphDataBase.stored_extra_edge_fields(tmp_path / "pred") == {}
    nodes, edges = db.read_arrays()
    assert nodes["label"].tolist() == (nodes["id"] % 9).tolist()
    assert sorted(edges) == ["u", "v", "weight"]
    assert db.parts()[-1] == ("edge_attr", "weight")
    # it takes more node values and stays what it was
    db = opened(tmp_path, "r+")
    db.write_node_arrays(ids[:5], label=np.full(5, 11, np.int32))
    assert json.loads(file.read_text())["version"] == 1

    # the first edge attribute ties it to the graph's edges as well
    db.write_edge_arrays(u, v, score=score_of(u, v))
    meta = json.loads(file.read_text())
    assert meta["version"] == 2 and meta["extends"]["num_edges"] == E
    nodes, edges = opened(tmp_path).read_arrays()
    assert int((nodes["label"] == 11).sum()) == 5
    assert edges["score"].tolist() == score_of(edges["u"], edges["v"]).tolist()
    # and a later write of node values keeps what is recorded of the edges
    db.write_node_arrays(ids[:5], label=np.full(5, 12, np.int32))
    assert json.loads(file.read_text())["extends"] == meta["extends"]

    future = dict(meta, version=3)
    file.write_text(json.dumps(future))
    with pytest.raises(
        RuntimeError, match=r"format version 3.*reads versions \[1, 2\]"
    ):
        opened(tmp_path)


def test_a_directory_is_of_node_attributes_alone_again_without_its_last_edge_attribute(
    tmp_path,
):
    ids, _ = make_graph(tmp_path / "g.csr")
    u, v = edge_arrays()
    db = opened(tmp_path, "r+")
    db.write_node_arrays(ids, label=(ids % 9).astype(np.int32))
    file = tmp_path / "pred" / "meta.json"
    alone = json.loads(file.read_text())
    with db.bulk_write_mode():
        db.write_edge_arrays(u, v, score=score_of(u, v))
        db.write_edge_arrays(u, v, cut=u % 2 == 0)
    assert json.loads(file.read_text())["version"] == 2

    # one edge attribute is left: the directory is still tied to the edges
    db.drop_edge_attr("score")
    meta = json.loads(file.read_text())
    assert meta["version"] == 2 and meta["extends"]["num_edges"] == E
    assert sorted(meta["edge_attrs"]) == ["cut"]

    # none is left: what the directory was before its first edge attribute,
    # which a release that knows no extra edge attributes reads
    db.drop_edge_attr("cut")
    assert json.loads(file.read_text()) == alone
    assert not list((tmp_path / "pred").glob("edge_*")) and not db.pending_paths()
    db = opened(tmp_path)
    assert db.edge_attrs == {"weight": "float32"}
    nodes, edges = db.read_arrays()
    assert nodes["label"].tolist() == (nodes["id"] % 9).tolist()
    assert sorted(edges) == ["u", "v", "weight"]

    # the next edge attribute ties it to the graph's edges again
    db = opened(tmp_path, "r+")
    db.write_edge_arrays(u, v, score=score_of(u, v))
    meta = json.loads(file.read_text())
    assert meta["version"] == 2 and meta["extends"]["num_edges"] == E
    assert sorted(meta["extends"]) == [
        "edges_crc32",
        "generation",
        "ids_crc32",
        "num_edges",
        "num_nodes",
    ]
    nodes, edges = opened(tmp_path).read_arrays()
    assert nodes["label"].tolist() == (nodes["id"] % 9).tolist()
    assert edges["score"].tolist() == score_of(edges["u"], edges["v"]).tolist()


def test_extra_edge_fields_of_another_graph_are_refused(tmp_path):
    ids, pos = make_graph(tmp_path / "g.csr")
    u, v = edge_arrays()
    db = opened(tmp_path, "r+")
    db.write_edge_arrays(u, v, score=score_of(u, v))
    labels = with_extra_fields(tmp_path, "labels")
    labels.write_node_arrays(ids, label=(ids % 9).astype(np.int32))
    fields = tmp_path / "pred"

    # the same nodes in the same rows, joined otherwise
    weight = np.ones(E, dtype=np.float32)
    CSRGraphDataBase.from_arrays(
        tmp_path / "other.csr",
        ids,
        {"position": pos},
        np.r_[ids[:-2], ids[0]],
        np.r_[ids[1:-1], ids[5]],
        {"weight": weight},
        cell_size=20.0,
    ).close()
    with pytest.raises(ValueError, match="a graph with other edges"):
        CSRGraphDataBase(tmp_path / "other.csr", extra_fields=fields)
    with pytest.raises(ValueError, match="a graph with other edges"):
        CSRGraphDataBase(tmp_path / "other.csr", mode="r+", extra_fields=fields)
    # node attributes are those of the nodes, however they are joined
    CSRGraphDataBase(tmp_path / "other.csr", extra_fields=tmp_path / "labels")
    make_graph(tmp_path / "fewer.csr", n=N - 1)
    with pytest.raises(ValueError, match=f"a graph of {N} nodes; .* has {N - 1}"):
        CSRGraphDataBase(tmp_path / "fewer.csr", extra_fields=fields)

    # the same graph built again is the same edges
    make_graph(tmp_path / "again.csr")
    again = CSRGraphDataBase(tmp_path / "again.csr", mode="r+", extra_fields=fields)
    _, edges = again.read_arrays()
    assert edges["score"].tolist() == score_of(edges["u"], edges["v"]).tolist()
    again.write_edge_arrays(u[:1], v[:1], score=np.zeros(1, np.float32))
    recorded = json.loads((fields / "meta.json").read_text())["extends"]
    assert recorded["generation"] == again.meta["generation"]
    assert opened(tmp_path).num_edges == E  # and still those of the first

    # an edge added to the graph: the values are of another edge list
    plain = CSRGraphDataBase(tmp_path / "g.csr", mode="r+")
    plain.write_edge_arrays(ids[:1], ids[5:6], weight=np.ones(1, np.float32))
    with pytest.raises(ValueError, match=f"a graph of {E} edges; .* has {E + 1}"):
        opened(tmp_path)
    # a graph that changed under an open handle is noticed at the next write
    with pytest.raises(ValueError, match=f"a graph of {E} edges"):
        db.write_edge_arrays(u[:1], v[:1], score=np.ones(1, np.float32))
    # the node attributes of another directory are still good
    nodes, _ = with_extra_fields(tmp_path, "labels", mode="r").read_arrays()
    assert nodes["label"].tolist() == (nodes["id"] % 9).tolist()


def test_a_value_for_an_edge_that_is_not_in_the_graph_stops_the_finalize(tmp_path):
    ids, _ = make_graph(tmp_path / "g.csr")
    u, v = edge_arrays()
    db = opened(tmp_path, "r+")
    db.write_edge_arrays(u[:5], v[:5], score=np.ones(5, np.float32))
    segments = tmp_path / "pred" / "segments"
    strangers = {
        "two nodes that no edge joins": (ids[0], ids[2]),
        "an end that is not a node": (ids[0], 10**12),
        "a node and itself": (ids[0], ids[0]),
    }
    for a, b in strangers.values():
        low, high = sorted((int(a), int(b)))
        with pytest.raises(
            ValueError, match=rf"1 edges that are not edges.*\[\[{low}, {high}\]\]"
        ):
            db.write_edge_arrays(
                np.array([u[5], a], dtype=np.uint64),
                np.array([v[5], b], dtype=np.uint64),
                score=np.full(2, 2, np.float32),
            )
        # nothing was finalized: the arrays are as they were, the segment stays
        assert len(list(segments.glob("*.npys"))) == 1
        reader = opened(tmp_path)
        assert len(reader.read_arrays(edge_attrs=["weight"])[1]["u"]) == E
        with pytest.raises(UnfinalizedWrites):
            reader.read_arrays()
        for segment in segments.glob("*.npys"):
            segment.unlink()
        assert int(np.nansum(reader.read_arrays()[1]["score"])) == 5


def test_a_write_of_edge_values_that_does_not_fit_is_refused(tmp_path):
    ids, _ = make_graph(tmp_path / "g.csr")
    u, v = edge_arrays()
    before = snapshot(tmp_path / "g.csr")
    db = opened(tmp_path, "r+")
    db.write_edge_arrays(u, v, score=score_of(u, v))
    one = np.ones(1, np.float32)
    held = snapshot(tmp_path / "pred")
    refused: list[tuple[type[Exception], str, dict]] = [
        # the recorded type: nothing is cast
        (ValueError, "edge attribute 'score' is float32", {"score": np.ones(1)}),
        (ValueError, "edge attribute 'score' is float32", {"score": np.ones((1, 2))}),
        # one entry per edge
        (ValueError, "one entry for each of the 1 edges", {"score": np.ones(2)}),
        (ValueError, "one entry for each of the 1 edges", {"new": np.float32(1)}),
        (ValueError, r"expected \(N,\) for a scalar", {"new": np.ones((1, 2, 2))}),
        (NotImplementedError, "not supported by the CSR", {"new": np.array(["a"])}),
        # names
        (ValueError, "not names of extra edge attributes", {"a/b": one}),
        # an attribute the graph itself holds
        (GraphIsReadOnly, "cannot write the edge attributes", {"weight": one}),
        (
            GraphIsReadOnly,
            "cannot write the edge attributes",
            {"weight": one, "x": one},
        ),
    ]
    for error, match, attrs in refused:
        with pytest.raises(error, match=match):
            db.write_edge_arrays(u[:1], v[:1], **attrs)
    for a, b, match in [
        (u[:2], v[:1], "one entry per edge in each"),
        (u[:1].astype(float), v[:1], "node ids are integers"),
        (np.array([-1]), v[:1], "an id is not negative"),
    ]:
        with pytest.raises(ValueError, match=match):
            db.write_edge_arrays(a, b, score=one)
    # a call that is refused records nothing
    assert snapshot(tmp_path / "pred") == held
    assert snapshot(tmp_path / "g.csr") == before
    assert db.edge_attrs == {"weight": "float32", "score": "float32"}

    # the writes that take edges as dictionaries are the graph's
    graph = nx.Graph()
    graph.add_edge(int(u[0]), int(v[0]), score=2.0)
    for write in [
        lambda: db.write_edges(graph.nodes, graph.edges, attributes=["score"]),
        lambda: db.bulk_write_edges(graph.nodes, graph.edges, attributes=["score"]),
        lambda: db.write_attrs(graph, edge_attrs=["score"]),
        lambda: db.drop_edges(),
    ]:
        with pytest.raises(GraphIsReadOnly, match="read-only through a handle"):
            write()
    # a handle that only reads refuses every write
    with pytest.raises(RuntimeError, match="read-only DB"):
        opened(tmp_path).write_edge_arrays(u[:1], v[:1], score=one)
    with pytest.raises(RuntimeError, match="read-only DB"):
        opened(tmp_path).write_edge_arrays(u[:1], v[:1], new=one)
    # a new attribute goes into the one directory that is open
    both = with_extra_fields(tmp_path, "pred", "more")
    with pytest.raises(ValueError, match="new edge attributes and 2 extra"):
        both.write_edge_arrays(u[:1], v[:1], new=one)
    both.write_edge_arrays(u[:1], v[:1], score=np.full(1, -1, np.float32))
    assert int((opened(tmp_path).read_arrays()[1]["score"] == -1).sum()) == 1
    assert not (tmp_path / "more").exists()
    # an attribute held twice is refused when the graph is opened
    with_extra_fields(tmp_path, "more").write_edge_arrays(u[:1], v[:1], score=one)
    with pytest.raises(ValueError, match="edge attribute 'score' is held by"):
        with_extra_fields(tmp_path, "pred", "more")
    # a plain handle writes the graph's edges, as ever
    with pytest.raises(ValueError, match="unknown edge attributes"):
        CSRGraphDataBase(tmp_path / "g.csr", mode="r+").write_edge_arrays(
            u[:1], v[:1], score=one
        )


def test_edge_attrs_may_declare_an_extra_attribute_and_is_never_needed(tmp_path):
    make_graph(tmp_path / "g.csr")
    u, v = edge_arrays()
    graph, pred = tmp_path / "g.csr", tmp_path / "pred"
    db = CSRGraphDataBase(
        graph, mode="r+", edge_attrs={"score": "float32"}, extra_fields=pred
    )
    # declared and never written: every edge reads as missing
    assert db.edge_attrs == {"weight": "float32", "score": "float32"}
    assert list(pred.glob("edge_*")) == []
    assert np.isnan(db.read_arrays()[1]["score"]).all()
    # Python numbers would have given float64
    with pytest.raises(ValueError, match="edge attribute 'score' is float32"):
        db.write_edge_arrays(u[:1], v[:1], score=np.array([1.0]))
    db.write_edge_arrays(u[:1], v[:1], score=np.ones(1, np.float32))
    # naming it again has the recorded type checked
    CSRGraphDataBase(graph, edge_attrs={"score": "float32"}, extra_fields=pred)
    with pytest.raises(ValueError, match="edge attribute 'score' is float32"):
        CSRGraphDataBase(graph, edge_attrs={"score": float}, extra_fields=pred)
    # a handle that only reads creates nothing
    with pytest.raises(ValueError, match="edge attributes .'more'. are neither in"):
        CSRGraphDataBase(graph, edge_attrs={"more": "float32"}, extra_fields=pred)
    # the reads return the ends of an edge under these names
    with pytest.raises(ValueError, match="not names of edge attributes"):
        CSRGraphDataBase(graph, mode="r+", edge_attrs={"u": int}, extra_fields=pred)
    # without extra fields a name the graph does not hold is unknown
    with pytest.raises(ValueError, match="edge attribute 'score' is not in"):
        CSRGraphDataBase(graph, edge_attrs={"score": "float32"})


def test_extra_edge_attributes_are_parts_and_are_dropped(tmp_path):
    ids, _ = make_graph(tmp_path / "g.csr")
    u, v = edge_arrays()
    graph, alone, shared = (tmp_path / f for f in ("g.csr", "alone", "shared"))
    before = snapshot(graph)
    db = with_extra_fields(tmp_path, "alone")
    with db.bulk_write_mode():
        db.write_edge_arrays(u, v, score=score_of(u, v))
        # declared, not finalized: the directory's metadata is the
        # attribute's, its segment is no part
        assert sorted(p.name for p in db.part_paths("edge_attr", "score")) == [
            "finalize.lock",
            "meta.json",
        ]
        assert part_files(db) == files_under(graph, alone)
    # alone in its directory, an attribute owns all of it
    assert sorted(db.part_paths("edge_attr", "score")) == files_under(alone)
    db = with_extra_fields(tmp_path, "shared")
    with db.bulk_write_mode():
        db.write_node_arrays(ids, label=(ids % 9).astype(np.int32))
        db.write_edge_arrays(u[10:], v[10:], ends=pair_of(u[10:], v[10:]))
        db.write_edge_arrays(u[10:], v[10:], cut=np.ones(E - 10, dtype=bool))

    db = with_extra_fields(tmp_path, "alone", "shared")
    assert db.parts() == [
        ("nodes", None),
        ("edges", None),
        ("node_attr", "label"),
        ("edge_attr", "weight"),
        ("edge_attr", "score"),
        ("edge_attr", "ends"),
        ("edge_attr", "cut"),
    ]
    assert part_files(db) == files_under(graph, alone, shared)
    # the metadata of a shared directory belongs to its first attribute
    held = json.loads((shared / "meta.json").read_text())["edge_arrays"]
    assert db.part_paths("edge_attr", "ends") == [shared / held["ends"]]
    assert len(db.part_paths("node_attr", "label")) == 3
    # not written yet: no files, where a graph without extra fields refuses
    assert db.part_paths("edge_attr", "later") == []
    with pytest.raises(ValueError, match="unknown edge attribute"):
        CSRGraphDataBase(graph).part_paths("edge_attr", "later")

    # one of the attributes of a directory, with writes of two unmerged
    with db.bulk_write_mode():
        db.write_edge_arrays(
            u[:10], v[:10], ends=pair_of(u[:10], v[:10]), cut=np.ones(10, dtype=bool)
        )
        db.write_edge_arrays(u[:10], v[:10], ends=pair_of(u[:10], v[:10]))
        db.write_node_arrays(ids[:10], label=np.zeros(10, np.int32))
        db.drop_edge_attr("ends")
        assert len(db.pending_paths()) == 2
        assert part_files(db) == files_under(graph, alone, shared)
    assert sorted(db.edge_attrs) == ["cut", "score", "weight"]
    assert CSRGraphDataBase.stored_extra_edge_fields(shared) == {"cut": "bool"}
    nodes, edges = db.read_arrays()
    assert edges["cut"].all() and int((nodes["label"] == 0).sum()) >= 10
    # created again by the next write, with the type that one has
    db = with_extra_fields(tmp_path, "shared")
    db.write_edge_arrays(u, v, ends=score_of(u, v))
    assert db.edge_attrs["ends"] == "float32"

    with pytest.raises(RuntimeError, match="read-only DB"):
        with_extra_fields(tmp_path, "alone", mode="r").drop_edge_attr("score")
    # the last attribute of a directory leaves the directory empty
    both = with_extra_fields(tmp_path, "alone", "shared")
    both.drop_edge_attr("score")
    assert files_under(alone) == []
    both.drop_edge_attr("score")  # not there: nothing to do
    both.drop_edge_attr("ends")
    both.drop_edge_attr("cut")
    assert CSRGraphDataBase.stored_extra_fields(shared) == {"label": "int32"}
    both.drop_node_attr("label")
    assert files_under(shared) == []
    assert both.parts() == CSRGraphDataBase(graph).parts()
    assert snapshot(graph) == before

    # an attribute the graph stores is the graph's to drop
    with pytest.raises(GraphIsReadOnly, match="cannot drop the edge attribute"):
        both.drop_edge_attr("weight")
    with pytest.raises(ValueError, match="unknown edge attribute"):
        CSRGraphDataBase(graph, mode="r+").drop_edge_attr("score")


def test_a_graph_without_edges_takes_extra_edge_fields(tmp_path):
    ids, pos, _, _ = graph_arrays(10)
    CSRGraphDataBase.from_arrays(
        tmp_path / "g.csr", ids, {"position": pos}, cell_size=20.0
    ).close()
    db = CSRGraphDataBase(
        tmp_path / "g.csr",
        mode="r+",
        edge_attrs={"score": "float32"},
        extra_fields=tmp_path / "pred",
    )
    with db.bulk_write_mode():
        db.write_edge_arrays(ids[:0], ids[:0], score=np.zeros(0, np.float32))
    nodes, edges = db.read_arrays()
    assert len(nodes["id"]) == 10
    assert edges["score"].shape == (0,) and edges["score"].dtype == np.float32
    with pytest.raises(ValueError, match="1 edges that are not edges"):
        db.write_edge_arrays(ids[:1], ids[1:2], score=np.ones(1, np.float32))


def test_every_edge_of_a_node_with_many_neighbours_is_found(tmp_path):
    rng = np.random.default_rng(3)
    n = 300
    ids, pos, _, _ = graph_arrays(n)
    pairs = np.unique(np.sort(rng.integers(0, n, size=(6000, 2)), axis=1), axis=0)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    u, v = ids[pairs[:, 0]], ids[pairs[:, 1]]
    CSRGraphDataBase.from_arrays(
        tmp_path / "g.csr", ids, {"position": pos}, u, v, cell_size=20.0
    ).close()
    db = opened(tmp_path, "r+")
    order = rng.permutation(len(u))
    with db.bulk_write_mode():
        for block in np.array_split(order, 7):
            db.write_edge_arrays(v[block], u[block], score=score_of(u[block], v[block]))
    # the stored array lines up with the graph's nbr: under each end of an
    # edge, the value of that edge
    folder = tmp_path / "g.csr" / db.meta["generation"]
    rows, indptr, nbr = (np.load(folder / f"{k}.npy") for k in ("ids", "indptr", "nbr"))
    assert int(np.diff(indptr).max()) > 30
    owner = np.repeat(np.arange(n), np.diff(indptr))
    (file,) = (tmp_path / "pred").glob("edge_score-*.npy")
    assert np.load(file).tolist() == score_of(rows[owner], rows[nbr]).tolist()
    _, edges = db.read_arrays()
    assert len(edges["u"]) == len(u)
    assert edges["score"].tolist() == score_of(edges["u"], edges["v"]).tolist()
