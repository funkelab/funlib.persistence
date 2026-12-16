# Graph databases

A graph database stores a `networkx` graph whose nodes have positions, and
returns the subgraph inside a `Roi`:

```python
from pathlib import Path

from funlib.geometry import Roi
from funlib.persistence.graphs import SQLiteGraphDataBase
from funlib.persistence.types import Vec

db = SQLiteGraphDataBase(
    Path("fragments.db"),
    position_attribute="position",
    mode="w",
    node_attrs={"position": Vec(int, 3), "score": float},
    edge_attrs={"merge_score": float},
)
db.write_graph(graph)                    # nodes and edges of a networkx graph
sub = db[Roi((0, 0, 0), (100, 100, 100))]   # the nodes in the ROI and their edges
```

`SQLiteGraphDataBase` keeps everything in one file and suits a single
process. `PgSQLGraphDatabase` talks to a PostgreSQL server and is the one
for many workers writing at once, which is how daisy and volara use it.
Both implement `GraphDataBase`, so the code that reads and writes subgraphs
does not depend on the backend.

Node and edge attributes are declared up front with their types. A scalar
attribute is a Python type such as `int`, `float` or `str`; a fixed-length
vector such as a position is a `Vec(dtype, size)` from
`funlib.persistence.types`, stored as one column per component. The
`position_attribute` is the vector the ROI query filters on.

An edge belongs to the ROI that contains its first endpoint `u`.
`write_graph(graph, roi)` writes the nodes whose position is inside the ROI
and the edges whose `u` is, and skips the rest, so blocks that each write
their own ROI never write a node or an edge twice. `read_graph(roi)` returns
the nodes inside the ROI and the edges whose `u` is inside it, which is how
a block sees the edges that leave it; `fetch_on_v=True` adds the edges
whose `v` is inside as well. A ROI that is unbounded on every axis, or no
ROI, reads the whole graph.

## A graph in memory-mapped arrays

`CSRGraphDataBase` keeps a graph as plain `.npy` arrays under a directory,
sorted so that the nodes of a region are a few runs of consecutive rows. It
is read by memory mapping and suits graphs that are written once and then
read block by block. Attributes are numbers or vectors of numbers.

A whole graph held in arrays is written in one call, and read back as
arrays:

```python
import numpy as np
from funlib.geometry import Roi
from funlib.persistence.graphs import CSRGraphDataBase

db = CSRGraphDataBase.from_arrays(
    "fragments.csr",
    ids,                                   # (N,) node ids
    {"position": positions, "size": sizes},  # (N, 3) and (N,)
    u, v,                                  # (M,) endpoint ids
    {"merge_score": scores},               # (M,)
    cell_size=3000.0,
)
nodes, edges = db.read_arrays(Roi((0, 0, 0), (100, 100, 100)), num_steps=1)
```

`read_arrays` returns the nodes in the ROI, every node within `num_steps`
edges of them, and the edges among the nodes read. `step_edges` names the
float edge attributes that make an edge a step: an edge is followed when
one of them is set on it.

By default an edge is returned when both of its ends are among the nodes
read, so the arrays are a graph on their own. That is not the rule of
`read_graph`, which also returns the edges that leave the ROI.
`edge_ends` selects the rule:

| `edge_ends` | an edge is returned when | same edges as |
|---|---|---|
| `"both"` (default) | both ends are among the nodes read | |
| `"u"` | its smaller-id end is among the nodes read | `read_graph(roi)`, `read_edges(roi)` on every backend |
| `"either"` | at least one end is among the nodes read | `read_graph(roi, fetch_on_v=True)` |

With `"u"` or `"either"` an edge can name a node whose attributes were not
read. Code that reads one backend as arrays and another through
`read_graph` asks for `edge_ends="u"` to get the same edges from both.

`read_block` is the read of a computation that writes one value per node of
a block: the nodes of the ROI, marked `own`, with the nodes within a
distance `context` of it and within `num_steps` edges of those.

```python
nodes, edges = db.read_block(roi, context=500, num_steps=2)
values = compute(nodes, edges)[nodes["own"]]
```

`CSRGraphDataBase.is_database(path)` tells such a directory from any other.

## Values on the nodes and edges of a graph: extra fields

Values computed on a finished graph, such as an embedding per node, do not
have to go into the graph's directory. The graph is opened with
`extra_fields`, the directory that holds them, and the extra attributes are
written and read through the database like stored ones:

```python
from funlib.persistence.graphs import CSRGraphDataBase

g = CSRGraphDataBase("fragments.csr", mode="r+", extra_fields="pred/model_a")
with g.bulk_write_mode():
    for roi in blocks:
        nodes, edges = g.read_block(roi, num_steps=2, node_attrs=["position"])
        own = nodes["own"]
        e, l = model(nodes, edges)          # float32 (N, 64) and int32 (N,)
        g.write_node_arrays(nodes["id"][own], embedding=e[own], label=l[own])

g = CSRGraphDataBase("fragments.csr", extra_fields="pred/model_a")
nodes, edges = g.read_arrays(roi, node_attrs=["position", "embedding"])
```

The path is enough. No attribute is named and no type is given: `meta.json`
in the directory records what it holds, and opening the graph with it
exposes every attribute there with its recorded type. `g.node_attrs` lists
the extra attributes after the stored ones, and `read_arrays`, `read_block`,
`read_nodes` and `read_graph` return them by name, for the same regions and
steps. `CSRGraphDataBase.stored_extra_fields(path)` tells what a directory
holds without opening a graph.

`extra_fields` also takes several directories,
`extra_fields=["pred/model_a", "pred/model_b"]`, and exposes the attributes
of all of them. An attribute that two of them hold, or that the graph itself
stores, is refused when the graph is opened. A directory that is empty or
does not exist yet is created by the first write in mode `"r+"`; in mode
`"r"` it is an error. An extra directory is never inside the graph's
directory, nor the other way round: both are refused.

**A new attribute is created by the first write that names it**, with the
type of the values written: `embedding=e` with `e` a float32 array of shape
`(N, 64)` declares a float32 vector of 64. The declaration is recorded in the
directory's `meta.json` under the directory's lock, so worker processes that
create the same attribute at the same moment agree on it. From then on an
array written to the attribute has that dtype and vector size, or the write
raises `ValueError`; nothing is cast. The writes that take nodes as
dictionaries (`write_nodes`, `bulk_write_nodes`, `write_attrs`) create an
attribute named in `attributes` from the values the nodes carry, when those
are numbers of one kind (bool, int or float, stored as bool, int64 or
float64) and one length; otherwise they raise and ask for a type. When no
node carries a value (an empty block) nothing is written and nothing is
created. A value for an attribute that exists is stored in the recorded type
or refused, never changed: a float for an integer or a bool, an integer for
a bool, and a sequence of another length than the vector raise. A Python
float takes the recorded float width and an integer the recorded integer
width, or becomes a float.

A write that is refused records nothing: none of the attributes it names is
created. The name of an extra attribute is made of letters, digits, `_`,
`.` and `-`, does not start with `.` or `-`, and has at most 233
characters, because it is part of the
name of a file. `id`, `step` and `own` are not names of attributes, because
the reads return arrays of those names. Node ids are integers that are not
negative, and a value
has to be in the range of the recorded type.

`node_attrs` is never needed for an extra attribute. It may name one with a
type, `node_attrs={"score": "float32"}`, to create it up front in mode
`"r+"`, for example float32 where Python numbers would give float64, or to
have the recorded type checked.

**A new attribute goes into the one directory that is open.** With several
directories open, a write that names an attribute none of them holds raises:
open the graph with the directory it is to go into. Attributes that exist
are written into the directory that holds them.

**The graph is read-only through such a handle.** Nothing in the graph's
directory is created, changed or locked. Writing edges, writing values of
stored attributes, `drop_edges`, and `drop_edge_attr` and `drop_node_attr`
of a stored attribute raise `GraphIsReadOnly`. The node
writes (`write_node_arrays`, `write_attrs`, `write_nodes`,
`bulk_write_nodes`) take extra attributes only, for nodes that exist, and
need no position, unless a `roi` is given: then a node with a value to write
carries its position (read the graph with it), and one without raises. A
node that carries neither a value nor a position is left out. `read_graph(roi)`
adds such a node for every edge that leaves the region, so
`g.write_attrs(g.read_graph(roi), roi=roi, node_attrs=[...])` writes the
nodes inside the region.

Writing is the database's: each handle appends to a segment file of its own
in the extra directory, and `finalize()`, or leaving `bulk_write_mode` in
the main process, merges the segments into the arrays. In a blockwise task
each worker opens the graph with the same `extra_fields` and writes inside
`bulk_write_mode(worker=True)`; the main process finalizes at the end. The
finalize rebuilds the arrays of the attributes that were written and reads
the graph's node ids, nothing else of the graph. A later finalize adds to
the values that are there, so a run can be taken up again; a node written
twice keeps its last value.

The values are stored in the graph's row order, one array per attribute, so
a region read has the graph's locality and there is no lookup by id. This
ties a directory to one graph. It records the graph's node count, the name
of the graph's arrays, and a checksum of its node ids in row order, and
opening it with a graph of another node count, other ids or another row
order raises `ValueError`. Adding edges to the graph, or building it again
from the same nodes, keeps the extra node attributes valid; adding nodes
does not.

```
pred/model_a/meta.json                 version, extends, node_attrs, arrays
pred/model_a/node_embedding-<x>.npy    (N, 64), in the graph's row order
pred/model_a/node_label-<x>.npy        (N,)
pred/model_a/segments/                 writes not yet in the arrays
pred/model_a/finalize.lock
```

### Values on the edges

A value per edge of a finished graph, such as the affinity a model gives
each edge, is an extra field as well. `write_edge_arrays(u, v, **attrs)`
takes the ids of the two ends of each edge, in either order, and one array
per attribute:

```python
g = CSRGraphDataBase("fragments.csr", mode="r+", extra_fields="pred/model_a")
with g.bulk_write_mode():
    for roi in blocks:
        nodes, edges = g.read_block(roi, edge_ends="u", edge_attrs=["merge_score"])
        refined = model(nodes, edges)       # float32, one per edge read
        g.write_edge_arrays(edges["u"], edges["v"], refined=refined)

g = CSRGraphDataBase("fragments.csr", extra_fields="pred/model_a")
nodes, edges = g.read_arrays(roi, edge_attrs=["merge_score", "refined"])
```

Everything said of the node attributes holds, with `edge_attrs` in place of
`node_attrs`:

- `g.edge_attrs` lists the extra edge attributes after the stored ones, and
  `read_arrays`, `read_block`, `read_edges` and `read_graph` return them by
  name; a float one may be named in `step_edges`.
  `CSRGraphDataBase.stored_extra_edge_fields(path)` tells what a directory
  holds.
- The first write that names an attribute creates it, with the dtype and
  vector size of the values written; later writes have that type or raise
  `ValueError`. `edge_attrs={"refined": "float32"}` creates one up front in
  mode `"r+"`, or has the recorded type checked.
- An attribute the graph itself stores is not written (`GraphIsReadOnly`),
  and one that the graph stores or two directories hold is refused when the
  graph is opened. Node and edge attributes are named apart, so one name
  may be both. `u` and `v` are not names of edge attributes.
- Each handle appends to a segment of its own, any number of processes
  write, and `finalize()` merges. An edge written twice keeps its last
  value. An edge that was never written reads as NaN, or 0 for an integer
  or a bool.
- A value for an edge that is not in the graph (two nodes that no edge
  joins, an end that is not a node) is not left out silently: the finalize
  raises `ValueError` and changes nothing, as for an id that is not a node.
- `drop_edge_attr(name)` removes an extra edge attribute as
  `drop_node_attr` removes an extra node attribute.

The values of edges are written as arrays. The writes that take edges as
dictionaries (`write_edges`, `bulk_write_edges`, `write_attrs` with
`edge_attrs`) are writes of the graph and raise `GraphIsReadOnly`.

A directory holds node attributes, edge attributes, or both. The values of
an edge attribute are stored like those of one the graph stores: in the
order of the graph's `nbr`, one entry under each end of an edge.
This ties them to the graph's edges, so a directory that holds an edge
attribute also records the graph's edge count and a checksum of its edges,
and opening it with a graph of other edges raises `ValueError`. Building the
graph again from the same nodes and edges keeps it valid. Adding an edge to
the graph does not, and the directory is then refused whole, with the node
attributes it may hold: keep node and edge attributes in directories apart
where the graph may still get edges.

```
pred/model_a/meta.json                 version 2; extends with num_edges and
                                       edges_crc32; edge_attrs, edge_arrays
pred/model_a/edge_refined-<x>.npy      (2 E,), in the order of the graph's nbr
```

A directory that holds node attributes only is written as before, as
version 1, and is read by releases that know no extra edge attributes. The
first edge attribute makes it version 2, which those releases refuse;
dropping its last edge attribute makes it version 1 again.

What to know:

- A node that was never written reads as NaN, and as 0 for an integer or a
  bool, which cannot be told from a written 0. Use a float, or a value
  other than 0, where the difference matters. A written NaN counts as not
  written.
- A value for an id that is not a node of the graph is found at the
  finalize, which raises `ValueError` and changes nothing. The segments
  stay; remove the one named in the error to go on.
- Finalize when the writers are done: a record appended to a segment while
  it is being merged is lost. Several finalizes at once run one after the
  other. A record cut short by a killed writer is ignored with a warning,
  and its block has to be written again.
- Which of two processes wrote a node "last" is decided by the names of
  their segment files, not by time. Within one process it is the order of
  the writes.
- A read that returns an extra attribute raises `UnfinalizedWrites` while
  its directory has segments. A read that names other attributes does not,
  so a worker reads the graph (`node_attrs=[...]` without the attribute it
  is writing) while the run is under way.
- With several directories open, `finalize()` merges every one. A directory
  that fails does not keep the others from being merged; one error is raised
  as it is, several as an `ExceptionGroup`. A directory with nothing to
  merge, or that does not exist yet, is left alone.
- A finalize removes `node_<attr>-*.npy` and `edge_<attr>-*.npy` files in the directory that its
  `meta.json` does not name, which a finalize that was killed can leave.
- An error raised inside `bulk_write_mode` is the one that reaches the
  caller; what was written before it is still merged.
- Finalize holds the node ids and the attributes it rebuilds in memory; the
  graph's edges are memory-mapped when values of edges are merged.
- A handle sees the arrays of the finalize it last loaded; open the graph
  again to see what another process finalized since.

## The parts of a stored graph

Several tasks often write into one graph: one writes the nodes, another adds
the edges, a third adds one attribute. To take back what one of them wrote,
or to measure it, a stored graph is addressed by its parts:

- the **nodes**: ids and positions, and what it takes to have nodes at all;
- the **edges**: which node is joined to which;
- each **node attribute**, by name;
- each **edge attribute**, by name.

An attribute is never part of the nodes or of the edges, so "the nodes with
attributes `a` and `b`" are three parts. The position attribute is the
exception: it belongs to the nodes.

### Dropping a part

```python
db.drop_edges()                  # every edge and edge attribute value; the nodes stay
db.drop_node_attr("embedding")   # one node attribute
db.drop_edge_attr("merge_score") # one edge attribute
```

After `drop_node_attr` or `drop_edge_attr` the graph reads as if the
attribute had never been written, and the attribute can be written again.
Nothing else changes. There is no call that drops the nodes: edges and
attributes are stored against the nodes, so dropping the nodes is dropping
the graph. Opening it with `mode="w"` does that on every backend.

| | `drop_edges` | `drop_node_attr`, `drop_edge_attr` |
|---|---|---|
| `SQLiteGraphDataBase`, `PgSQLGraphDatabase` | the edges table is dropped and created again, empty | the attribute's column is set to NULL on every row (every column of a `Vec` in SQLite); the column stays |
| `CSRGraphDataBase`, attribute stored in the graph | the arrays are built again without edges; unmerged edge writes are removed | the arrays are built again with every value of the attribute missing (NaN, or 0 for an integer or a bool); the attribute stays declared and its array keeps its size |
| `CSRGraphDataBase`, attribute in `extra_fields` | refused: `GraphIsReadOnly` | the attribute's array, its unmerged writes and its declaration are removed; the last attribute of a directory leaves the directory empty |

A handle opened in mode `"r"` raises `RuntimeError`. The position attribute
and an attribute the graph does not declare raise `ValueError`. One case is
not an error: through a CSR handle with `extra_fields`, a node or edge
attribute that none of the directories holds was never written, and dropping
it does nothing. `GraphDataBase` itself raises `NotImplementedError` for all three
calls, which is what a backend that cannot drop a part does.

What to know:

- An extra attribute is created by the first write that names it, so
  dropping it removes the declaration too, and the next run may write
  another type. An attribute stored in a graph (CSR or SQL) is declared when
  the graph is created and stays declared.
- A CSR drop takes the lock a finalize takes, on the directory it changes,
  and a drop of something stored in the graph is a finalize: it merges the
  unmerged writes, holds the whole graph in memory and writes a new set of
  arrays. Several drops and finalizes at once run one after the other. Like
  a finalize, drop when the writers are done: a record appended to a
  segment while it is being rewritten is lost.
- A handle that was open during another handle's drop keeps reading the
  arrays it loaded; open the graph again to see the drop.
- In SQL, `drop_edges` is not for use inside `bulk_write_mode`, which
  expects the table and indexes it prepared. In PostgreSQL the calls wait
  for other open transactions on the table, as any `DROP TABLE` or
  `UPDATE` does.

### The files of a part

A CSR graph is files, and every file belongs to exactly one part.
`parts()` lists the parts and `part_paths` names the files of one:

```python
db = CSRGraphDataBase("fragments.csr", extra_fields="pred/model_a")
db.parts()
# [("nodes", None), ("edges", None), ("node_attr", "size"),
#  ("node_attr", "embedding"), ("edge_attr", "merge_score")]
db.part_paths("node_attr", "embedding")   # [Path("pred/model_a/meta.json"), ...]
sum(p.stat().st_size for p in db.part_paths("edges"))
```

The library returns paths and leaves sizes to the caller. The paths are
files, never directories, read from disk at each call:

| part | files |
|---|---|
| `"nodes"` | `meta.json` and `finalize.lock` of the graph's directory; the arrays `ids`, `cell_keys`, `cell_start` and that of the position |
| `"edges"` | the arrays `indptr` and `nbr`; present once the graph is finalized, with or without edges |
| `"node_attr"`, stored in the graph | the attribute's array; present for every declared attribute, written or not |
| `"node_attr"`, in `extra_fields` | the attribute's array, once a finalize wrote it; the directory's `meta.json` and `finalize.lock` belong to the first attribute its `meta.json` declares, so an attribute alone in a directory owns all of it |
| `"edge_attr"`, stored in the graph | the attribute's array |
| `"edge_attr"`, in `extra_fields` | as for a node attribute there; the first attribute of a directory is its first node attribute, or its first edge attribute when it holds none of the nodes |

Writes that are not merged yet are the exception. A segment file holds the
records of one handle as they were written, nodes or edges with several
attributes together, so it belongs to no part until `finalize()` merges it.
`pending_paths()` lists the segment files; after a finalize it is empty and
the parts are every file. Before the first finalize only the nodes have
files, the graph's `meta.json`. The parts of all the graph's files are the
ones of a handle opened with every `extra_fields` directory; a handle opened
without them lists the graph's own directory. Arrays that a killed finalize
left behind belong to no part.

`part_paths` raises `ValueError` for the position attribute and for an
attribute the graph does not declare. Through a handle with `extra_fields`
a node or edge attribute that no directory holds has no files and returns
`[]`.

A graph in SQL has no files per part: nodes, edges and attributes are
tables and columns of one database. `SQLiteGraphDataBase.paths()` lists the
files of the whole database (the database file, its `-wal` and `-shm`
files while they exist, and `<name>-meta.json`); a PostgreSQL database has
no files to list.
