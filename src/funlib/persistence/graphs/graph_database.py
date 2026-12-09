import logging
from abc import ABC, abstractmethod
from typing import Any

from funlib.geometry import Roi
from networkx import Graph

from ..types import Vec

logger = logging.getLogger(__name__)


AttributeType = type | str | Vec


class GraphDataBase(ABC):
    """
    Interface for graph databases that supports slicing to retrieve
    and write subgraphs.

    Implementations should support the following interactions::

        # graph_db is a GraphDataBase

        # slicing with ROI to extract a subgraph
        sub_graph = graph_db[Roi((0, 0, 0), (10, 10, 10))]

        # sub_graph is a networkx Graph or DiGraph

        # write graphs
        graph_db.write_graph(sub_graph, Roi((0, 0, 0), (10, 10, 10)))

    """

    def __getitem__(self, roi) -> Graph:
        return self.read_graph(roi)

    def drop_edges(self) -> None:
        """
        Remove every edge and the values of every edge attribute, keeping
        the nodes and their attributes.

        A stored graph has these parts: its **nodes**, its **edges**, and
        each **node attribute** and each **edge attribute** by name. The
        position belongs to the nodes. ``drop_edges``,
        :meth:`drop_node_attr` and :meth:`drop_edge_attr` each remove one
        part and leave the others as they are. There is no call that drops
        the nodes: edges and attributes are stored against the nodes, so
        dropping the nodes is dropping the graph, which opening it with mode
        ``"w"`` does.

        A backend that cannot drop a part raises ``NotImplementedError``;
        this base class does for all three.
        """
        raise NotImplementedError(f"{type(self).__name__} cannot drop its edges")

    def drop_node_attr(self, name: str) -> None:
        """
        Remove the values of one node attribute, keeping the nodes, the
        edges and every other attribute. The graph then reads as if the
        attribute had never been written, and the attribute can be written
        again. The position attribute is part of the nodes and is refused.

        Arguments:

            name (``str``):

                The node attribute to drop.
        """
        raise NotImplementedError(
            f"{type(self).__name__} cannot drop a node attribute alone"
        )

    def drop_edge_attr(self, name: str) -> None:
        """
        Remove the values of one edge attribute, keeping the nodes, the
        edges and every other attribute. The graph then reads as if the
        attribute had never been written, and the attribute can be written
        again.

        Arguments:

            name (``str``):

                The edge attribute to drop.
        """
        raise NotImplementedError(
            f"{type(self).__name__} cannot drop an edge attribute alone"
        )

    @property
    @abstractmethod
    def node_attrs(self) -> dict[str, AttributeType]:
        """
        Return the node attributes supported by the database.
        """
        pass

    @property
    @abstractmethod
    def edge_attrs(self) -> dict[str, AttributeType]:
        """
        Return the edge attributes supported by the database.
        """
        pass

    @abstractmethod
    def read_graph(
        self,
        roi: Roi | None = None,
        read_edges: bool = True,
        node_attrs: list[str] | None = None,
        edge_attrs: list[str] | None = None,
        nodes_filter: dict[str, Any] | None = None,
        edges_filter: dict[str, Any] | None = None,
        fetch_on_v: bool = False,
    ) -> Graph:
        """
        Read a graph from the database for a given roi.

        Arguments:

            roi (``Roi`` or ``None``):

                The region of interest to read. If ``None``, read the entire graph.

            read_edges (``bool``):

                If ``True``, read the edges of the graph. If ``False``, only read the nodes.

            node_attrs (``list[str]`` or ``None``):

                If not ``None``, only read the given node attributes.

            edge_attrs (``list[str]`` or ``None``):

                If not ``None``, only read the given edge attributes.

            nodes_filter (``dict[str, Any]`` or ``None``):

                If not ``None``, only read nodes matching these attribute values.

            edges_filter (``dict[str, Any]`` or ``None``):

                If not ``None``, only read edges matching these attribute values.

            fetch_on_v (``bool``):

                If ``True``, also fetch edges where the ``v`` endpoint matches
                (i.e., either endpoint is in the ROI or node list). If ``False``
                (default), only fetch edges where ``u`` matches.

        """
        pass

    @abstractmethod
    def write_graph(
        self,
        graph: Graph,
        roi: Roi | None = None,
        write_nodes: bool = True,
        write_edges: bool = True,
        node_attrs: list[str] | None = None,
        edge_attrs: list[str] | None = None,
        fail_if_exists: bool = False,
        delete: bool = False,
    ) -> None:
        """
        Write a graph from the database for a given roi.

        Arguments:

            graph (``Graph`` or ``DiGraph``):

                The graph to write.

            roi (``Roi`` or ``None``):

                The region of interest to write to. If ``None``, write the entire graph.

            write_nodes (``bool``):

                If ``True``, write the nodes of the graph. If ``False``, only write the edges.

            write_edges (``bool``):

                If ``True``, write the edges of the graph. If ``False``, only write the nodes.
                Edges will only be written if `u` is contained in the roi.

            node_attrs (``list[str]`` or ``None``):

                If not ``None``, only write the given node attributes.

            edge_attrs (``list[str]`` or ``None``):

                If not ``None``, only write the given edge attributes.

            fail_if_exists (``bool``):

                If ``True``, fail if a node or edge in the graph already exists in the database.

            delete (``bool``):

                If ``True``, delete the graph (possibly within the roi) in the database before writing.

        """
        pass

    @abstractmethod
    def write_attrs(
        self,
        graph: Graph,
        roi: Roi | None = None,
        node_attrs: list[str] | None = None,
        edge_attrs: list[str] | None = None,
    ) -> None:
        """
        Alias call to write_graph with write_nodes and write_edges set to False.
        """
        pass

    @abstractmethod
    def bulk_write_graph(
        self,
        graph: Graph,
        roi: Roi | None = None,
        write_nodes: bool = True,
        write_edges: bool = True,
        node_attrs: list[str] | None = None,
        edge_attrs: list[str] | None = None,
    ) -> None:
        """
        Fast bulk write of a graph. Mirrors ``write_graph`` but optimized
        for large batch inserts. Does not support ``fail_if_exists`` or
        ``delete``.
        """
        pass

    @abstractmethod
    def bulk_write_mode(
        self,
        worker: bool = False,
        node_writes: bool = True,
        edge_writes: bool = True,
    ):
        """Context manager that optimizes the database for bulk writes.

        Drops indexes and adjusts database settings for maximum write
        throughput, then restores them on exit.

        Arguments:

            worker (``bool``):

                If ``False`` (default), drops and rebuilds indexes around the
                block. Set to ``True`` for parallel workers whose orchestrator
                manages indexes separately — only session-level performance
                settings will be adjusted.

            node_writes (``bool``):

                If ``True`` (default), drop/rebuild node primary key and
                position indexes. Ignored when ``worker=True``.

            edge_writes (``bool``):

                If ``True`` (default), drop/rebuild edge primary key index.
                Ignored when ``worker=True``.
        """
        pass
