import json
import logging
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from funlib.geometry import Roi

from ..types import Vec
from .sql_graph_database import AttributeType, SQLGraphDataBase

logger = logging.getLogger(__name__)


class SQLiteGraphDataBase(SQLGraphDataBase):
    def __init__(
        self,
        db_file: Path,
        position_attribute: str,
        mode: str = "r+",
        directed: bool | None = None,
        total_roi: Roi | None = None,
        nodes_table: str = "nodes",
        edges_table: str = "edges",
        endpoint_names: list[str] | None = None,
        node_attrs: dict[str, AttributeType] | None = None,
        edge_attrs: dict[str, AttributeType] | None = None,
    ):
        self.db_file = db_file
        self.meta_collection = self.db_file.parent / f"{self.db_file.stem}-meta.json"
        self.con = sqlite3.connect(db_file)
        self.cur = self.con.cursor()

        self._node_array_columns = None
        self._edge_array_columns = None

        super().__init__(
            mode=mode,
            position_attribute=position_attribute,
            directed=directed,
            total_roi=total_roi,
            nodes_table=nodes_table,
            edges_table=edges_table,
            endpoint_names=endpoint_names,
            node_attrs=node_attrs,
            edge_attrs=edge_attrs,
        )

    def close(self):
        self.con.close()

    def paths(self) -> list[Path]:
        """The files that hold the database now: the database file, the
        ``-wal`` and ``-shm`` files SQLite keeps beside it while it uses
        them, and the ``<name>-meta.json`` file of the graph's metadata.

        Nodes, edges and attributes are tables and columns of the one
        database file: a part of an SQL graph has no files of its own."""
        db_file = Path(self.db_file)
        files = [
            db_file,
            db_file.with_name(f"{db_file.name}-wal"),
            db_file.with_name(f"{db_file.name}-shm"),
            self.meta_collection,
        ]
        return [file for file in files if file.exists()]

    @contextmanager
    def bulk_write_mode(self, worker=False, node_writes=True, edge_writes=True):
        prev_sync = self.cur.execute("PRAGMA synchronous").fetchone()[0]
        self.cur.execute("PRAGMA synchronous=OFF")
        self.cur.execute("PRAGMA journal_mode=WAL")
        self.con.commit()

        if not worker and node_writes:
            self.cur.execute("DROP INDEX IF EXISTS pos_index")
            self.con.commit()

        try:
            yield
        finally:
            self.con.commit()

            if not worker and node_writes:
                if self.ndims > 1:
                    position_columns = self.node_array_columns[self.position_attribute]
                else:
                    position_columns = [self.position_attribute]
                self.cur.execute(
                    f"CREATE INDEX IF NOT EXISTS pos_index ON "
                    f"{self.nodes_table_name}({','.join(position_columns)})"
                )
                self.con.commit()

            self.cur.execute(f"PRAGMA synchronous={prev_sync}")
            self.con.commit()

    @property
    def node_array_columns(self):
        if not self._node_array_columns:
            self._node_array_columns = {
                attr: [f"{attr}_{d}" for d in range(attr_type.size)]
                for attr, attr_type in self.node_attrs.items()
                if isinstance(attr_type, Vec)
            }
        return self._node_array_columns

    @property
    def edge_array_columns(self):
        if not self._edge_array_columns:
            self._edge_array_columns = {
                attr: [f"{attr}_{d}" for d in range(attr_type.size)]
                for attr, attr_type in self.edge_attrs.items()
                if isinstance(attr_type, Vec)
            }
        return self._edge_array_columns

    def _drop_edges(self) -> None:
        logger.info("dropping edges table %s", self.edges_table_name)
        self.cur.execute(f"DROP TABLE IF EXISTS {self.edges_table_name}")

    def _drop_tables(self) -> None:
        logger.info(
            "dropping collections %s, %s",
            self.nodes_table_name,
            self.edges_table_name,
        )

        self.cur.execute(f"DROP TABLE IF EXISTS {self.nodes_table_name}")
        self.cur.execute(f"DROP TABLE IF EXISTS {self.edges_table_name}")
        self.cur.execute("DROP TABLE IF EXISTS edge_index")

        if self.meta_collection.exists():
            self.meta_collection.unlink()

    def _create_tables(self) -> None:
        node_columns = ["id INTEGER not null PRIMARY KEY"]
        for attr in self.node_attrs.keys():
            if attr in self.node_array_columns:
                node_columns += self.node_array_columns[attr]
            else:
                node_columns.append(attr)

        self.cur.execute(
            f"CREATE TABLE IF NOT EXISTS "
            f"{self.nodes_table_name}("
            f"{', '.join(node_columns)}"
            ")"
        )
        if self.ndims > 1:
            position_columns = self.node_array_columns[self.position_attribute]
        else:
            position_columns = [self.position_attribute]
        self.cur.execute(
            f"CREATE INDEX IF NOT EXISTS pos_index ON {self.nodes_table_name}({','.join(position_columns)})"
        )
        edge_columns = [
            f"{self.endpoint_names[0]} INTEGER not null",
            f"{self.endpoint_names[1]} INTEGER not null",
        ]
        for attr in self.edge_attrs.keys():
            if attr in self.edge_array_columns:
                edge_columns += self.edge_array_columns[attr]
            else:
                edge_columns.append(attr)
        self.cur.execute(
            f"CREATE TABLE IF NOT EXISTS {self.edges_table_name}("
            + f"{', '.join(edge_columns)}"
            + f", PRIMARY KEY ({self.endpoint_names[0]}, {self.endpoint_names[1]})"
            + ")"
        )
        # the primary key only serves lookups on the first endpoint; reads
        # with fetch_on_v=True also match on the second one
        self.cur.execute(
            f"CREATE INDEX IF NOT EXISTS "
            f"{self.edges_table_name}_{self.endpoint_names[1]}_index ON "
            f"{self.edges_table_name}({self.endpoint_names[1]})"
        )

    def _store_metadata(self, metadata):
        with open(self.meta_collection, "w") as f:
            json.dump(metadata, f)

    def _read_metadata(self) -> dict[str, Any] | None:
        if not self.meta_collection.exists():
            return None

        with open(self.meta_collection) as f:
            return json.load(f)

    def _select_query(self, query):
        # replace array_name[1] with array_name_0
        #                   ^^^
        #             Yes, that's not a typo
        #
        # If SQL dialects allow array element access, they start counting at 1.
        # We don't want that, we start counting at 0 like normal people.
        query = re.sub(r"\[(\d+)\]", lambda m: "_" + str(int(m.group(1)) - 1), query)

        try:
            return self.cur.execute(query)
        except sqlite3.OperationalError as e:
            raise ValueError(query) from e

    def _insert_query(self, table, columns, values, fail_if_exists=False, commit=True):
        # explode array attributes into multiple columns

        exploded_values = []
        for row in values:
            exploded_columns = []
            exploded_row_values = []
            for column, value in zip(columns, row, strict=False):
                if column in self.node_array_columns:
                    for c, v in zip(
                        self.node_array_columns[column], value, strict=False
                    ):
                        exploded_columns.append(c)
                        exploded_row_values.append(v)
                else:
                    exploded_columns.append(column)
                    exploded_row_values.append(value)
            exploded_values.append(exploded_row_values)

        columns = exploded_columns
        values = exploded_values

        insert_statement = (
            f"INSERT{' OR IGNORE' if not fail_if_exists else ''} INTO {table} "
            f"({', '.join(columns)}) VALUES ({', '.join(['?'] * len(columns))})"
        )
        try:
            self.cur.executemany(insert_statement, values)
        except sqlite3.IntegrityError as e:
            raise ValueError(
                f"Failed to insert values {values} with types {[[type(x) for x in row] for row in values]} into table {table} with columns {columns}"
            ) from e

        if commit:
            self.con.commit()

    def _bulk_insert(self, table, columns, rows) -> None:
        # Explode array columns for SQLite (same logic as _insert_query)
        array_columns = (
            self.node_array_columns
            if table == self.nodes_table_name
            else self.edge_array_columns
        )

        exploded_columns: list[str] = []
        exploded_rows = []
        for row in rows:
            exploded_cols = []
            exploded_vals = []
            for column, value in zip(columns, row, strict=False):
                if column in array_columns:
                    for c, v in zip(array_columns[column], value, strict=False):
                        exploded_cols.append(c)
                        exploded_vals.append(v)
                else:
                    exploded_cols.append(column)
                    exploded_vals.append(value)
            if not exploded_columns:
                exploded_columns = exploded_cols
            exploded_rows.append(exploded_vals)

        if not exploded_rows:
            return

        insert_statement = (
            f"INSERT OR IGNORE INTO {table} "
            f"({', '.join(exploded_columns)}) "
            f"VALUES ({', '.join(['?'] * len(exploded_columns))})"
        )
        self.cur.executemany(insert_statement, exploded_rows)
        self.con.commit()

    def _update_query(self, query, commit=True):
        try:
            self.cur.execute(query)
        except sqlite3.OperationalError as e:
            raise ValueError(query) from e

        if commit:
            self.con.commit()

    def _commit(self):
        self.con.commit()

    def _node_attrs_to_columns(self, attrs):
        columns = []
        for attr in attrs:
            attr_type = self.node_attrs[attr]
            if isinstance(attr_type, Vec):
                columns += [f"{attr}_{d}" for d in range(attr_type.size)]
            else:
                columns.append(attr)
        return columns

    def _columns_to_node_attrs(self, columns, attrs):
        result = {}
        for attr in attrs:
            if attr in self.node_array_columns:
                value = tuple(
                    columns[f"{attr}_{d}"]
                    for d in range(len(self.node_array_columns[attr]))
                )
            else:
                value = columns[attr]
            result[attr] = value
        return result

    def _edge_attrs_to_columns(self, attrs):
        columns = []
        for attr in attrs:
            attr_type = self.edge_attrs[attr]
            if isinstance(attr_type, Vec):
                columns += [f"{attr}_{d}" for d in range(attr_type.size)]
            else:
                columns.append(attr)
        return columns

    def _columns_to_edge_attrs(self, columns, attrs):
        result = {}
        for attr in attrs:
            if attr in self.edge_array_columns:
                value = tuple(
                    columns[f"{attr}_{d}"]
                    for d in range(len(self.edge_array_columns[attr]))
                )
            else:
                value = columns[attr]
            result[attr] = value
        return result
