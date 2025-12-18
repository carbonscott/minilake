"""Metadata catalog for queryable array/group attributes."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import zarr


@dataclass
class CatalogEntry:
    """A single metadata entry from the catalog."""

    path: str
    object_type: Literal["array", "group"]
    snapshot_id: str
    attributes: dict[str, Any]
    shape: tuple[int, ...] | None = None
    dtype: str | None = None
    chunks: tuple[int, ...] | None = None
    indexed_at: datetime | None = None


class CatalogManager:
    """
    Manages the metadata catalog for a repository.

    The catalog indexes Zarr array/group attributes into a SQLite database
    for efficient querying.

    Usage:
        catalog = CatalogManager(repo_path / "catalog.db")

        # Index metadata from a session
        catalog.index_session(session, snapshot_id, branch="main")

        # Query by attribute
        results = catalog.search(
            branch="main",
            filters={"units": "celsius"}
        )

        # List all arrays with specific attribute
        for entry in catalog.search(branch="main", has_attr="source"):
            print(entry.path, entry.attributes["source"])
    """

    SCHEMA_VERSION = "1.0"

    def __init__(self, catalog_path: Path):
        """
        Initialize the catalog manager.

        Args:
            catalog_path: Path to the catalog.db file
        """
        self._path = catalog_path
        self._ensure_schema()

    def _get_connection(self) -> sqlite3.Connection:
        """Get a database connection."""
        conn = sqlite3.connect(self._path)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_schema(self) -> None:
        """Create database schema if not exists."""
        with self._get_connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS catalog_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS metadata_entries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    path TEXT NOT NULL,
                    object_type TEXT NOT NULL,
                    snapshot_id TEXT NOT NULL,
                    branch TEXT,
                    attributes TEXT NOT NULL,
                    shape TEXT,
                    dtype TEXT,
                    chunks TEXT,
                    indexed_at TEXT NOT NULL,
                    UNIQUE(path, snapshot_id)
                );

                CREATE INDEX IF NOT EXISTS idx_snapshot ON metadata_entries(snapshot_id);
                CREATE INDEX IF NOT EXISTS idx_branch ON metadata_entries(branch);
                CREATE INDEX IF NOT EXISTS idx_path ON metadata_entries(path);
                CREATE INDEX IF NOT EXISTS idx_object_type ON metadata_entries(object_type);
                """
            )

            # Set schema version if not exists
            cursor = conn.execute(
                "SELECT value FROM catalog_meta WHERE key = 'schema_version'"
            )
            if cursor.fetchone() is None:
                conn.execute(
                    "INSERT INTO catalog_meta (key, value) VALUES (?, ?)",
                    ("schema_version", self.SCHEMA_VERSION),
                )

    # -------------------------------------------------------------------------
    # Indexing Operations
    # -------------------------------------------------------------------------

    def index_session(
        self,
        store,
        snapshot_id: str,
        branch: str | None = None,
    ) -> int:
        """
        Index all arrays and groups from a session store.

        Walks the entire Zarr hierarchy and indexes metadata.

        Args:
            store: Zarr store from icechunk session
            snapshot_id: Snapshot ID being indexed
            branch: Optional branch name

        Returns:
            Number of entries indexed
        """
        count = 0

        # Open the root group
        try:
            root = zarr.open_group(store, mode="r")
        except Exception:
            # Empty repository, nothing to index
            return 0

        # Index root group
        self.index_object("/", root, snapshot_id, branch)
        count += 1

        # Walk the hierarchy
        count += self._walk_and_index(root, "/", snapshot_id, branch)

        return count

    def _walk_and_index(
        self,
        group: zarr.Group,
        parent_path: str,
        snapshot_id: str,
        branch: str | None,
    ) -> int:
        """Recursively walk and index a group's contents."""
        count = 0

        for name, item in group.members():
            if parent_path == "/":
                path = f"/{name}"
            else:
                path = f"{parent_path}/{name}"

            self.index_object(path, item, snapshot_id, branch)
            count += 1

            # Recurse into groups
            if isinstance(item, zarr.Group):
                count += self._walk_and_index(item, path, snapshot_id, branch)

        return count

    def index_entry(
        self,
        path: str,
        object_type: Literal["array", "group"],
        snapshot_id: str,
        attributes: dict[str, Any],
        shape: tuple[int, ...] | None = None,
        dtype: str | None = None,
        chunks: tuple[int, ...] | None = None,
        branch: str | None = None,
    ) -> None:
        """
        Index a single entry with explicit metadata.

        Generic method that accepts metadata from any source.
        Use this for non-Zarr formats or when metadata comes from
        sidecar files, databases, or other sources.

        Args:
            path: Path within repository (e.g., "/observations/temp")
            object_type: Either "array" or "group"
            snapshot_id: Snapshot ID or version identifier
            attributes: Metadata dictionary (from any source)
            shape: Array shape (arrays only)
            dtype: Data type string (arrays only)
            chunks: Chunk shape (arrays only)
            branch: Optional branch name
        """
        indexed_at = datetime.now(timezone.utc).isoformat()

        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO metadata_entries
                (path, object_type, snapshot_id, branch, attributes, shape, dtype, chunks, indexed_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    path,
                    object_type,
                    snapshot_id,
                    branch,
                    json.dumps(attributes),
                    json.dumps(shape) if shape else None,
                    dtype,
                    json.dumps(chunks) if chunks else None,
                    indexed_at,
                ),
            )

    def index_object(
        self,
        path: str,
        obj: zarr.Array | zarr.Group,
        snapshot_id: str,
        branch: str | None = None,
    ) -> None:
        """
        Index a Zarr array or group.

        Convenience method that extracts metadata from Zarr objects.
        For non-Zarr sources, use index_entry() directly.

        Args:
            path: Path within repository (e.g., "/observations/temp")
            obj: Zarr Array or Group object
            snapshot_id: Snapshot ID
            branch: Optional branch name
        """
        is_array = isinstance(obj, zarr.Array)

        # Extract attributes from Zarr object
        try:
            attributes = dict(obj.attrs)
        except Exception:
            attributes = {}

        # Extract array-specific info
        shape = obj.shape if is_array else None
        dtype = str(obj.dtype) if is_array else None
        chunks = obj.chunks if is_array else None

        # Delegate to generic method
        self.index_entry(
            path=path,
            object_type="array" if is_array else "group",
            snapshot_id=snapshot_id,
            attributes=attributes,
            shape=shape,
            dtype=dtype,
            chunks=chunks,
            branch=branch,
        )

    def remove_snapshot(self, snapshot_id: str) -> int:
        """
        Remove all entries for a snapshot.

        Args:
            snapshot_id: Snapshot to remove

        Returns:
            Number of entries removed
        """
        with self._get_connection() as conn:
            cursor = conn.execute(
                "DELETE FROM metadata_entries WHERE snapshot_id = ?",
                (snapshot_id,),
            )
            return cursor.rowcount

    # -------------------------------------------------------------------------
    # Query Operations
    # -------------------------------------------------------------------------

    def search(
        self,
        snapshot_id: str | None = None,
        branch: str | None = None,
        filters: dict[str, Any] | None = None,
        has_attr: str | None = None,
        object_type: Literal["array", "group"] | None = None,
        path_prefix: str | None = None,
    ) -> list[CatalogEntry]:
        """
        Search the catalog for matching entries.

        Must specify either snapshot_id or branch.

        Args:
            snapshot_id: Query specific snapshot
            branch: Query latest snapshot on branch
            filters: Attribute key-value filters (exact match)
            has_attr: Filter to entries that have this attribute key
            object_type: Filter by "array" or "group"
            path_prefix: Filter by path prefix

        Returns:
            List of matching CatalogEntry objects

        Example:
            # Find all arrays with units='celsius' on main branch
            catalog.search(
                branch="main",
                filters={"units": "celsius"},
                object_type="array"
            )
        """
        if snapshot_id is None and branch is None:
            raise ValueError("Must specify either snapshot_id or branch")

        conditions = []
        params = []

        if snapshot_id is not None:
            conditions.append("snapshot_id = ?")
            params.append(snapshot_id)
        elif branch is not None:
            conditions.append("branch = ?")
            params.append(branch)

        if object_type is not None:
            conditions.append("object_type = ?")
            params.append(object_type)

        if path_prefix is not None:
            conditions.append("path LIKE ?")
            params.append(f"{path_prefix}%")

        query = "SELECT * FROM metadata_entries"
        if conditions:
            query += " WHERE " + " AND ".join(conditions)

        with self._get_connection() as conn:
            cursor = conn.execute(query, params)
            rows = cursor.fetchall()

        results = []
        for row in rows:
            entry = self._row_to_entry(row)

            # Apply attribute filters in Python (JSON fields)
            if filters:
                match = all(
                    entry.attributes.get(k) == v for k, v in filters.items()
                )
                if not match:
                    continue

            if has_attr:
                if has_attr not in entry.attributes:
                    continue

            results.append(entry)

        return results

    def get_entry(
        self,
        path: str,
        snapshot_id: str | None = None,
        branch: str | None = None,
    ) -> CatalogEntry | None:
        """
        Get a specific entry by path.

        Args:
            path: Object path
            snapshot_id: Specific snapshot
            branch: Use latest on branch

        Returns:
            CatalogEntry or None if not found
        """
        if snapshot_id is None and branch is None:
            raise ValueError("Must specify either snapshot_id or branch")

        if snapshot_id is not None:
            query = "SELECT * FROM metadata_entries WHERE path = ? AND snapshot_id = ?"
            params = (path, snapshot_id)
        else:
            query = "SELECT * FROM metadata_entries WHERE path = ? AND branch = ?"
            params = (path, branch)

        with self._get_connection() as conn:
            cursor = conn.execute(query, params)
            row = cursor.fetchone()

        if row is None:
            return None

        return self._row_to_entry(row)

    def list_attributes(
        self,
        snapshot_id: str | None = None,
        branch: str | None = None,
    ) -> dict[str, int]:
        """
        List all unique attribute keys and their occurrence counts.

        Useful for discovering what metadata is available.

        Returns:
            Dict mapping attribute key to count
        """
        entries = self.search(snapshot_id=snapshot_id, branch=branch)

        attr_counts: dict[str, int] = {}
        for entry in entries:
            for key in entry.attributes.keys():
                attr_counts[key] = attr_counts.get(key, 0) + 1

        return attr_counts

    def list_attribute_values(
        self,
        attr_key: str,
        snapshot_id: str | None = None,
        branch: str | None = None,
    ) -> list[Any]:
        """
        List all unique values for a specific attribute.

        Args:
            attr_key: Attribute key to inspect

        Returns:
            List of unique values
        """
        entries = self.search(
            snapshot_id=snapshot_id, branch=branch, has_attr=attr_key
        )

        values = set()
        for entry in entries:
            val = entry.attributes.get(attr_key)
            if val is not None:
                # Convert to tuple if list for hashability
                if isinstance(val, list):
                    val = tuple(val)
                values.add(val)

        return list(values)

    def _row_to_entry(self, row: sqlite3.Row) -> CatalogEntry:
        """Convert a database row to CatalogEntry."""
        shape = json.loads(row["shape"]) if row["shape"] else None
        chunks = json.loads(row["chunks"]) if row["chunks"] else None

        return CatalogEntry(
            path=row["path"],
            object_type=row["object_type"],
            snapshot_id=row["snapshot_id"],
            attributes=json.loads(row["attributes"]),
            shape=tuple(shape) if shape else None,
            dtype=row["dtype"],
            chunks=tuple(chunks) if chunks else None,
            indexed_at=datetime.fromisoformat(row["indexed_at"]),
        )

    # -------------------------------------------------------------------------
    # Maintenance
    # -------------------------------------------------------------------------

    def vacuum(self) -> None:
        """Compact the database file."""
        with self._get_connection() as conn:
            conn.execute("VACUUM")

    def get_stats(self) -> dict[str, Any]:
        """
        Get catalog statistics.

        Returns:
            Dict with entry counts, snapshot counts, etc.
        """
        with self._get_connection() as conn:
            total = conn.execute(
                "SELECT COUNT(*) FROM metadata_entries"
            ).fetchone()[0]

            arrays = conn.execute(
                "SELECT COUNT(*) FROM metadata_entries WHERE object_type = 'array'"
            ).fetchone()[0]

            groups = conn.execute(
                "SELECT COUNT(*) FROM metadata_entries WHERE object_type = 'group'"
            ).fetchone()[0]

            snapshots = conn.execute(
                "SELECT COUNT(DISTINCT snapshot_id) FROM metadata_entries"
            ).fetchone()[0]

            branches = conn.execute(
                "SELECT COUNT(DISTINCT branch) FROM metadata_entries WHERE branch IS NOT NULL"
            ).fetchone()[0]

        return {
            "total_entries": total,
            "array_count": arrays,
            "group_count": groups,
            "snapshot_count": snapshots,
            "branch_count": branches,
        }
