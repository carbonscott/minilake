"""Tests for metadata catalog functionality."""

import numpy as np
import pytest
import zarr


class TestCatalogAutoIndex:
    """Tests for automatic catalog indexing on commit."""

    def test_catalog_exists_on_new_repo(self, org_with_repo):
        """New repos should have a catalog."""
        client, _, repo = org_with_repo
        assert repo.catalog is not None

    def test_transaction_indexes_metadata(self, org_with_repo):
        """Transaction should auto-index metadata after commit."""
        client, _, repo = org_with_repo

        with repo.transaction("main", "Add data") as store:
            root = zarr.group(store)
            arr = root.create("temperature", shape=(10,), dtype="float32")
            arr.attrs["units"] = "celsius"
            arr.attrs["source"] = "station-1"

        # Check catalog was populated
        entries = repo.catalog.search(branch="main")
        assert len(entries) >= 2  # root group + temperature array

        # Find the temperature array
        temp_entry = repo.catalog.get_entry("/temperature", branch="main")
        assert temp_entry is not None
        assert temp_entry.object_type == "array"
        assert temp_entry.attributes["units"] == "celsius"
        assert temp_entry.attributes["source"] == "station-1"
        assert temp_entry.shape == (10,)
        assert temp_entry.dtype == "float32"


class TestCatalogSearch:
    """Tests for catalog search functionality."""

    def test_search_by_attribute_filter(self, org_with_repo):
        """Search should filter by attribute values."""
        client, _, repo = org_with_repo

        with repo.transaction("main", "Add multiple arrays") as store:
            root = zarr.group(store)

            temp = root.create("temperature", shape=(10,), dtype="float32")
            temp.attrs["units"] = "celsius"

            humidity = root.create("humidity", shape=(10,), dtype="float32")
            humidity.attrs["units"] = "percent"

            pressure = root.create("pressure", shape=(10,), dtype="float32")
            pressure.attrs["units"] = "hPa"

        # Search for celsius arrays
        results = repo.catalog.search(
            branch="main", filters={"units": "celsius"}
        )
        assert len(results) == 1
        assert results[0].path == "/temperature"

    def test_search_by_has_attr(self, org_with_repo):
        """Search should filter by attribute presence."""
        client, _, repo = org_with_repo

        with repo.transaction("main", "Add arrays") as store:
            root = zarr.group(store)

            arr1 = root.create("with_source", shape=(5,), dtype="int32")
            arr1.attrs["source"] = "sensor-1"

            arr2 = root.create("without_source", shape=(5,), dtype="int32")
            arr2.attrs["description"] = "no source"

        results = repo.catalog.search(branch="main", has_attr="source")
        assert len(results) == 1
        assert results[0].path == "/with_source"

    def test_search_by_object_type(self, org_with_repo):
        """Search should filter by object type."""
        client, _, repo = org_with_repo

        with repo.transaction("main", "Add nested structure") as store:
            root = zarr.group(store)
            obs = root.create_group("observations")
            obs.create("data", shape=(10,), dtype="float32")

        arrays = repo.catalog.search(branch="main", object_type="array")
        groups = repo.catalog.search(branch="main", object_type="group")

        assert all(e.object_type == "array" for e in arrays)
        assert all(e.object_type == "group" for e in groups)

    def test_search_by_path_prefix(self, org_with_repo):
        """Search should filter by path prefix."""
        client, _, repo = org_with_repo

        with repo.transaction("main", "Add nested arrays") as store:
            root = zarr.group(store)

            obs = root.create_group("observations")
            obs.create("temp", shape=(10,), dtype="float32")
            obs.create("humidity", shape=(10,), dtype="float32")

            models = root.create_group("models")
            models.create("prediction", shape=(10,), dtype="float32")

        obs_entries = repo.catalog.search(
            branch="main", path_prefix="/observations"
        )
        paths = [e.path for e in obs_entries]
        assert "/observations" in paths
        assert "/observations/temp" in paths
        assert "/observations/humidity" in paths
        assert "/models/prediction" not in paths


class TestCatalogListMethods:
    """Tests for catalog discovery methods."""

    def test_list_attributes(self, org_with_repo):
        """list_attributes should return attribute counts."""
        client, _, repo = org_with_repo

        with repo.transaction("main", "Add arrays with attrs") as store:
            root = zarr.group(store)

            for i in range(3):
                arr = root.create(f"arr{i}", shape=(5,), dtype="float32")
                arr.attrs["units"] = "meters"

            arr = root.create("special", shape=(5,), dtype="float32")
            arr.attrs["units"] = "meters"
            arr.attrs["quality"] = "verified"

        attrs = repo.catalog.list_attributes(branch="main")
        assert attrs["units"] == 4  # 4 arrays have units
        assert attrs["quality"] == 1  # 1 array has quality

    def test_list_attribute_values(self, org_with_repo):
        """list_attribute_values should return unique values."""
        client, _, repo = org_with_repo

        with repo.transaction("main", "Add arrays") as store:
            root = zarr.group(store)

            arr1 = root.create("temp", shape=(5,), dtype="float32")
            arr1.attrs["units"] = "celsius"

            arr2 = root.create("humidity", shape=(5,), dtype="float32")
            arr2.attrs["units"] = "percent"

            arr3 = root.create("temp2", shape=(5,), dtype="float32")
            arr3.attrs["units"] = "celsius"  # duplicate

        values = repo.catalog.list_attribute_values("units", branch="main")
        assert set(values) == {"celsius", "percent"}


class TestCatalogVersioning:
    """Tests for version-aware catalog queries."""

    def test_branch_isolation(self, org_with_repo):
        """Catalog entries should be branch-specific."""
        client, _, repo = org_with_repo

        # Add data on main
        with repo.transaction("main", "Main data") as store:
            root = zarr.group(store)
            arr = root.create("main_array", shape=(5,), dtype="float32")
            arr.attrs["branch"] = "main"

        # Create dev branch and add different data
        main_snapshot = repo.lookup_branch("main")
        repo.create_branch("dev", main_snapshot)

        with repo.transaction("dev", "Dev data") as store:
            root = zarr.open_group(store)
            arr = root.create("dev_array", shape=(5,), dtype="float32")
            arr.attrs["branch"] = "dev"

        # Query main branch
        main_entries = repo.catalog.search(branch="main")
        main_paths = [e.path for e in main_entries]
        assert "/main_array" in main_paths

        # Query dev branch
        dev_entries = repo.catalog.search(branch="dev")
        dev_paths = [e.path for e in dev_entries]
        assert "/dev_array" in dev_paths


class TestCatalogRebuild:
    """Tests for catalog rebuild functionality."""

    def test_rebuild_catalog(self, org_with_repo):
        """rebuild_catalog should re-index all branches."""
        client, _, repo = org_with_repo

        # Add some data
        with repo.transaction("main", "Add data") as store:
            root = zarr.group(store)
            root.create("array1", shape=(10,), dtype="float32")

        # Rebuild catalog
        results = repo.rebuild_catalog()

        assert "main" in results
        assert results["main"] >= 2  # root + array1


class TestCatalogStats:
    """Tests for catalog statistics."""

    def test_get_stats(self, org_with_repo):
        """get_stats should return catalog statistics."""
        client, _, repo = org_with_repo

        with repo.transaction("main", "Add data") as store:
            root = zarr.group(store)
            root.create("arr1", shape=(5,), dtype="float32")
            root.create("arr2", shape=(5,), dtype="float32")
            grp = root.create_group("subgroup")
            grp.create("arr3", shape=(5,), dtype="float32")

        stats = repo.catalog.get_stats()
        assert stats["total_entries"] >= 5  # root, arr1, arr2, subgroup, arr3
        assert stats["array_count"] >= 3
        assert stats["group_count"] >= 2


class TestGenericIndexEntry:
    """Tests for generic index_entry() method."""

    def test_index_entry_without_zarr_object(self, org_with_repo):
        """index_entry should accept metadata from any source."""
        client, _, repo = org_with_repo

        # Index without a Zarr object - just raw metadata
        repo.catalog.index_entry(
            path="/external/sensor_data",
            object_type="array",
            snapshot_id="external-v1",
            attributes={"source": "external_system", "format": "raw", "sensor_id": 42},
            shape=(1000, 256),
            dtype="float32",
            branch="main",
        )

        # Query should find it
        entry = repo.catalog.get_entry("/external/sensor_data", branch="main")
        assert entry is not None
        assert entry.object_type == "array"
        assert entry.attributes["source"] == "external_system"
        assert entry.attributes["sensor_id"] == 42
        assert entry.shape == (1000, 256)
        assert entry.dtype == "float32"

    def test_index_entry_group(self, org_with_repo):
        """index_entry should work for groups too."""
        client, _, repo = org_with_repo

        repo.catalog.index_entry(
            path="/external/images",
            object_type="group",
            snapshot_id="external-v1",
            attributes={"description": "Image collection", "count": 500},
            branch="main",
        )

        entry = repo.catalog.get_entry("/external/images", branch="main")
        assert entry is not None
        assert entry.object_type == "group"
        assert entry.attributes["description"] == "Image collection"
        assert entry.shape is None  # Groups don't have shape

    def test_index_entry_searchable(self, org_with_repo):
        """Entries from index_entry should be searchable."""
        client, _, repo = org_with_repo

        # Index multiple entries with different attributes
        repo.catalog.index_entry(
            path="/data/dogs",
            object_type="array",
            snapshot_id="v1",
            attributes={"label": "dog", "count": 100},
            shape=(100, 256, 256),
            dtype="uint8",
            branch="main",
        )
        repo.catalog.index_entry(
            path="/data/cats",
            object_type="array",
            snapshot_id="v1",
            attributes={"label": "cat", "count": 50},
            shape=(50, 256, 256),
            dtype="uint8",
            branch="main",
        )

        # Search by attribute filter
        dogs = repo.catalog.search(branch="main", filters={"label": "dog"})
        assert len(dogs) == 1
        assert dogs[0].path == "/data/dogs"

        # Search all arrays
        all_arrays = repo.catalog.search(branch="main", object_type="array")
        paths = [e.path for e in all_arrays]
        assert "/data/dogs" in paths
        assert "/data/cats" in paths
