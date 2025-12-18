"""Tests for Repository class and version control functionality."""

import numpy as np
import pytest
import zarr


class TestBasicIO:
    """Tests for basic read/write operations."""

    def test_write_and_read_array(self, org_with_repo):
        """Write array data and read it back."""
        client, _, repo = org_with_repo

        # Write data
        session = repo.writable_session("main")
        root = zarr.group(session.store)
        arr = root.create("test_array", shape=(10, 10), dtype="float32", chunks=(5, 5))
        arr[:] = np.arange(100).reshape(10, 10)
        session.commit("Add test array")

        # Read data back
        session = repo.readonly_session(branch="main")
        root = zarr.open_group(session.store, mode="r")
        loaded = root["test_array"][:]
        assert loaded.shape == (10, 10)
        assert np.allclose(loaded, np.arange(100).reshape(10, 10))

    def test_create_nested_groups(self, org_with_repo):
        """Create nested group structure."""
        client, _, repo = org_with_repo

        session = repo.writable_session("main")
        root = zarr.group(session.store)

        # Create nested structure
        obs = root.create_group("observations")
        temp = obs.create("temperature", shape=(365,), dtype="float32")
        temp[:] = np.random.randn(365) * 10 + 20

        precip = obs.create_group("precipitation")
        daily = precip.create("daily", shape=(365,), dtype="float32")
        daily[:] = np.random.exponential(5, 365)

        session.commit("Add observation data")

        # Verify structure
        session = repo.readonly_session(branch="main")
        root = zarr.open_group(session.store, mode="r")
        assert "observations" in root
        assert "temperature" in root["observations"]
        assert "precipitation" in root["observations"]
        assert "daily" in root["observations/precipitation"]

    def test_transaction_context_manager(self, org_with_repo):
        """Transaction should auto-commit on success."""
        client, _, repo = org_with_repo

        with repo.transaction("main", "Add data via transaction") as store:
            root = zarr.group(store)
            arr = root.create("transacted", shape=(5,), dtype="int32")
            arr[:] = [1, 2, 3, 4, 5]

        # Verify data was committed
        session = repo.readonly_session(branch="main")
        root = zarr.open_group(session.store, mode="r")
        assert "transacted" in root
        assert list(root["transacted"][:]) == [1, 2, 3, 4, 5]


class TestVersionControl:
    """Tests for branching, tagging, and history."""

    def test_create_and_list_branches(self, org_with_repo):
        """Create branches and list them."""
        client, _, repo = org_with_repo

        # Initial commit
        session = repo.writable_session("main")
        root = zarr.group(session.store)
        root.create("data", shape=(10,), dtype="int32")
        snapshot_id = session.commit("Initial")

        # Create branches
        repo.create_branch("dev", snapshot_id)
        repo.create_branch("feature", snapshot_id)

        branches = repo.list_branches()
        assert "main" in branches
        assert "dev" in branches
        assert "feature" in branches

    def test_branch_isolation(self, org_with_repo):
        """Changes on one branch shouldn't affect another."""
        client, _, repo = org_with_repo

        # Setup main branch
        session = repo.writable_session("main")
        root = zarr.group(session.store)
        arr = root.create("shared", shape=(5,), dtype="int32")
        arr[:] = [1, 2, 3, 4, 5]
        main_snapshot = session.commit("Initial data")

        # Create dev branch
        repo.create_branch("dev", main_snapshot)

        # Modify on dev branch
        session = repo.writable_session("dev")
        root = zarr.open_group(session.store)
        root["shared"][:] = [10, 20, 30, 40, 50]
        session.commit("Modify on dev")

        # Main should be unchanged
        session = repo.readonly_session(branch="main")
        root = zarr.open_group(session.store, mode="r")
        assert list(root["shared"][:]) == [1, 2, 3, 4, 5]

        # Dev should have new values
        session = repo.readonly_session(branch="dev")
        root = zarr.open_group(session.store, mode="r")
        assert list(root["shared"][:]) == [10, 20, 30, 40, 50]

    def test_create_and_lookup_tag(self, org_with_repo):
        """Create a tag and look it up."""
        client, _, repo = org_with_repo

        # Create commit
        session = repo.writable_session("main")
        root = zarr.group(session.store)
        root.create("versioned", shape=(1,), dtype="int32")
        snapshot_id = session.commit("Release candidate")

        # Tag it
        repo.create_tag("v1.0.0", snapshot_id)

        # Verify tag
        tags = repo.list_tags()
        assert "v1.0.0" in tags

        tag_snapshot = repo.lookup_tag("v1.0.0")
        assert tag_snapshot == snapshot_id

    def test_read_from_tag(self, org_with_repo):
        """Read data from a tagged snapshot."""
        client, _, repo = org_with_repo

        # Create v1 data
        session = repo.writable_session("main")
        root = zarr.group(session.store)
        arr = root.create("version_data", shape=(1,), dtype="int32")
        arr[:] = [1]
        v1_snapshot = session.commit("Version 1")
        repo.create_tag("v1", v1_snapshot)

        # Create v2 data
        session = repo.writable_session("main")
        root = zarr.open_group(session.store)
        root["version_data"][:] = [2]
        session.commit("Version 2")

        # Read from v1 tag
        session = repo.readonly_session(tag="v1")
        root = zarr.open_group(session.store, mode="r")
        assert root["version_data"][:][0] == 1

        # Read from main (v2)
        session = repo.readonly_session(branch="main")
        root = zarr.open_group(session.store, mode="r")
        assert root["version_data"][:][0] == 2

    def test_ancestry(self, org_with_repo):
        """Test commit history traversal."""
        client, _, repo = org_with_repo

        # Create commits
        messages = ["First", "Second", "Third"]
        for msg in messages:
            session = repo.writable_session("main")
            root = zarr.open_group(session.store)
            if msg == "First":
                root = zarr.group(session.store)
                root.create("counter", shape=(1,), dtype="int32")
            root["counter"][:] = [messages.index(msg)]
            session.commit(msg)

        # Check ancestry
        history = list(repo.ancestry(branch="main"))
        assert len(history) >= 3

        # Most recent first
        history_messages = [s.message for s in history]
        assert history_messages[0] == "Third"


class TestMetadata:
    """Tests for array and group metadata."""

    def test_array_attributes(self, org_with_repo):
        """Set and read array attributes."""
        client, _, repo = org_with_repo

        session = repo.writable_session("main")
        root = zarr.group(session.store)
        arr = root.create("annotated", shape=(10,), dtype="float32")
        arr.attrs["units"] = "celsius"
        arr.attrs["source"] = "weather-station-1"
        session.commit("Add annotated array")

        # Read back
        session = repo.readonly_session(branch="main")
        root = zarr.open_group(session.store, mode="r")
        assert root["annotated"].attrs["units"] == "celsius"
        assert root["annotated"].attrs["source"] == "weather-station-1"

    def test_group_attributes(self, org_with_repo):
        """Set and read group attributes."""
        client, _, repo = org_with_repo

        session = repo.writable_session("main")
        root = zarr.group(session.store)
        root.attrs["description"] = "Climate data collection"
        root.attrs["version"] = "1.0"
        session.commit("Add root attributes")

        # Read back
        session = repo.readonly_session(branch="main")
        root = zarr.open_group(session.store, mode="r")
        assert root.attrs["description"] == "Climate data collection"
        assert root.attrs["version"] == "1.0"
