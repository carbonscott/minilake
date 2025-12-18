"""
minilake - A minimal data lakehouse learning prototype.

Inspired by Earthmover/Arraylake, built on Zarr + Icechunk.

Example:
    import minilake
    import zarr
    import numpy as np

    # Initialize client
    client = minilake.Client(base_path="./my_lakehouse")

    # First-time setup: create admin user
    client.bootstrap("admin", "secret123")

    # Login
    client.login("admin", "secret123")

    # Create organization and repository
    org = client.create_org("research-team")
    repo = client.create_repo("research-team/climate-data")

    # Write data with versioning
    session = repo.writable_session("main")
    root = zarr.group(session.store)
    temp = root.create("temperature", shape=(365, 24), dtype='float32', chunks=(30, 24))
    temp[:] = np.random.randn(365, 24) * 10 + 15
    snapshot_id = session.commit("Initial data")

    # Create branch for experiments
    repo.create_branch("experiment", snapshot_id)

    # Use transaction context manager
    with repo.transaction("experiment", "Add precipitation") as store:
        root = zarr.open_group(store)
        precip = root.create("precipitation", shape=(365, 24), dtype='float32')
        precip[:] = np.random.exponential(5, (365, 24))

    # Read from different branches
    main_session = repo.readonly_session(branch="main")
    exp_session = repo.readonly_session(branch="experiment")

    # Tag a release
    repo.create_tag("v1.0.0", repo.lookup_branch("main"))
"""

from .catalog import CatalogEntry, CatalogManager
from .client import Client
from .exceptions import (
    AuthenticationError,
    CatalogError,
    CatalogNotFoundError,
    InvalidRepoPathError,
    MinilakeError,
    NotLoggedInError,
    OrganizationExistsError,
    OrganizationNotFoundError,
    PermissionDeniedError,
    RepositoryExistsError,
    RepositoryNotFoundError,
    UserExistsError,
    UserNotFoundError,
)
from .organization import Organization
from .repository import Repository, SnapshotInfo

__version__ = "0.1.0"

__all__ = [
    # Main classes
    "Client",
    "Organization",
    "Repository",
    "SnapshotInfo",
    # Catalog
    "CatalogManager",
    "CatalogEntry",
    # Exceptions
    "MinilakeError",
    "AuthenticationError",
    "PermissionDeniedError",
    "OrganizationNotFoundError",
    "OrganizationExistsError",
    "RepositoryNotFoundError",
    "RepositoryExistsError",
    "UserNotFoundError",
    "UserExistsError",
    "InvalidRepoPathError",
    "NotLoggedInError",
    "CatalogError",
    "CatalogNotFoundError",
]
