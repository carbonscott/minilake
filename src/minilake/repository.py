"""Repository wrapper around Icechunk for version-controlled data storage."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

import icechunk

from .exceptions import CatalogError, PermissionDeniedError

if TYPE_CHECKING:
    from .catalog import CatalogManager
    from .permissions import PermissionsManager


@dataclass
class SnapshotInfo:
    """Information about a snapshot/commit."""

    id: str
    message: str
    written_at: datetime
    parent_id: str | None = None


class Repository:
    """
    Version-controlled data container wrapping Icechunk.

    Provides:
    - Session management (writable/readonly)
    - Branch and tag operations
    - History navigation
    - Permission checking

    The repository follows the Arraylake model where data is stored using
    Zarr format and versioned with Icechunk.
    """

    def __init__(
        self,
        name: str,
        icechunk_repo: icechunk.Repository,
        permissions_manager: PermissionsManager,
        org_name: str,
        catalog: CatalogManager | None = None,
    ):
        """
        Initialize repository wrapper.

        Args:
            name: Repository name
            icechunk_repo: Underlying Icechunk repository
            permissions_manager: For access control checks
            org_name: Parent organization name
            catalog: Optional metadata catalog for querying
        """
        self._name = name
        self._repo = icechunk_repo
        self._permissions = permissions_manager
        self._org_name = org_name
        self._catalog = catalog
        self._current_user: str | None = None

    @property
    def name(self) -> str:
        """Repository name."""
        return self._name

    @property
    def org_name(self) -> str:
        """Parent organization name."""
        return self._org_name

    @property
    def full_path(self) -> str:
        """Return 'org_name/repo_name' format."""
        return f"{self._org_name}/{self._name}"

    @property
    def catalog(self) -> CatalogManager | None:
        """Access the metadata catalog for querying."""
        return self._catalog

    def set_current_user(self, username: str | None) -> None:
        """Set the current user for permission checks."""
        self._current_user = username

    def _check_read_permission(self) -> None:
        """Check if current user can read from this repository."""
        if self._current_user is None:
            raise PermissionDeniedError("Not authenticated")
        if not self._permissions.can_read(self._current_user, self.full_path):
            raise PermissionDeniedError(
                f"User '{self._current_user}' does not have read access to '{self.full_path}'"
            )

    def _check_write_permission(self) -> None:
        """Check if current user can write to this repository."""
        if self._current_user is None:
            raise PermissionDeniedError("Not authenticated")
        if not self._permissions.can_write(self._current_user, self.full_path):
            raise PermissionDeniedError(
                f"User '{self._current_user}' does not have write access to '{self.full_path}'"
            )

    # -------------------------------------------------------------------------
    # Session Management
    # -------------------------------------------------------------------------

    def writable_session(self, branch: str = "main") -> icechunk.Session:
        """
        Create a writable session on a branch.

        Args:
            branch: Branch name (default: 'main')

        Returns:
            Icechunk Session object with write capabilities

        Raises:
            PermissionDeniedError: If user lacks write permission
        """
        self._check_write_permission()
        return self._repo.writable_session(branch)

    def readonly_session(
        self,
        branch: str | None = None,
        snapshot_id: str | None = None,
        tag: str | None = None,
    ) -> icechunk.Session:
        """
        Create a read-only session.

        Must specify exactly one of: branch, snapshot_id, or tag.
        Defaults to 'main' branch if nothing specified.

        Args:
            branch: Branch name to read from
            snapshot_id: Specific snapshot ID to read from
            tag: Tag name to read from

        Returns:
            Icechunk Session object (read-only)

        Raises:
            PermissionDeniedError: If user lacks read permission
            ValueError: If multiple or no sources specified
        """
        self._check_read_permission()

        specified = sum(x is not None for x in [branch, snapshot_id, tag])

        if specified == 0:
            branch = "main"
        elif specified > 1:
            raise ValueError("Specify only one of: branch, snapshot_id, or tag")

        if branch is not None:
            return self._repo.readonly_session(branch=branch)
        elif snapshot_id is not None:
            return self._repo.readonly_session(snapshot=snapshot_id)
        else:
            return self._repo.readonly_session(tag=tag)

    @contextmanager
    def transaction(self, branch: str = "main", message: str | None = None):
        """
        Context manager for write transaction.

        Automatically commits on successful exit with the provided message.
        Rolls back (discards changes) on exception.
        If a catalog is configured, metadata is auto-indexed after commit.

        Args:
            branch: Branch to write to
            message: Commit message

        Yields:
            Zarr store for the session

        Example:
            with repo.transaction("main", "Add data") as store:
                root = zarr.group(store)
                root.create("array", data=np.zeros(100))
        """
        self._check_write_permission()
        session = self._repo.writable_session(branch)

        try:
            yield session.store
            commit_msg = message or "Transaction commit"
            snapshot_id = session.commit(commit_msg)

            # Auto-index metadata after successful commit
            # Use a new readonly session since the writable session is consumed
            if self._catalog is not None:
                readonly_session = self._repo.readonly_session(snapshot_id=snapshot_id)
                self._catalog.index_session(readonly_session.store, snapshot_id, branch)
        except Exception:
            # Changes are discarded when session goes out of scope
            raise

    # -------------------------------------------------------------------------
    # Branch Management
    # -------------------------------------------------------------------------

    def create_branch(self, branch_name: str, snapshot_id: str | None = None) -> None:
        """
        Create a new branch, optionally from a specific snapshot.

        Args:
            branch_name: Name for the new branch
            snapshot_id: Snapshot ID to branch from (defaults to main branch tip)

        Raises:
            PermissionDeniedError: If user lacks write permission
        """
        self._check_write_permission()

        if snapshot_id is None:
            snapshot_id = self._repo.lookup_branch("main")

        self._repo.create_branch(branch_name, snapshot_id)

    def delete_branch(self, branch_name: str) -> None:
        """
        Delete a branch.

        Args:
            branch_name: Branch to delete

        Raises:
            PermissionDeniedError: If user lacks write permission
        """
        self._check_write_permission()
        self._repo.delete_branch(branch_name)

    def list_branches(self) -> set[str]:
        """
        List all branch names.

        Returns:
            Set of branch names

        Raises:
            PermissionDeniedError: If user lacks read permission
        """
        self._check_read_permission()
        return self._repo.list_branches()

    def lookup_branch(self, branch_name: str) -> str:
        """
        Get the snapshot ID at the tip of a branch.

        Args:
            branch_name: Branch name

        Returns:
            Snapshot ID

        Raises:
            PermissionDeniedError: If user lacks read permission
        """
        self._check_read_permission()
        return self._repo.lookup_branch(branch_name)

    def reset_branch(self, branch_name: str, snapshot_id: str) -> None:
        """
        Reset a branch to point to a different snapshot.

        Args:
            branch_name: Branch to reset
            snapshot_id: Snapshot ID to reset to

        Raises:
            PermissionDeniedError: If user lacks write permission
        """
        self._check_write_permission()
        self._repo.reset_branch(branch_name, snapshot_id)

    # -------------------------------------------------------------------------
    # Tag Management
    # -------------------------------------------------------------------------

    def create_tag(self, tag_name: str, snapshot_id: str) -> None:
        """
        Create an immutable tag pointing to a snapshot.

        Args:
            tag_name: Name for the tag
            snapshot_id: Snapshot ID to tag

        Raises:
            PermissionDeniedError: If user lacks write permission
        """
        self._check_write_permission()
        self._repo.create_tag(tag_name, snapshot_id)

    def delete_tag(self, tag_name: str) -> None:
        """
        Delete a tag.

        Args:
            tag_name: Tag to delete

        Raises:
            PermissionDeniedError: If user lacks write permission
        """
        self._check_write_permission()
        self._repo.delete_tag(tag_name)

    def list_tags(self) -> set[str]:
        """
        List all tag names.

        Returns:
            Set of tag names

        Raises:
            PermissionDeniedError: If user lacks read permission
        """
        self._check_read_permission()
        return self._repo.list_tags()

    def lookup_tag(self, tag_name: str) -> str:
        """
        Get the snapshot ID for a tag.

        Args:
            tag_name: Tag name

        Returns:
            Snapshot ID

        Raises:
            PermissionDeniedError: If user lacks read permission
        """
        self._check_read_permission()
        return self._repo.lookup_tag(tag_name)

    # -------------------------------------------------------------------------
    # History Navigation
    # -------------------------------------------------------------------------

    def ancestry(
        self, branch: str | None = None, snapshot_id: str | None = None
    ) -> Iterator[SnapshotInfo]:
        """
        Iterate through commit history.

        Args:
            branch: Branch to get history for (defaults to 'main')
            snapshot_id: Start from specific snapshot

        Yields:
            SnapshotInfo objects for each commit

        Raises:
            PermissionDeniedError: If user lacks read permission
        """
        self._check_read_permission()

        # Use keyword arguments for icechunk ancestry
        if snapshot_id is not None:
            ancestry_iter = self._repo.ancestry(snapshot_id=snapshot_id)
        elif branch is not None:
            ancestry_iter = self._repo.ancestry(branch=branch)
        else:
            ancestry_iter = self._repo.ancestry(branch="main")

        for snap in ancestry_iter:
            yield SnapshotInfo(
                id=snap.id,
                message=snap.message,
                written_at=snap.written_at,
                parent_id=getattr(snap, "parent_id", None),
            )

    # -------------------------------------------------------------------------
    # Permission Management (repo-level)
    # -------------------------------------------------------------------------

    def grant_access(self, username: str, permission: str) -> None:
        """
        Grant read or write access to a user.

        Args:
            username: User to grant access to
            permission: 'read' or 'write'

        Raises:
            PermissionDeniedError: If current user isn't org admin
        """
        if self._current_user is None:
            raise PermissionDeniedError("Not authenticated")
        if not self._permissions.can_admin_org(self._current_user, self._org_name):
            raise PermissionDeniedError("Only org admins can manage repository permissions")

        self._permissions.set_repo_permission(username, self.full_path, permission)

    def revoke_access(self, username: str) -> None:
        """
        Revoke a user's access.

        Args:
            username: User to revoke access from

        Raises:
            PermissionDeniedError: If current user isn't org admin
        """
        if self._current_user is None:
            raise PermissionDeniedError("Not authenticated")
        if not self._permissions.can_admin_org(self._current_user, self._org_name):
            raise PermissionDeniedError("Only org admins can manage repository permissions")

        self._permissions.remove_repo_permission(username, self.full_path)

    def list_permissions(self) -> dict[str, str]:
        """
        List all users and their permissions for this repo.

        Returns:
            Dict mapping usernames to permissions

        Raises:
            PermissionDeniedError: If user lacks read permission
        """
        self._check_read_permission()
        return self._permissions.list_repo_permissions(self.full_path)

    # -------------------------------------------------------------------------
    # Catalog Management
    # -------------------------------------------------------------------------

    def rebuild_catalog(self, branches: list[str] | None = None) -> dict[str, int]:
        """
        Rebuild the catalog by indexing all branches.

        Useful for:
        - Initial setup on existing repositories
        - Recovery after catalog corruption
        - Re-indexing after schema changes

        Args:
            branches: Specific branches to index (default: all branches)

        Returns:
            Dict mapping branch name to number of entries indexed

        Raises:
            CatalogError: If repository does not have a catalog
            PermissionDeniedError: If user lacks read permission
        """
        self._check_read_permission()

        if self._catalog is None:
            raise CatalogError("Repository does not have a catalog")

        results = {}
        branches_to_index = branches or list(self.list_branches())

        for branch in branches_to_index:
            snapshot_id = self.lookup_branch(branch)
            session = self._repo.readonly_session(branch=branch)
            count = self._catalog.index_session(session.store, snapshot_id, branch)
            results[branch] = count

        return results
