"""Organization management for minilake."""

from __future__ import annotations

from typing import TYPE_CHECKING

import icechunk

from .catalog import CatalogManager
from .exceptions import (
    PermissionDeniedError,
    RepositoryExistsError,
    RepositoryNotFoundError,
)
from .repository import Repository

if TYPE_CHECKING:
    from .permissions import OrgRole, PermissionsManager
    from .storage import StorageConfig


class Organization:
    """
    Top-level container that owns repos and users.

    An organization:
    - Contains multiple repositories
    - Has users with roles (admin, writer, reader)
    - Manages repository lifecycle (create, delete)
    """

    def __init__(
        self,
        name: str,
        storage_config: StorageConfig,
        permissions_manager: PermissionsManager,
    ):
        """
        Initialize organization.

        Args:
            name: Organization name
            storage_config: Storage configuration
            permissions_manager: For access control
        """
        self._name = name
        self._storage = storage_config
        self._permissions = permissions_manager
        self._current_user: str | None = None

    @property
    def name(self) -> str:
        """Organization name."""
        return self._name

    def set_current_user(self, username: str | None) -> None:
        """Set the current user for permission checks."""
        self._current_user = username

    def _check_admin_permission(self) -> None:
        """Check if current user is org admin."""
        if self._current_user is None:
            raise PermissionDeniedError("Not authenticated")
        if not self._permissions.can_admin_org(self._current_user, self._name):
            raise PermissionDeniedError(
                f"User '{self._current_user}' is not an admin of '{self._name}'"
            )

    def _check_create_repo_permission(self) -> None:
        """Check if current user can create repos."""
        if self._current_user is None:
            raise PermissionDeniedError("Not authenticated")
        if not self._permissions.can_create_repo(self._current_user, self._name):
            raise PermissionDeniedError(
                f"User '{self._current_user}' cannot create repositories in '{self._name}'"
            )

    def _check_read_permission(self) -> None:
        """Check if current user has any access to this org."""
        if self._current_user is None:
            raise PermissionDeniedError("Not authenticated")
        # User must have some role in the org
        role = self._permissions.get_org_role(self._current_user, self._name)
        if role is None and not self._permissions.is_superadmin(self._current_user):
            raise PermissionDeniedError(
                f"User '{self._current_user}' does not have access to '{self._name}'"
            )

    # -------------------------------------------------------------------------
    # Repository Management
    # -------------------------------------------------------------------------

    def create_repo(self, repo_name: str, description: str | None = None) -> Repository:
        """
        Create a new repository in this organization.

        Args:
            repo_name: Repository name
            description: Optional description

        Returns:
            Repository object

        Raises:
            PermissionDeniedError: If user can't create repos
            RepositoryExistsError: If repo already exists
        """
        self._check_create_repo_permission()

        if self._storage.repo_exists(self._name, repo_name):
            raise RepositoryExistsError(
                f"Repository '{self._name}/{repo_name}' already exists"
            )

        # Create Icechunk repository
        storage = self._storage.get_repo_storage(self._name, repo_name)
        icechunk_repo = icechunk.Repository.create(storage)

        # Create catalog for metadata queries
        catalog_path = self._storage.get_catalog_path(self._name, repo_name)
        catalog = CatalogManager(catalog_path)

        # Wrap in our Repository class
        repo = Repository(
            name=repo_name,
            icechunk_repo=icechunk_repo,
            permissions_manager=self._permissions,
            org_name=self._name,
            catalog=catalog,
        )
        repo.set_current_user(self._current_user)

        return repo

    def get_repo(self, repo_name: str) -> Repository:
        """
        Get a repository by name.

        Args:
            repo_name: Repository name

        Returns:
            Repository object

        Raises:
            RepositoryNotFoundError: If repo doesn't exist
        """
        self._check_read_permission()

        if not self._storage.repo_exists(self._name, repo_name):
            raise RepositoryNotFoundError(
                f"Repository '{self._name}/{repo_name}' not found"
            )

        # Open existing Icechunk repository
        storage = self._storage.get_repo_storage(self._name, repo_name)
        icechunk_repo = icechunk.Repository.open(storage)

        # Open catalog for metadata queries
        catalog_path = self._storage.get_catalog_path(self._name, repo_name)
        catalog = CatalogManager(catalog_path)

        # Wrap in our Repository class
        repo = Repository(
            name=repo_name,
            icechunk_repo=icechunk_repo,
            permissions_manager=self._permissions,
            org_name=self._name,
            catalog=catalog,
        )
        repo.set_current_user(self._current_user)

        return repo

    def list_repos(self) -> list[str]:
        """
        List all repository names in this organization.

        Returns:
            List of repository names

        Raises:
            PermissionDeniedError: If user lacks access
        """
        self._check_read_permission()
        return self._storage.list_repos(self._name)

    def delete_repo(self, repo_name: str) -> None:
        """
        Delete a repository.

        Args:
            repo_name: Repository name

        Raises:
            PermissionDeniedError: If user isn't admin
            RepositoryNotFoundError: If repo doesn't exist
        """
        self._check_admin_permission()

        if not self._storage.repo_exists(self._name, repo_name):
            raise RepositoryNotFoundError(
                f"Repository '{self._name}/{repo_name}' not found"
            )

        # Delete storage
        self._storage.delete_repo_storage(self._name, repo_name)

        # Clean up permissions
        repo_path = f"{self._name}/{repo_name}"
        self._permissions.delete_repo_permissions(repo_path)

    # -------------------------------------------------------------------------
    # User Management
    # -------------------------------------------------------------------------

    def add_user(self, username: str, role: OrgRole = "reader") -> None:
        """
        Add a user to the organization with specified role.

        Args:
            username: User to add
            role: Role to assign ('admin', 'writer', 'reader')

        Raises:
            PermissionDeniedError: If current user isn't admin
        """
        self._check_admin_permission()
        self._permissions.set_org_role(username, self._name, role)

    def remove_user(self, username: str) -> None:
        """
        Remove a user from the organization.

        Args:
            username: User to remove

        Raises:
            PermissionDeniedError: If current user isn't admin
        """
        self._check_admin_permission()
        self._permissions.remove_org_role(username, self._name)

    def list_users(self) -> dict[str, OrgRole]:
        """
        List all users and their roles.

        Returns:
            Dict mapping usernames to roles

        Raises:
            PermissionDeniedError: If user lacks access
        """
        self._check_read_permission()
        return self._permissions.list_org_users(self._name)

    def set_user_role(self, username: str, role: OrgRole) -> None:
        """
        Update a user's role.

        Args:
            username: User to update
            role: New role

        Raises:
            PermissionDeniedError: If current user isn't admin
        """
        self._check_admin_permission()
        self._permissions.set_org_role(username, self._name, role)

    def get_user_role(self, username: str) -> OrgRole | None:
        """
        Get a user's role in this organization.

        Args:
            username: User to check

        Returns:
            Role or None if user isn't in org
        """
        return self._permissions.get_org_role(username, self._name)
