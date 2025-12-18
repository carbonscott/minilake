"""Client module - main entry point for minilake."""

from __future__ import annotations

from pathlib import Path

import icechunk

from .exceptions import (
    AuthenticationError,
    InvalidRepoPathError,
    NotLoggedInError,
    OrganizationExistsError,
    OrganizationNotFoundError,
    PermissionDeniedError,
    RepositoryExistsError,
    RepositoryNotFoundError,
)
from .organization import Organization
from .permissions import PermissionsManager
from .repository import Repository
from .storage import StorageConfig


class Client:
    """
    Main entry point for the minilake data lakehouse.

    Provides:
    - User authentication (login/logout)
    - Organization management
    - Repository management
    - Bootstrapping (first user creation)

    Example:
        client = Client(base_path="./my_lakehouse")

        # First-time setup: bootstrap creates admin user
        client.bootstrap("admin", "secret123")

        # Login
        client.login("admin", "secret123")

        # Create organization and repository
        org = client.create_org("research-team")
        repo = client.create_repo("research-team/climate-data")

        # Work with data
        session = repo.writable_session("main")
        # ... use zarr with session.store
        session.commit("Initial data")
    """

    def __init__(self, base_path: str | Path | None = None):
        """
        Initialize the client with local storage path.

        Args:
            base_path: Root directory for all lakehouse data.
                      Defaults to ~/.minilake
        """
        self._storage = StorageConfig(base_path)
        self._permissions = PermissionsManager(self._storage.permissions_path)
        self._current_user: str | None = None

    @property
    def base_path(self) -> Path:
        """Root directory for all lakehouse data."""
        return self._storage.base_path

    @property
    def current_user(self) -> str | None:
        """Currently authenticated user."""
        return self._current_user

    @property
    def is_authenticated(self) -> bool:
        """Whether a user is currently logged in."""
        return self._current_user is not None

    # -------------------------------------------------------------------------
    # Bootstrap / Setup
    # -------------------------------------------------------------------------

    def bootstrap(self, username: str, password: str) -> None:
        """
        Bootstrap the lakehouse with the first superadmin user.

        This should only be called once for initial setup.

        Args:
            username: Username for superadmin
            password: Password for superadmin

        Raises:
            RuntimeError: If users already exist
        """
        if self._permissions.list_users():
            raise RuntimeError(
                "Cannot bootstrap: users already exist. Use create_user() instead."
            )

        self._permissions.create_user(username, password, is_superadmin=True)

    def create_user(self, username: str, password: str) -> None:
        """
        Create a new user (requires superadmin).

        Args:
            username: New username
            password: Password

        Raises:
            NotLoggedInError: If not authenticated
            PermissionDeniedError: If not superadmin
        """
        self._require_auth()
        if not self._permissions.is_superadmin(self._current_user):
            raise PermissionDeniedError("Only superadmins can create users")

        self._permissions.create_user(username, password)

    def delete_user(self, username: str) -> None:
        """
        Delete a user (requires superadmin).

        Args:
            username: Username to delete

        Raises:
            NotLoggedInError: If not authenticated
            PermissionDeniedError: If not superadmin
        """
        self._require_auth()
        if not self._permissions.is_superadmin(self._current_user):
            raise PermissionDeniedError("Only superadmins can delete users")
        if username == self._current_user:
            raise ValueError("Cannot delete yourself")

        self._permissions.delete_user(username)

    # -------------------------------------------------------------------------
    # Authentication
    # -------------------------------------------------------------------------

    def login(self, username: str, password: str) -> bool:
        """
        Authenticate user and establish session.

        Args:
            username: Username
            password: Password

        Returns:
            True if login successful

        Raises:
            AuthenticationError: If credentials are invalid
        """
        if not self._permissions.authenticate(username, password):
            raise AuthenticationError("Invalid username or password")

        self._current_user = username
        return True

    def logout(self) -> None:
        """Clear authentication session."""
        self._current_user = None

    def _require_auth(self) -> None:
        """Raise if not authenticated."""
        if self._current_user is None:
            raise NotLoggedInError("Operation requires authentication. Call login() first.")

    # -------------------------------------------------------------------------
    # Organization Management
    # -------------------------------------------------------------------------

    def create_org(self, org_name: str) -> Organization:
        """
        Create a new organization.

        The creating user becomes the org admin.

        Args:
            org_name: Organization name

        Returns:
            Organization object

        Raises:
            NotLoggedInError: If not authenticated
            OrganizationExistsError: If org already exists
        """
        self._require_auth()

        if self._storage.org_exists(org_name):
            raise OrganizationExistsError(f"Organization '{org_name}' already exists")

        # Create storage
        self._storage.create_org_storage(org_name)

        # Make creator an admin
        self._permissions.set_org_role(self._current_user, org_name, "admin")

        # Return org object
        org = Organization(org_name, self._storage, self._permissions)
        org.set_current_user(self._current_user)
        return org

    def get_org(self, org_name: str) -> Organization:
        """
        Get an existing organization.

        Args:
            org_name: Organization name

        Returns:
            Organization object

        Raises:
            NotLoggedInError: If not authenticated
            OrganizationNotFoundError: If org doesn't exist
        """
        self._require_auth()

        if not self._storage.org_exists(org_name):
            raise OrganizationNotFoundError(f"Organization '{org_name}' not found")

        org = Organization(org_name, self._storage, self._permissions)
        org.set_current_user(self._current_user)
        return org

    def list_orgs(self) -> list[str]:
        """
        List all organizations the user has access to.

        Returns:
            List of organization names

        Raises:
            NotLoggedInError: If not authenticated
        """
        self._require_auth()

        all_orgs = self._storage.list_orgs()

        # Superadmins see all
        if self._permissions.is_superadmin(self._current_user):
            return all_orgs

        # Others only see orgs they belong to
        return [
            org for org in all_orgs
            if self._permissions.get_org_role(self._current_user, org) is not None
        ]

    def delete_org(self, org_name: str) -> None:
        """
        Delete an organization and all its repositories.

        Args:
            org_name: Organization name

        Raises:
            NotLoggedInError: If not authenticated
            PermissionDeniedError: If not org admin or superadmin
            OrganizationNotFoundError: If org doesn't exist
        """
        self._require_auth()

        if not self._storage.org_exists(org_name):
            raise OrganizationNotFoundError(f"Organization '{org_name}' not found")

        if not self._permissions.can_admin_org(self._current_user, org_name):
            raise PermissionDeniedError(
                f"User '{self._current_user}' cannot delete organization '{org_name}'"
            )

        # Delete storage
        self._storage.delete_org_storage(org_name)

        # Clean up permissions
        self._permissions.delete_org_permissions(org_name)

    # -------------------------------------------------------------------------
    # Repository Management (convenience methods)
    # -------------------------------------------------------------------------

    def _parse_repo_path(self, repo_path: str) -> tuple[str, str]:
        """Parse 'org/repo' format into (org_name, repo_name)."""
        parts = repo_path.split("/")
        if len(parts) != 2:
            raise InvalidRepoPathError(
                f"Invalid repo path: '{repo_path}'. Expected format: 'org_name/repo_name'"
            )
        return parts[0], parts[1]

    def create_repo(self, repo_path: str, description: str | None = None) -> Repository:
        """
        Create a new repository.

        Args:
            repo_path: Full path in format 'org_name/repo_name'
            description: Optional description

        Returns:
            Repository object

        Raises:
            NotLoggedInError: If not authenticated
            InvalidRepoPathError: If path format is invalid
            OrganizationNotFoundError: If org doesn't exist
            RepositoryExistsError: If repo already exists
        """
        self._require_auth()

        org_name, repo_name = self._parse_repo_path(repo_path)

        if not self._storage.org_exists(org_name):
            raise OrganizationNotFoundError(f"Organization '{org_name}' not found")

        org = self.get_org(org_name)
        return org.create_repo(repo_name, description)

    def get_repo(self, repo_path: str) -> Repository:
        """
        Get an existing repository.

        Args:
            repo_path: Full path in format 'org_name/repo_name'

        Returns:
            Repository object

        Raises:
            NotLoggedInError: If not authenticated
            InvalidRepoPathError: If path format is invalid
            RepositoryNotFoundError: If repo doesn't exist
        """
        self._require_auth()

        org_name, repo_name = self._parse_repo_path(repo_path)

        if not self._storage.org_exists(org_name):
            raise OrganizationNotFoundError(f"Organization '{org_name}' not found")

        org = self.get_org(org_name)
        return org.get_repo(repo_name)

    def get_or_create_repo(
        self, repo_path: str, description: str | None = None
    ) -> Repository:
        """
        Get an existing repo or create it if it doesn't exist.

        Args:
            repo_path: Full path in format 'org_name/repo_name'
            description: Optional description (for creation)

        Returns:
            Repository object
        """
        self._require_auth()

        org_name, repo_name = self._parse_repo_path(repo_path)

        if self._storage.repo_exists(org_name, repo_name):
            return self.get_repo(repo_path)
        else:
            return self.create_repo(repo_path, description)

    def list_repos(self, org_name: str) -> list[str]:
        """
        List all repositories in an organization.

        Args:
            org_name: Organization name

        Returns:
            List of repository names

        Raises:
            NotLoggedInError: If not authenticated
            OrganizationNotFoundError: If org doesn't exist
        """
        self._require_auth()

        if not self._storage.org_exists(org_name):
            raise OrganizationNotFoundError(f"Organization '{org_name}' not found")

        org = self.get_org(org_name)
        return org.list_repos()

    def delete_repo(self, repo_path: str) -> None:
        """
        Delete a repository.

        Args:
            repo_path: Full path in format 'org_name/repo_name'

        Raises:
            NotLoggedInError: If not authenticated
            PermissionDeniedError: If not org admin
            RepositoryNotFoundError: If repo doesn't exist
        """
        self._require_auth()

        org_name, repo_name = self._parse_repo_path(repo_path)

        if not self._storage.org_exists(org_name):
            raise OrganizationNotFoundError(f"Organization '{org_name}' not found")

        org = self.get_org(org_name)
        org.delete_repo(repo_name)
