"""Storage configuration and filesystem abstraction for minilake."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import icechunk


class StorageConfig:
    """
    Storage configuration abstraction.

    Manages the filesystem layout for the minilake data lakehouse:

    base_path/
    ├── config.json
    ├── permissions/
    │   ├── users.json
    │   ├── org_roles.json
    │   └── repo_permissions.json
    └── organizations/
        └── {org_name}/
            ├── org.json
            └── repos/
                └── {repo_name}/  (Icechunk repository)
    """

    DEFAULT_BASE_PATH = Path.home() / ".minilake"

    def __init__(self, base_path: Path | str | None = None):
        """
        Initialize storage configuration.

        Args:
            base_path: Root directory for all lakehouse data.
                      Defaults to ~/.minilake
        """
        if base_path is None:
            self._base_path = self.DEFAULT_BASE_PATH
        else:
            self._base_path = Path(base_path).resolve()

        self._ensure_directory_structure()

    @property
    def base_path(self) -> Path:
        """Root directory for all lakehouse data."""
        return self._base_path

    @property
    def permissions_path(self) -> Path:
        """Directory for permissions data."""
        return self._base_path / "permissions"

    @property
    def organizations_path(self) -> Path:
        """Directory for organizations."""
        return self._base_path / "organizations"

    @property
    def config_file(self) -> Path:
        """Path to global config file."""
        return self._base_path / "config.json"

    def _ensure_directory_structure(self) -> None:
        """Create base directory structure if it doesn't exist."""
        self._base_path.mkdir(parents=True, exist_ok=True)
        self.permissions_path.mkdir(exist_ok=True)
        self.organizations_path.mkdir(exist_ok=True)

        # Initialize config if not exists
        if not self.config_file.exists():
            self._write_json(self.config_file, {"version": "0.1.0"})

        # Initialize permissions files if not exist
        users_file = self.permissions_path / "users.json"
        org_roles_file = self.permissions_path / "org_roles.json"
        repo_perms_file = self.permissions_path / "repo_permissions.json"

        if not users_file.exists():
            self._write_json(users_file, {})
        if not org_roles_file.exists():
            self._write_json(org_roles_file, {})
        if not repo_perms_file.exists():
            self._write_json(repo_perms_file, {})

    def get_org_path(self, org_name: str) -> Path:
        """
        Get filesystem path for an organization.

        Args:
            org_name: Organization name

        Returns:
            Path to organization directory
        """
        return self.organizations_path / org_name

    def get_org_metadata_file(self, org_name: str) -> Path:
        """
        Get path to organization metadata file.

        Args:
            org_name: Organization name

        Returns:
            Path to org.json
        """
        return self.get_org_path(org_name) / "org.json"

    def get_repos_path(self, org_name: str) -> Path:
        """
        Get filesystem path for repos directory within an organization.

        Args:
            org_name: Organization name

        Returns:
            Path to repos directory
        """
        return self.get_org_path(org_name) / "repos"

    def get_repo_path(self, org_name: str, repo_name: str) -> Path:
        """
        Get filesystem path for a repository.

        Args:
            org_name: Organization name
            repo_name: Repository name

        Returns:
            Path to repository directory (Icechunk format)
        """
        return self.get_repos_path(org_name) / repo_name

    def get_catalog_path(self, org_name: str, repo_name: str) -> Path:
        """
        Get path to repository's catalog database.

        Args:
            org_name: Organization name
            repo_name: Repository name

        Returns:
            Path to catalog.db
        """
        return self.get_repo_path(org_name, repo_name) / "catalog.db"

    def org_exists(self, org_name: str) -> bool:
        """
        Check if organization exists.

        Args:
            org_name: Organization name

        Returns:
            True if organization exists
        """
        return self.get_org_metadata_file(org_name).exists()

    def repo_exists(self, org_name: str, repo_name: str) -> bool:
        """
        Check if repository storage exists.

        Args:
            org_name: Organization name
            repo_name: Repository name

        Returns:
            True if repository exists
        """
        repo_path = self.get_repo_path(org_name, repo_name)
        return repo_path.exists()

    def create_org_storage(self, org_name: str, metadata: dict[str, Any] | None = None) -> Path:
        """
        Create storage directory for an organization.

        Args:
            org_name: Organization name
            metadata: Optional metadata to store

        Returns:
            Path to created organization directory
        """
        org_path = self.get_org_path(org_name)
        org_path.mkdir(parents=True, exist_ok=True)
        self.get_repos_path(org_name).mkdir(exist_ok=True)

        # Write org metadata
        org_metadata = {
            "name": org_name,
            **(metadata or {}),
        }
        self._write_json(self.get_org_metadata_file(org_name), org_metadata)

        return org_path

    def delete_org_storage(self, org_name: str) -> None:
        """
        Delete organization storage directory.

        Args:
            org_name: Organization name
        """
        org_path = self.get_org_path(org_name)
        if org_path.exists():
            shutil.rmtree(org_path)

    def get_repo_storage(self, org_name: str, repo_name: str) -> icechunk.Storage:
        """
        Get Icechunk storage configuration for a repository.

        Args:
            org_name: Organization name
            repo_name: Repository name

        Returns:
            Icechunk Storage object configured for local filesystem
        """
        repo_path = self.get_repo_path(org_name, repo_name)
        return icechunk.local_filesystem_storage(str(repo_path))

    def delete_repo_storage(self, org_name: str, repo_name: str) -> None:
        """
        Delete repository storage directory.

        Args:
            org_name: Organization name
            repo_name: Repository name
        """
        repo_path = self.get_repo_path(org_name, repo_name)
        if repo_path.exists():
            shutil.rmtree(repo_path)

    def list_orgs(self) -> list[str]:
        """
        List all organizations.

        Returns:
            List of organization names
        """
        orgs = []
        if self.organizations_path.exists():
            for org_dir in self.organizations_path.iterdir():
                if org_dir.is_dir() and self.org_exists(org_dir.name):
                    orgs.append(org_dir.name)
        return sorted(orgs)

    def list_repos(self, org_name: str) -> list[str]:
        """
        List all repositories in an organization.

        Args:
            org_name: Organization name

        Returns:
            List of repository names
        """
        repos = []
        repos_path = self.get_repos_path(org_name)
        if repos_path.exists():
            for repo_dir in repos_path.iterdir():
                if repo_dir.is_dir():
                    repos.append(repo_dir.name)
        return sorted(repos)

    def _write_json(self, path: Path, data: dict[str, Any]) -> None:
        """Write JSON data to file."""
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def _read_json(self, path: Path) -> dict[str, Any]:
        """Read JSON data from file."""
        with open(path) as f:
            return json.load(f)
