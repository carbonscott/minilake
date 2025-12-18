"""Permission management and authentication for minilake."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import bcrypt

from .exceptions import UserExistsError, UserNotFoundError

# Type aliases
OrgRole = Literal["admin", "writer", "reader"]
RepoPermission = Literal["read", "write"]


class PermissionsManager:
    """
    Simple permissions model for the minilake prototype.

    Uses JSON files for persistence:
    - users.json: User credentials (hashed passwords)
    - org_roles.json: Organization-level roles
    - repo_permissions.json: Repository-level permissions

    Role Hierarchy:
    - admin: Full control, manage users, CRUD repos
    - writer: Create repos, read/write all repos in org
    - reader: Read-only access to all repos in org

    Repository Permissions (overrides):
    - write: Read and write to specific repo
    - read: Read-only access to specific repo
    """

    def __init__(self, permissions_path: Path):
        """
        Initialize permissions manager.

        Args:
            permissions_path: Directory containing permissions JSON files
        """
        self._path = permissions_path
        self._users_file = permissions_path / "users.json"
        self._org_roles_file = permissions_path / "org_roles.json"
        self._repo_perms_file = permissions_path / "repo_permissions.json"

    # -------------------------------------------------------------------------
    # User Management
    # -------------------------------------------------------------------------

    def create_user(
        self, username: str, password: str, is_superadmin: bool = False
    ) -> None:
        """
        Create a new user with hashed password.

        Args:
            username: Unique username
            password: Plain text password (will be hashed)
            is_superadmin: Whether user has superadmin privileges

        Raises:
            UserExistsError: If username already exists
        """
        users = self._read_users()

        if username in users:
            raise UserExistsError(f"User '{username}' already exists")

        password_hash = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
        users[username] = {
            "password_hash": password_hash,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "is_superadmin": is_superadmin,
        }

        self._write_users(users)

    def delete_user(self, username: str) -> None:
        """
        Delete a user and all their permissions.

        Args:
            username: Username to delete

        Raises:
            UserNotFoundError: If user doesn't exist
        """
        users = self._read_users()

        if username not in users:
            raise UserNotFoundError(f"User '{username}' not found")

        del users[username]
        self._write_users(users)

        # Clean up org roles
        org_roles = self._read_org_roles()
        for org_name in list(org_roles.keys()):
            if username in org_roles[org_name]:
                del org_roles[org_name][username]
                if not org_roles[org_name]:
                    del org_roles[org_name]
        self._write_org_roles(org_roles)

        # Clean up repo permissions
        repo_perms = self._read_repo_perms()
        for repo_path in list(repo_perms.keys()):
            if username in repo_perms[repo_path]:
                del repo_perms[repo_path][username]
                if not repo_perms[repo_path]:
                    del repo_perms[repo_path]
        self._write_repo_perms(repo_perms)

    def authenticate(self, username: str, password: str) -> bool:
        """
        Verify user credentials.

        Args:
            username: Username
            password: Plain text password

        Returns:
            True if credentials are valid
        """
        users = self._read_users()

        if username not in users:
            return False

        stored_hash = users[username]["password_hash"].encode()
        return bcrypt.checkpw(password.encode(), stored_hash)

    def user_exists(self, username: str) -> bool:
        """
        Check if user exists.

        Args:
            username: Username to check

        Returns:
            True if user exists
        """
        users = self._read_users()
        return username in users

    def is_superadmin(self, username: str) -> bool:
        """
        Check if user is a superadmin.

        Args:
            username: Username to check

        Returns:
            True if user is superadmin
        """
        users = self._read_users()
        if username not in users:
            return False
        return users[username].get("is_superadmin", False)

    def list_users(self) -> list[str]:
        """
        List all usernames.

        Returns:
            List of usernames
        """
        users = self._read_users()
        return list(users.keys())

    # -------------------------------------------------------------------------
    # Organization Roles
    # -------------------------------------------------------------------------

    def set_org_role(self, username: str, org_name: str, role: OrgRole) -> None:
        """
        Set user's role in an organization.

        Args:
            username: Username
            org_name: Organization name
            role: Role to assign ('admin', 'writer', 'reader')

        Raises:
            UserNotFoundError: If user doesn't exist
        """
        if not self.user_exists(username):
            raise UserNotFoundError(f"User '{username}' not found")

        if role not in ("admin", "writer", "reader"):
            raise ValueError(f"Invalid role: {role}. Must be 'admin', 'writer', or 'reader'")

        org_roles = self._read_org_roles()

        if org_name not in org_roles:
            org_roles[org_name] = {}

        org_roles[org_name][username] = role
        self._write_org_roles(org_roles)

    def get_org_role(self, username: str, org_name: str) -> OrgRole | None:
        """
        Get user's role in an organization.

        Args:
            username: Username
            org_name: Organization name

        Returns:
            Role string or None if no role
        """
        org_roles = self._read_org_roles()
        return org_roles.get(org_name, {}).get(username)

    def remove_org_role(self, username: str, org_name: str) -> None:
        """
        Remove user from organization.

        Args:
            username: Username
            org_name: Organization name
        """
        org_roles = self._read_org_roles()

        if org_name in org_roles and username in org_roles[org_name]:
            del org_roles[org_name][username]
            if not org_roles[org_name]:
                del org_roles[org_name]
            self._write_org_roles(org_roles)

    def list_org_users(self, org_name: str) -> dict[str, OrgRole]:
        """
        List all users in an organization with their roles.

        Args:
            org_name: Organization name

        Returns:
            Dict mapping usernames to roles
        """
        org_roles = self._read_org_roles()
        return dict(org_roles.get(org_name, {}))

    # -------------------------------------------------------------------------
    # Repository Permissions
    # -------------------------------------------------------------------------

    def set_repo_permission(
        self, username: str, repo_path: str, permission: RepoPermission
    ) -> None:
        """
        Set user's permission for a specific repository.

        Args:
            username: Username
            repo_path: Repository path ('org/repo')
            permission: Permission to assign ('read', 'write')

        Raises:
            UserNotFoundError: If user doesn't exist
        """
        if not self.user_exists(username):
            raise UserNotFoundError(f"User '{username}' not found")

        if permission not in ("read", "write"):
            raise ValueError(f"Invalid permission: {permission}. Must be 'read' or 'write'")

        repo_perms = self._read_repo_perms()

        if repo_path not in repo_perms:
            repo_perms[repo_path] = {}

        repo_perms[repo_path][username] = permission
        self._write_repo_perms(repo_perms)

    def get_repo_permission(self, username: str, repo_path: str) -> RepoPermission | None:
        """
        Get user's permission for a repository.

        Args:
            username: Username
            repo_path: Repository path ('org/repo')

        Returns:
            Permission string or None if no specific permission
        """
        repo_perms = self._read_repo_perms()
        return repo_perms.get(repo_path, {}).get(username)

    def remove_repo_permission(self, username: str, repo_path: str) -> None:
        """
        Remove user's specific repo permission.

        Args:
            username: Username
            repo_path: Repository path ('org/repo')
        """
        repo_perms = self._read_repo_perms()

        if repo_path in repo_perms and username in repo_perms[repo_path]:
            del repo_perms[repo_path][username]
            if not repo_perms[repo_path]:
                del repo_perms[repo_path]
            self._write_repo_perms(repo_perms)

    def list_repo_permissions(self, repo_path: str) -> dict[str, RepoPermission]:
        """
        List all users with specific permissions for a repository.

        Args:
            repo_path: Repository path ('org/repo')

        Returns:
            Dict mapping usernames to permissions
        """
        repo_perms = self._read_repo_perms()
        return dict(repo_perms.get(repo_path, {}))

    # -------------------------------------------------------------------------
    # Permission Checks
    # -------------------------------------------------------------------------

    def can_read(self, username: str, repo_path: str) -> bool:
        """
        Check if user can read from repository.

        User can read if:
        1. User is superadmin, OR
        2. User has any role in the organization (admin/writer/reader), OR
        3. User has explicit repo permission (read or write)

        Args:
            username: Username
            repo_path: Repository path ('org/repo')

        Returns:
            True if user can read
        """
        if self.is_superadmin(username):
            return True

        org_name = repo_path.split("/")[0]
        org_role = self.get_org_role(username, org_name)
        if org_role in ("admin", "writer", "reader"):
            return True

        repo_perm = self.get_repo_permission(username, repo_path)
        if repo_perm in ("read", "write"):
            return True

        return False

    def can_write(self, username: str, repo_path: str) -> bool:
        """
        Check if user can write to repository.

        User can write if:
        1. User is superadmin, OR
        2. User is admin or writer in the organization, OR
        3. User has explicit 'write' permission on the repo

        Args:
            username: Username
            repo_path: Repository path ('org/repo')

        Returns:
            True if user can write
        """
        if self.is_superadmin(username):
            return True

        org_name = repo_path.split("/")[0]
        org_role = self.get_org_role(username, org_name)
        if org_role in ("admin", "writer"):
            return True

        repo_perm = self.get_repo_permission(username, repo_path)
        if repo_perm == "write":
            return True

        return False

    def can_admin_org(self, username: str, org_name: str) -> bool:
        """
        Check if user is org admin.

        Args:
            username: Username
            org_name: Organization name

        Returns:
            True if user is org admin or superadmin
        """
        if self.is_superadmin(username):
            return True

        return self.get_org_role(username, org_name) == "admin"

    def can_create_repo(self, username: str, org_name: str) -> bool:
        """
        Check if user can create repositories in an organization.

        Args:
            username: Username
            org_name: Organization name

        Returns:
            True if user can create repos (admin or writer role)
        """
        if self.is_superadmin(username):
            return True

        org_role = self.get_org_role(username, org_name)
        return org_role in ("admin", "writer")

    # -------------------------------------------------------------------------
    # Organization cleanup
    # -------------------------------------------------------------------------

    def delete_org_permissions(self, org_name: str) -> None:
        """
        Remove all permissions associated with an organization.

        Args:
            org_name: Organization name
        """
        # Remove org roles
        org_roles = self._read_org_roles()
        if org_name in org_roles:
            del org_roles[org_name]
            self._write_org_roles(org_roles)

        # Remove repo permissions for all repos in this org
        repo_perms = self._read_repo_perms()
        repos_to_remove = [rp for rp in repo_perms.keys() if rp.startswith(f"{org_name}/")]
        for repo_path in repos_to_remove:
            del repo_perms[repo_path]
        if repos_to_remove:
            self._write_repo_perms(repo_perms)

    def delete_repo_permissions(self, repo_path: str) -> None:
        """
        Remove all permissions associated with a repository.

        Args:
            repo_path: Repository path ('org/repo')
        """
        repo_perms = self._read_repo_perms()
        if repo_path in repo_perms:
            del repo_perms[repo_path]
            self._write_repo_perms(repo_perms)

    # -------------------------------------------------------------------------
    # File I/O
    # -------------------------------------------------------------------------

    def _read_users(self) -> dict:
        with open(self._users_file) as f:
            return json.load(f)

    def _write_users(self, data: dict) -> None:
        with open(self._users_file, "w") as f:
            json.dump(data, f, indent=2)

    def _read_org_roles(self) -> dict:
        with open(self._org_roles_file) as f:
            return json.load(f)

    def _write_org_roles(self, data: dict) -> None:
        with open(self._org_roles_file, "w") as f:
            json.dump(data, f, indent=2)

    def _read_repo_perms(self) -> dict:
        with open(self._repo_perms_file) as f:
            return json.load(f)

    def _write_repo_perms(self, data: dict) -> None:
        with open(self._repo_perms_file, "w") as f:
            json.dump(data, f, indent=2)
