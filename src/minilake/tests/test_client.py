"""Tests for Client class."""

import pytest

from minilake import (
    AuthenticationError,
    Client,
    NotLoggedInError,
    OrganizationExistsError,
    OrganizationNotFoundError,
)


class TestBootstrap:
    """Tests for bootstrap functionality."""

    def test_bootstrap_creates_superadmin(self, client):
        """Bootstrap should create a superadmin user."""
        client.bootstrap("admin", "secret")
        assert client.login("admin", "secret")

    def test_bootstrap_fails_if_users_exist(self, bootstrapped_client):
        """Bootstrap should fail if users already exist."""
        with pytest.raises(RuntimeError, match="users already exist"):
            bootstrapped_client.bootstrap("another", "pass")


class TestAuthentication:
    """Tests for login/logout functionality."""

    def test_login_success(self, bootstrapped_client):
        """Login with valid credentials should succeed."""
        result = bootstrapped_client.login("admin", "adminpass")
        assert result is True
        assert bootstrapped_client.current_user == "admin"
        assert bootstrapped_client.is_authenticated is True

    def test_login_invalid_password(self, bootstrapped_client):
        """Login with wrong password should fail."""
        with pytest.raises(AuthenticationError):
            bootstrapped_client.login("admin", "wrongpass")

    def test_login_invalid_user(self, bootstrapped_client):
        """Login with non-existent user should fail."""
        with pytest.raises(AuthenticationError):
            bootstrapped_client.login("nobody", "pass")

    def test_logout(self, logged_in_client):
        """Logout should clear authentication."""
        logged_in_client.logout()
        assert logged_in_client.current_user is None
        assert logged_in_client.is_authenticated is False


class TestOrganizationManagement:
    """Tests for organization CRUD operations."""

    def test_create_org(self, logged_in_client):
        """Create organization should work for authenticated user."""
        org = logged_in_client.create_org("my-org")
        assert org.name == "my-org"
        assert "my-org" in logged_in_client.list_orgs()

    def test_create_org_duplicate(self, logged_in_client):
        """Creating duplicate org should fail."""
        logged_in_client.create_org("my-org")
        with pytest.raises(OrganizationExistsError):
            logged_in_client.create_org("my-org")

    def test_create_org_requires_auth(self, bootstrapped_client):
        """Create org should require authentication."""
        with pytest.raises(NotLoggedInError):
            bootstrapped_client.create_org("my-org")

    def test_get_org(self, logged_in_client):
        """Get existing org should work."""
        logged_in_client.create_org("my-org")
        org = logged_in_client.get_org("my-org")
        assert org.name == "my-org"

    def test_get_org_not_found(self, logged_in_client):
        """Get non-existent org should fail."""
        with pytest.raises(OrganizationNotFoundError):
            logged_in_client.get_org("nonexistent")

    def test_list_orgs(self, logged_in_client):
        """List orgs should return user's orgs."""
        logged_in_client.create_org("org1")
        logged_in_client.create_org("org2")
        orgs = logged_in_client.list_orgs()
        assert "org1" in orgs
        assert "org2" in orgs

    def test_delete_org(self, logged_in_client):
        """Delete org should remove it."""
        logged_in_client.create_org("my-org")
        logged_in_client.delete_org("my-org")
        assert "my-org" not in logged_in_client.list_orgs()


class TestRepositoryManagement:
    """Tests for repository CRUD operations."""

    def test_create_repo(self, logged_in_client):
        """Create repository should work."""
        logged_in_client.create_org("my-org")
        repo = logged_in_client.create_repo("my-org/my-repo")
        assert repo.name == "my-repo"
        assert repo.full_path == "my-org/my-repo"

    def test_get_repo(self, org_with_repo):
        """Get existing repo should work."""
        client, org, _ = org_with_repo
        repo = client.get_repo("test-org/test-repo")
        assert repo.name == "test-repo"

    def test_get_or_create_repo_existing(self, org_with_repo):
        """Get or create should return existing repo."""
        client, _, _ = org_with_repo
        repo = client.get_or_create_repo("test-org/test-repo")
        assert repo.name == "test-repo"

    def test_get_or_create_repo_new(self, logged_in_client):
        """Get or create should create new repo if not exists."""
        logged_in_client.create_org("my-org")
        repo = logged_in_client.get_or_create_repo("my-org/new-repo")
        assert repo.name == "new-repo"

    def test_list_repos(self, logged_in_client):
        """List repos should return org's repos."""
        logged_in_client.create_org("my-org")
        logged_in_client.create_repo("my-org/repo1")
        logged_in_client.create_repo("my-org/repo2")
        repos = logged_in_client.list_repos("my-org")
        assert "repo1" in repos
        assert "repo2" in repos

    def test_delete_repo(self, org_with_repo):
        """Delete repo should remove it."""
        client, _, _ = org_with_repo
        client.delete_repo("test-org/test-repo")
        assert "test-repo" not in client.list_repos("test-org")
