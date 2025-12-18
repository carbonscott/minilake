"""Shared pytest fixtures for minilake tests."""

import tempfile
from pathlib import Path

import pytest

from minilake import Client


@pytest.fixture
def temp_lakehouse():
    """Create a temporary lakehouse directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def client(temp_lakehouse):
    """Create a client with temporary storage."""
    return Client(base_path=temp_lakehouse)


@pytest.fixture
def bootstrapped_client(client):
    """Create a client with admin user bootstrapped."""
    client.bootstrap("admin", "adminpass")
    return client


@pytest.fixture
def logged_in_client(bootstrapped_client):
    """Create a client with admin user logged in."""
    bootstrapped_client.login("admin", "adminpass")
    return bootstrapped_client


@pytest.fixture
def org_with_repo(logged_in_client):
    """Create a client with an organization and repository."""
    org = logged_in_client.create_org("test-org")
    repo = logged_in_client.create_repo("test-org/test-repo")
    return logged_in_client, org, repo
