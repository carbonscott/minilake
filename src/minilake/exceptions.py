"""Custom exceptions for minilake."""


class MinilakeError(Exception):
    """Base exception for minilake."""

    pass


class AuthenticationError(MinilakeError):
    """Raised when authentication fails."""

    pass


class PermissionDeniedError(MinilakeError):
    """Raised when user lacks required permissions."""

    pass


class OrganizationNotFoundError(MinilakeError):
    """Raised when organization does not exist."""

    pass


class OrganizationExistsError(MinilakeError):
    """Raised when organization already exists."""

    pass


class RepositoryNotFoundError(MinilakeError):
    """Raised when repository does not exist."""

    pass


class RepositoryExistsError(MinilakeError):
    """Raised when repository already exists."""

    pass


class UserNotFoundError(MinilakeError):
    """Raised when user does not exist."""

    pass


class UserExistsError(MinilakeError):
    """Raised when user already exists."""

    pass


class InvalidRepoPathError(MinilakeError):
    """Raised when repository path format is invalid."""

    pass


class NotLoggedInError(MinilakeError):
    """Raised when operation requires authentication but user is not logged in."""

    pass


class CatalogError(MinilakeError):
    """Raised when catalog operations fail."""

    pass


class CatalogNotFoundError(CatalogError):
    """Raised when querying a repository without a catalog."""

    pass
