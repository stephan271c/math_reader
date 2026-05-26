from __future__ import annotations

from app.core.exceptions import ConflictError, NotFoundError


class ProjectNotFoundError(NotFoundError):
    detail = "Project not found."


class ProjectNameConflictError(ConflictError):
    detail = "A project with this name already exists."
