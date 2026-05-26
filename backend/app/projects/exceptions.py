from __future__ import annotations

from app.core.exceptions import ConflictError, NotFoundError


class ProjectNotFoundError(NotFoundError):
    code = "project_not_found"
    message = "Project not found."


class ProjectNameConflictError(ConflictError):
    code = "project_name_conflict"
    message = "A project with this name already exists."
