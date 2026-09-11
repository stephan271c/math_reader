from __future__ import annotations

from app.core.exceptions import ConflictError, NotFoundError, UnprocessableEntityError


class ProjectNotFoundError(NotFoundError):
    code = "project_not_found"
    message = "Project not found."


class ProjectNameConflictError(ConflictError):
    code = "project_name_conflict"
    message = "A project with this name already exists."


class ProjectArtifactNotFoundError(NotFoundError):
    code = "project_artifact_not_found"
    message = "Project artifact not found."


class InvalidProjectArtifactError(UnprocessableEntityError):
    code = "invalid_project_artifact"
    message = "Invalid project artifact."


class ProjectArtifactEditError(UnprocessableEntityError):
    code = "project_artifact_edit_failed"
    message = "The exact text could not be replaced."
