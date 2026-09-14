"""Durable, project-scoped Markdown storage for HTTP and agent virtual files."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.projects.artifact_citations import ArtifactCitationProvenance
from app.projects.artifact_schemas import (
    PROJECT_ARTIFACT_PAGE_DEFAULT,
    PROJECT_ARTIFACT_PAGE_MAX,
    ProjectArtifactPageRead,
    ProjectArtifactRead,
    ProjectArtifactSummaryRead,
)
from app.projects.exceptions import (
    InvalidProjectArtifactError,
    ProjectArtifactEditError,
    ProjectArtifactNotFoundError,
    ProjectNotFoundError,
)
from app.projects.models import Project, ProjectMarkdownArtifact


def validate_artifact_filename(filename: str) -> None:
    """Accept one literal Markdown basename; never normalize a supplied path."""
    if (
        not 3 < len(filename) <= 255
        or not filename.endswith(".md")
        or "/" in filename
        or "\\" in filename
        or any(ord(char) < 32 or ord(char) == 127 for char in filename)
    ):
        raise InvalidProjectArtifactError(
            "Artifact names must be a single .md filename of at most 255 characters."
        )


def validate_artifact_title(title: str) -> None:
    if not 1 <= len(title) <= 255 or "\x00" in title:
        raise InvalidProjectArtifactError(
            "Artifact titles must contain 1–255 characters without NUL bytes."
        )


class ProjectArtifactService:
    """Own independent transactions so saved work outlives any chat transaction.

    A project's filename identifies one stable artifact. Upserts serialize ordinary
    overwrites; row locks ensure exact edits apply to the latest committed content.
    Returned models are detached snapshots safe to use after the session closes.
    """

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def list(
        self,
        project_id: UUID,
        *,
        cursor: UUID | None = None,
        limit: int = PROJECT_ARTIFACT_PAGE_DEFAULT,
    ) -> ProjectArtifactPageRead:
        if not 1 <= limit <= PROJECT_ARTIFACT_PAGE_MAX:
            raise InvalidProjectArtifactError(
                f"Artifact page size must be between 1 and {PROJECT_ARTIFACT_PAGE_MAX}."
            )
        async with self._session_factory() as session:
            await self._require_project(session, project_id)
            statement = (
                select(
                    ProjectMarkdownArtifact.id,
                    ProjectMarkdownArtifact.project_id,
                    ProjectMarkdownArtifact.filename,
                    ProjectMarkdownArtifact.title,
                    ProjectMarkdownArtifact.created_at,
                    ProjectMarkdownArtifact.updated_at,
                )
                .where(ProjectMarkdownArtifact.project_id == project_id)
                .order_by(ProjectMarkdownArtifact.id)
                .limit(limit + 1)
            )
            if cursor is not None:
                statement = statement.where(ProjectMarkdownArtifact.id > cursor)
            rows = (await session.execute(statement)).all()
            items = [
                ProjectArtifactSummaryRead.model_validate(row) for row in rows[:limit]
            ]
            return ProjectArtifactPageRead(
                items=items,
                next_cursor=items[-1].id if len(rows) > limit else None,
            )

    async def read(self, project_id: UUID, artifact_id: UUID) -> ProjectArtifactRead:
        async with self._session_factory() as session:
            await self._require_project(session, project_id)
            artifact = await session.scalar(
                select(ProjectMarkdownArtifact).where(
                    ProjectMarkdownArtifact.project_id == project_id,
                    ProjectMarkdownArtifact.id == artifact_id,
                )
            )
            if artifact is None:
                raise ProjectArtifactNotFoundError()
            return ProjectArtifactRead.model_validate(artifact)

    async def read_by_filename(
        self, project_id: UUID, filename: str
    ) -> ProjectArtifactRead:
        validate_artifact_filename(filename)
        async with self._session_factory() as session:
            await self._require_project(session, project_id)
            artifact = await session.scalar(
                select(ProjectMarkdownArtifact).where(
                    ProjectMarkdownArtifact.project_id == project_id,
                    ProjectMarkdownArtifact.filename == filename,
                )
            )
            if artifact is None:
                raise ProjectArtifactNotFoundError()
            return ProjectArtifactRead.model_validate(artifact)

    async def write_file(
        self,
        project_id: UUID,
        filename: str,
        content: str,
        *,
        title: str | None = None,
        citation_provenance: ArtifactCitationProvenance | None = None,
    ) -> ProjectArtifactRead:
        validate_artifact_filename(filename)
        if "\x00" in content:
            raise InvalidProjectArtifactError(
                "Artifact content cannot contain NUL bytes."
            )
        display_title = title if title is not None else filename[:-3]
        validate_artifact_title(display_title)
        async with self._session_factory.begin() as session:
            await self._require_project(session, project_id)
            statement = insert(ProjectMarkdownArtifact).values(
                project_id=project_id,
                filename=filename,
                title=display_title,
                content=content,
                citation_provenance=(
                    citation_provenance or ArtifactCitationProvenance()
                )
                .referenced_by(content)
                .model_dump(mode="json", by_alias=True),
            )
            changes = {
                "content": statement.excluded.content,
                "citation_provenance": statement.excluded.citation_provenance,
                "updated_at": func.clock_timestamp(),
            }
            if title is not None:
                changes["title"] = statement.excluded.title
            artifact = (
                await session.scalars(
                    statement.on_conflict_do_update(
                        constraint="uq_project_markdown_artifacts_filename",
                        set_=changes,
                    ).returning(ProjectMarkdownArtifact)
                )
            ).one()
            result = ProjectArtifactRead.model_validate(artifact)
        return result

    async def rename(
        self, project_id: UUID, artifact_id: UUID, title: str
    ) -> ProjectArtifactSummaryRead:
        validate_artifact_title(title)
        async with self._session_factory.begin() as session:
            await self._require_project(session, project_id)
            artifact = await session.scalar(
                select(ProjectMarkdownArtifact)
                .where(
                    ProjectMarkdownArtifact.project_id == project_id,
                    ProjectMarkdownArtifact.id == artifact_id,
                )
                .with_for_update()
            )
            if artifact is None:
                raise ProjectArtifactNotFoundError()
            artifact.title = title
            artifact.updated_at = func.clock_timestamp()
            await session.flush()
            await session.refresh(artifact)
            result = ProjectArtifactSummaryRead.model_validate(artifact)
        return result

    async def delete(self, project_id: UUID, artifact_id: UUID) -> None:
        async with self._session_factory.begin() as session:
            await self._require_project(session, project_id)
            artifact = await session.scalar(
                select(ProjectMarkdownArtifact)
                .where(
                    ProjectMarkdownArtifact.project_id == project_id,
                    ProjectMarkdownArtifact.id == artifact_id,
                )
                .with_for_update()
            )
            if artifact is None:
                raise ProjectArtifactNotFoundError()
            await session.delete(artifact)

    async def edit_file(
        self,
        project_id: UUID,
        filename: str,
        old_string: str,
        new_string: str,
        *,
        replace_all: bool = False,
        citation_provenance: ArtifactCitationProvenance | None = None,
    ) -> ProjectArtifactRead:
        validate_artifact_filename(filename)
        if not old_string:
            raise ProjectArtifactEditError("The exact text to replace cannot be empty.")
        if "\x00" in old_string or "\x00" in new_string:
            raise ProjectArtifactEditError("Replacement text cannot contain NUL bytes.")
        async with self._session_factory.begin() as session:
            await self._require_project(session, project_id)
            artifact = await session.scalar(
                select(ProjectMarkdownArtifact)
                .where(
                    ProjectMarkdownArtifact.project_id == project_id,
                    ProjectMarkdownArtifact.filename == filename,
                )
                .with_for_update()
            )
            if artifact is None:
                raise ProjectArtifactNotFoundError()
            count = artifact.content.count(old_string)
            if count == 0:
                raise ProjectArtifactEditError(
                    "The exact text was not found in the artifact."
                )
            if count > 1 and not replace_all:
                raise ProjectArtifactEditError(
                    "The exact text occurs more than once. Supply unique text or replace_all."
                )
            artifact.content = artifact.content.replace(old_string, new_string)
            artifact.citation_provenance = (
                ArtifactCitationProvenance.model_validate(artifact.citation_provenance)
                .with_additional(citation_provenance or ArtifactCitationProvenance())
                .referenced_by(artifact.content)
                .model_dump(mode="json", by_alias=True)
            )
            artifact.updated_at = func.clock_timestamp()
            await session.flush()
            await session.refresh(artifact)
            result = ProjectArtifactRead.model_validate(artifact)
        return result

    @staticmethod
    async def _require_project(session: AsyncSession, project_id: UUID) -> None:
        # Keep the parent alive until this operation finishes; concurrent writes
        # can share the lock, while project deletion waits for saved work to settle.
        project = await session.scalar(
            select(Project.id)
            .where(Project.id == project_id)
            .with_for_update(read=True, key_share=True)
        )
        if project is None:
            raise ProjectNotFoundError()
