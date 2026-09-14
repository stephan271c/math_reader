"""Project-scoped Deep Agents backends, backed exclusively by application data."""

from typing import Any, cast
from uuid import UUID

from deepagents.backends import CompositeBackend, StateBackend
from deepagents.backends.protocol import (
    BackendProtocol,
    DeleteResult,
    EditResult,
    FileUploadResponse,
    LsResult,
    ReadResult,
    WriteResult,
)
from langgraph.runtime import get_runtime
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.arxiv.research import ArxivResearchService
from app.chat.agent.project_files.provenance import (
    current_artifact_write_provenance,
    record_file_artifact,
)
from app.chat.agent.project_files.source_reader import read_external_file
from app.chat.agent.tool.errors import (
    ModelToolInputError,
    ModelToolUnavailableError,
    RecoverableToolError,
)
from app.chat.agent.tool.read_file import (
    read_file_with_sources_impl,
)
from app.chat.read_file_location import (
    CurrentReadingLocation,
    PdfPageLocation,
    ReadFileLocation,
)
from app.chat.agent.tool.types import ReadFileModelContent, ReadFileSourceArtifact
from app.chat.context.read_file_limits import DEFAULT_READ_FILE_LIMIT
from app.chat.context.types import PdfChatModelCallContext
from app.chat.virtual_paths import document_virtual_path, parse_external_path
from app.core.config import Settings
from app.line_window import MAX_LINE_WINDOW_LIMIT, render_line_window
from app.projects.artifacts import ProjectArtifactService, validate_artifact_filename
from app.projects.repository import ProjectsRepository
from app.projects.exceptions import (
    InvalidProjectArtifactError,
    ProjectArtifactEditError,
    ProjectArtifactNotFoundError,
    ProjectNotFoundError,
)


_ARTIFACT_ERRORS = (
    InvalidProjectArtifactError,
    ProjectArtifactEditError,
    ProjectArtifactNotFoundError,
    ProjectNotFoundError,
)


def _context() -> PdfChatModelCallContext:
    context = get_runtime(PdfChatModelCallContext).context
    if context is None:
        raise RuntimeError("Project files require trusted runtime context.")
    return context


def _project_id() -> UUID:
    return UUID(_context()["project_id"])


def _filename(path: str) -> str:
    if not path.startswith("/"):
        raise InvalidProjectArtifactError("Use an absolute virtual file path.")
    filename = path[1:]
    validate_artifact_filename(filename)
    return filename


async def read_file_at_location(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    file_path: str | None,
    location: ReadFileLocation,
    limit: int = DEFAULT_READ_FILE_LIMIT,
) -> tuple[str, ReadResult]:
    """Read one resolved project location and return its canonical continuation path."""

    if isinstance(location, CurrentReadingLocation):
        current = _context()["currentPdf"]
        if current["document_id"] is None or current["page"] is None:
            raise ModelToolUnavailableError(
                "The current document reading position is unavailable. Supply a known document path and location."
            )
        current_path = document_virtual_path(current["document_id"])
        if file_path is not None and file_path != current_path:
            raise ModelToolInputError(
                "The current reading position belongs to a different document."
            )
        file_path = current_path
        location = PdfPageLocation(kind="page", page=current["page"]["page_index"] + 1)
    if (
        file_path is None
        or not file_path.startswith("/documents/")
        or not file_path.endswith(".md")
    ):
        raise ModelToolInputError(
            "PDF locations require an exact /documents/<document_id>.md file_path."
        )
    try:
        document_id = UUID(file_path.removeprefix("/documents/")[:-3])
    except ValueError as exc:
        raise ModelToolInputError(
            "Copy an exact document file_path from context, ls, or search_project."
        ) from exc
    if file_path != document_virtual_path(document_id):
        raise ModelToolInputError("Copy the exact canonical document file_path.")
    content, artifact = await read_file_with_sources_impl(
        session_factory=session_factory,
        project_id=_project_id(),
        document_id=str(document_id),
        location=location,
        limit=limit,
    )
    return file_path, _document_read_result(content, artifact)


def _document_read_result(
    content: ReadFileModelContent, artifact: ReadFileSourceArtifact
) -> ReadResult:
    record_file_artifact({**artifact, "exact_source_text": content["text"]})
    return ReadResult(
        file_data={"content": content["text"], "encoding": "utf-8"},
        total_lines=artifact["totalLines"],
        start_line=artifact["startLine"],
        end_line=artifact["endLine"],
        next_offset=content["next_line"] - 1
        if content["next_line"] is not None
        else None,
    )


class _ProjectCollection(BackendProtocol):
    """Async application boundary shared by the three virtual collections."""

    async def awrite(self, file_path: str, content: str) -> WriteResult:
        return WriteResult(
            error="This collection is read-only. Save Markdown under /notes/."
        )

    async def aedit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> EditResult:
        return EditResult(
            error="This collection is read-only. Save Markdown under /notes/."
        )

    def delete(self, file_path: str) -> DeleteResult:
        return DeleteResult(error="Deleting project virtual files is unavailable.")

    async def adelete(self, file_path: str) -> DeleteResult:
        return self.delete(file_path)

    async def aupload_files(
        self, files: list[tuple[str, bytes]]
    ) -> list[FileUploadResponse]:
        responses = []
        for path, content in files:
            try:
                result = await self.awrite(path, content.decode("utf-8"))
                responses.append(FileUploadResponse(path=path, error=result.error))
            except UnicodeDecodeError:
                responses.append(
                    FileUploadResponse(
                        path=path, error="Only UTF-8 Markdown is supported."
                    )
                )
        return responses


class DocumentsBackend(_ProjectCollection):
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def als(self, path: str) -> LsResult:
        if path != "/":
            return LsResult(
                error="The documents collection is flat. Use ls('/documents/')."
            )
        entries = []
        after = None
        async with self._session_factory() as session:
            repository = ProjectsRepository(session)
            if await repository.get(_project_id()) is None:
                return LsResult(error="Project not found.")
            while True:
                documents = await repository.list_document_file_page(
                    _project_id(), after=after
                )
                entries.extend(
                    {"path": f"/{document.id}.md", "is_dir": False}
                    for document in documents
                )
                if not documents:
                    return LsResult(entries=entries)
                after = documents[-1].id

    async def aread(
        self, file_path: str, offset: int = 0, limit: int = 2000
    ) -> ReadResult:
        if limit <= 0:
            return ReadResult(
                file_data={"content": "", "encoding": "utf-8"}, no_lines_requested=True
            )
        try:
            document_id = str(UUID(_filename(file_path)[:-3]))
            content, artifact = await read_file_with_sources_impl(
                session_factory=self._session_factory,
                project_id=_project_id(),
                document_id=document_id,
                start_line=max(offset, 0) + 1,
                limit=min(limit, MAX_LINE_WINDOW_LIMIT),
            )
        except (ValueError, RecoverableToolError, *_ARTIFACT_ERRORS) as exc:
            return ReadResult(error=str(exc))
        return _document_read_result(content, artifact)


class NotesBackend(_ProjectCollection):
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._service = ProjectArtifactService(session_factory)

    async def als(self, path: str) -> LsResult:
        if path != "/":
            return LsResult(error="The notes collection is flat. Use ls('/notes/').")
        entries = []
        cursor = None
        try:
            while True:
                page = await self._service.list(_project_id(), cursor=cursor)
                entries.extend(
                    {
                        "path": f"/{item.filename}",
                        "is_dir": False,
                        "modified_at": item.updated_at.isoformat(),
                    }
                    for item in page.items
                )
                cursor = page.next_cursor
                if cursor is None:
                    return LsResult(entries=entries)
        except _ARTIFACT_ERRORS as exc:
            return LsResult(error=str(exc))

    async def aread(
        self, file_path: str, offset: int = 0, limit: int = 2000
    ) -> ReadResult:
        if limit <= 0:
            return ReadResult(
                file_data={"content": "", "encoding": "utf-8"}, no_lines_requested=True
            )
        try:
            artifact = await self._service.read_by_filename(
                _project_id(), _filename(file_path)
            )
        except _ARTIFACT_ERRORS as exc:
            return ReadResult(error=str(exc))
        lines = artifact.content.splitlines()
        if not lines:
            return ReadResult(file_data={"content": "", "encoding": "utf-8"})
        offset = max(offset, 0)
        if offset >= len(lines):
            return ReadResult(
                error=f"Start line {offset + 1} exceeds the note's {len(lines)} lines."
            )
        window = render_line_window(
            lines, start_line=offset + 1, limit=min(limit, MAX_LINE_WINDOW_LIMIT)
        )
        record_file_artifact(
            {
                "kind": "saved_artifact_read",
                "citation_provenance": artifact.citation_provenance.referenced_by(
                    window.text
                ).model_dump(mode="json", by_alias=True),
            }
        )
        return ReadResult(
            file_data={"content": window.text, "encoding": "utf-8"},
            total_lines=len(lines),
            start_line=offset + 1,
            end_line=window.end_line,
            next_offset=window.next_line - 1 if window.next_line is not None else None,
        )

    async def awrite(self, file_path: str, content: str) -> WriteResult:
        try:
            artifact = await self._service.write_file(
                _project_id(),
                _filename(file_path),
                content,
                citation_provenance=current_artifact_write_provenance(),
            )
        except _ARTIFACT_ERRORS as exc:
            return WriteResult(error=str(exc))
        record_file_artifact(_saved_receipt(artifact))
        return WriteResult(path=file_path)

    async def aedit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> EditResult:
        try:
            artifact = await self._service.edit_file(
                _project_id(),
                _filename(file_path),
                old_string,
                new_string,
                replace_all=replace_all,
                citation_provenance=current_artifact_write_provenance(),
            )
        except _ARTIFACT_ERRORS as exc:
            return EditResult(error=str(exc))
        record_file_artifact(_saved_receipt(artifact))
        return EditResult(path=file_path)


def _saved_receipt(artifact: Any) -> dict[str, Any]:
    return {
        "kind": "saved_artifact",
        "project_id": str(artifact.project_id),
        "artifact_id": str(artifact.id),
        "filename": artifact.filename,
        "title": artifact.title,
        "updated_at": artifact.updated_at.isoformat(),
    }


class ExternalBackend(_ProjectCollection):
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        settings: Settings,
        arxiv_research_service: ArxivResearchService | None,
    ) -> None:
        self._session_factory = session_factory
        self._settings = settings
        self._arxiv_research_service = arxiv_research_service

    async def als(self, path: str) -> LsResult:
        return LsResult(
            error="External sources cannot be listed. Use search_external_sources or search_arxiv, then read_file with a returned file_path."
        )

    async def aread(
        self, file_path: str, offset: int = 0, limit: int = 2000
    ) -> ReadResult:
        if limit <= 0:
            return ReadResult(
                file_data={"content": "", "encoding": "utf-8"}, no_lines_requested=True
            )
        offset = max(offset, 0)
        try:
            source, reference = parse_external_path(file_path)
            content, artifact = await read_external_file(
                session_factory=self._session_factory,
                settings=self._settings,
                arxiv_research_service=self._arxiv_research_service,
                context=_context(),
                source=source,
                reference=reference,
                start_line=offset + 1,
                limit=min(limit, MAX_LINE_WINDOW_LIMIT),
            )
        except (ValueError, RecoverableToolError) as exc:
            return ReadResult(error=str(exc))
        record_file_artifact(cast(dict[str, Any], artifact))
        next_line = content["next_line"]
        end_line = (
            next_line - 1
            if next_line is not None
            else offset + len(content["text"].split("\n"))
        )
        return ReadResult(
            file_data={"content": content["text"], "encoding": "utf-8"},
            start_line=offset + 1,
            end_line=end_line,
            next_offset=next_line - 1 if next_line is not None else None,
        )


class ProjectBackend(CompositeBackend):
    """Expose document and note inventories while routing exact external reads."""

    async def als(self, path: str) -> LsResult:
        if path == "/":
            return LsResult(
                entries=[
                    {"path": "/documents/", "is_dir": True},
                    {"path": "/notes/", "is_dir": True},
                ]
            )
        return await super().als(path)


def build_project_backend(
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    arxiv_research_service: ArxivResearchService | None = None,
) -> CompositeBackend:
    """Resolve project identity at operation time, for the current invocation."""
    return ProjectBackend(
        default=StateBackend(),
        routes={
            "/documents/": DocumentsBackend(session_factory),
            "/notes/": NotesBackend(session_factory),
            "/external/": ExternalBackend(
                session_factory, settings, arxiv_research_service
            ),
        },
    )
