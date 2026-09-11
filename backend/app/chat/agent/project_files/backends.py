"""Project-scoped Deep Agents backends, backed exclusively by application data."""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Any, cast
from uuid import UUID

from deepagents.backends import CompositeBackend, StateBackend
from deepagents.backends.protocol import (
    BackendProtocol,
    DeleteResult,
    EditResult,
    FileUploadResponse,
    GrepMatch,
    GrepResult,
    LsResult,
    ReadResult,
    WriteResult,
)
from langgraph.runtime import get_runtime
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.arxiv.research import ArxivResearchService
from app.chat.agent.external_source_authorization import (
    load_external_source_authorization,
)
from app.chat.agent.project_files.composite import ProjectCompositeBackend
from app.chat.agent.project_files.provenance import (
    current_artifact_write_provenance,
    record_file_artifact,
)
from app.chat.agent.project_files.source_reader import read_external_file
from app.chat.agent.tool.errors import ModelToolInputError, RecoverableToolError
from app.chat.agent.tool.read_file import (
    DocumentTextUnavailableError,
    _authorized_read_source,
    read_file_with_sources_impl,
)
from app.chat.context.types import PdfChatModelCallContext
from app.chat.project_external_files import known_external_files
from app.chat.virtual_paths import parse_external_path
from app.core.config import Settings
from app.external_sources.errors import (
    ExternalSourceInputError,
    ExternalSourceUnavailableError,
)
from app.external_sources.models import ExternalSource
from app.external_sources.service import read_local_source_markdown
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
_GREP_MATCH_LIMIT = 1000
_GREP_TEXT_LIMIT = 5000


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


@dataclass(frozen=True, slots=True)
class _TextWindow:
    path: str
    text: str
    start_line: int = 1
    error: str | None = None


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

    async def agrep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
    ) -> GrepResult:
        matches: list[GrepMatch] = []
        errors: list[str] = []
        limit = min(max_count, _GREP_MATCH_LIMIT) if max_count else _GREP_MATCH_LIMIT
        seen: set[tuple[str, int]] = set()
        try:
            async for window in self._windows(path or "/", glob):
                if window.error:
                    errors.append(window.error)
                for number, line in enumerate(
                    window.text.splitlines(), window.start_line
                ):
                    if pattern in line and (window.path, number) not in seen:
                        if len(matches) >= limit:
                            if errors:
                                errors.append(
                                    "Search also stopped at the maximum match count."
                                )
                            return GrepResult(
                                matches=matches,
                                error="\n".join(errors) or None,
                                truncated=True,
                            )
                        seen.add((window.path, number))
                        matches.append(
                            {
                                "path": window.path,
                                "line": number,
                                "text": line[:_GREP_TEXT_LIMIT],
                            }
                        )
        except (*_ARTIFACT_ERRORS, RecoverableToolError) as exc:
            errors.append(str(exc))
        return GrepResult(
            matches=matches, error="\n".join(errors) or None, truncated=bool(errors)
        )

    async def _windows(self, path: str, glob: str | None) -> AsyncIterator[_TextWindow]:
        raise NotImplementedError
        yield  # pragma: no cover


def _matches_path(file_path: str, path: str, glob: str | None) -> bool:
    in_scope = (
        path == "/" or file_path == path or file_path.startswith(path.rstrip("/") + "/")
    )
    return in_scope and (
        glob is None
        or fnmatchcase(file_path.lstrip("/"), glob)
        or fnmatchcase(file_path.rsplit("/", 1)[-1], glob)
    )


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
                offset=max(offset, 0) + 1,
                limit=min(limit, MAX_LINE_WINDOW_LIMIT),
            )
        except (ValueError, RecoverableToolError, *_ARTIFACT_ERRORS) as exc:
            return ReadResult(error=str(exc))
        record_file_artifact({**artifact, "exact_source_text": content["text"]})
        return ReadResult(
            file_data={"content": content["text"], "encoding": "utf-8"},
            total_lines=artifact["totalLines"],
            start_line=artifact["startLine"],
            end_line=artifact["endLine"],
            next_offset=content["next_offset"] - 1
            if content["next_offset"] is not None
            else None,
        )

    async def _windows(self, path: str, glob: str | None) -> AsyncIterator[_TextWindow]:
        listing = await self.als("/")
        if listing.error:
            raise ModelToolInputError(listing.error)
        for entry in listing.entries or []:
            if _matches_path(entry["path"], path, glob):
                try:
                    _id, _title, source = await _authorized_read_source(
                        session_factory=self._session_factory,
                        project_id=_project_id(),
                        document_id=entry["path"][1:-3],
                    )
                except DocumentTextUnavailableError:
                    continue
                yield _TextWindow(entry["path"], "\n".join(source.lines))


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
            return ReadResult(error=f"Offset exceeds the note's {len(lines)} lines.")
        window = render_line_window(
            lines, offset=offset + 1, limit=min(limit, MAX_LINE_WINDOW_LIMIT)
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
            next_offset=window.next_offset - 1
            if window.next_offset is not None
            else None,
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

    async def _windows(self, path: str, glob: str | None) -> AsyncIterator[_TextWindow]:
        listing = await self.als("/")
        if listing.error:
            raise ModelToolInputError(listing.error)
        for entry in listing.entries or []:
            if _matches_path(entry["path"], path, glob):
                item = await self._service.read_by_filename(
                    _project_id(), _filename(entry["path"])
                )
                yield _TextWindow(entry["path"], item.content)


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
        authorization = await load_external_source_authorization(self._session_factory)
        known = known_external_files(_context())
        return LsResult(
            entries=[
                {"path": key.removeprefix("/external"), "is_dir": False}
                for key, value in known.files.items()
                if authorization.allows(value.source)
                and _matches_path(key.removeprefix("/external"), path, None)
            ]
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
                offset=offset + 1,
                limit=min(limit, MAX_LINE_WINDOW_LIMIT),
            )
        except (ValueError, RecoverableToolError) as exc:
            return ReadResult(error=str(exc))
        known_external_files(_context()).remember(
            source,
            reference,
            content["title"],
            start_line=offset + 1,
            text=content["text"],
        )
        record_file_artifact(cast(dict[str, Any], artifact))
        next_offset = content["next_offset"]
        end_line = (
            next_offset - 1
            if next_offset is not None
            else offset + len(content["text"].split("\n"))
        )
        return ReadResult(
            file_data={"content": content["text"], "encoding": "utf-8"},
            start_line=offset + 1,
            end_line=end_line,
            next_offset=next_offset - 1 if next_offset is not None else None,
        )

    async def _windows(self, path: str, glob: str | None) -> AsyncIterator[_TextWindow]:
        authorization = await load_external_source_authorization(self._session_factory)
        # Discovery can add known files while a local database read yields.
        for key, known in tuple(known_external_files(_context()).files.items()):
            relative = key.removeprefix("/external")
            if not authorization.allows(known.source) or not _matches_path(
                relative, path, glob
            ):
                continue
            if known.source == "arxiv":
                coverage = (
                    "only retained read windows were searched"
                    if known.windows
                    else "text unavailable; this article has not been read"
                )
                yield _TextWindow(
                    relative, "", error=f"Incomplete coverage for {key}: {coverage}."
                )
                for start_line, text in known.windows.items():
                    yield _TextWindow(relative, text, start_line)
                continue
            try:
                text = await read_local_source_markdown(
                    session_factory=self._session_factory,
                    source=ExternalSource(known.source),
                    reference=known.reference,
                )
            except (ExternalSourceInputError, ExternalSourceUnavailableError) as exc:
                yield _TextWindow(
                    relative, "", error=f"Incomplete coverage for {key}: {exc}"
                )
                continue
            if text is None or not text.strip():
                yield _TextWindow(
                    relative,
                    "",
                    error=f"Incomplete coverage for {key}: local text unavailable.",
                )
            else:
                yield _TextWindow(relative, text)


def build_project_backend(
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    arxiv_research_service: ArxivResearchService | None = None,
) -> CompositeBackend:
    """Resolve project identity at operation time, including in child agents."""
    return ProjectCompositeBackend(
        default=StateBackend(),
        routes={
            "/documents/": DocumentsBackend(session_factory),
            "/notes/": NotesBackend(session_factory),
            "/external/": ExternalBackend(
                session_factory, settings, arxiv_research_service
            ),
        },
    )
