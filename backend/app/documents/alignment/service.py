"""Build, replace, and serve app-owned document alignment page shards.

Stored rows cache doc-processing shard JSON. The app serves a row only when its
alignment version and source hashes still match the current document artifacts.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
import queue
import threading
from typing import Any, Protocol, cast
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.documents.repositories.alignment import (
    DocumentAlignmentRepository,
    PageSummaryRow,
)
from app.documents.alignment.sources import (
    AlignmentSourceOcrNotReadyError,
    AlignmentPageBuildSource,
    PageAlignmentSummaryReadSource,
    AlignmentReadSource,
)
from app.documents.repositories.artifacts import DocumentArtifactRepository
from app.documents.repositories.documents import DocumentsRepository
from app.db.sanitization import strip_nul_chars
from doc_processing.layout.pdf_line_index import PdfLineIndex
from doc_processing.selection.alignment import (
    ALIGNMENT_VERSION,
    AlignmentPageShard,
    iter_alignment_page_shards,
)
from doc_processing.selection.shards import (
    AlignmentPageSummary,
    AlignmentShardInvariantError,
    AlignmentPageShardJson,
    SelectionAlignmentIndex,
)
from doc_processing.selection.source_hashes import (
    AlignmentSourceHashes,
    AlignmentSourceSnapshot,
)


@dataclass(frozen=True)
class AlignmentBuildOrReplaceResult:
    """Outcome of replacing the cache; successful replacements always have pages."""

    cache_replaced: bool
    page_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.page_count, int) or isinstance(self.page_count, bool):
            raise TypeError(
                "AlignmentBuildOrReplaceResult.page_count must be an integer."
            )
        if self.page_count < 0:
            raise ValueError(
                "AlignmentBuildOrReplaceResult.page_count must be non-negative."
            )
        if self.cache_replaced and self.page_count == 0:
            raise ValueError(
                "AlignmentBuildOrReplaceResult.cache_replaced=True requires "
                "page_count > 0."
            )
        if not self.cache_replaced and self.page_count != 0:
            raise ValueError(
                "AlignmentBuildOrReplaceResult.cache_replaced=False requires "
                "page_count == 0."
            )

    @property
    def has_pages(self) -> bool:
        return self.page_count > 0

    def __bool__(self) -> bool:
        return self.has_pages


class AlignmentUnavailableError(Exception):
    """Raised when requested pages lack complete current shard coverage."""

    def __init__(
        self,
        *,
        requested_page_indices: list[int],
        missing_page_indices: list[int],
        stale_page_indices: list[int],
    ) -> None:
        self.details = {
            "requested_page_indices": requested_page_indices,
            "missing_page_indices": missing_page_indices,
            "stale_page_indices": stale_page_indices,
        }
        super().__init__("Alignment is not available for requested pages.")


class AlignmentInvariantError(ValueError):
    """Hash-compatible app-owned alignment cache data is malformed."""


class _AlignmentCurrentnessRow(Protocol):
    @property
    def alignment_version(self) -> int: ...

    @property
    def source_ocr_markdown_sha256(self) -> str | None: ...

    @property
    def source_ocr_blocks_sha256(self) -> str | None: ...

    @property
    def source_pdf_sha256(self) -> str | None: ...


class _StoredAlignmentPageRow(_AlignmentCurrentnessRow, Protocol):
    @property
    def page_index(self) -> int: ...

    @property
    def pdf_line_count(self) -> int: ...

    @property
    def mapped_line_count(self) -> int: ...

    @property
    def markdown_start_offset(self) -> int | None: ...

    @property
    def markdown_end_offset(self) -> int | None: ...

    @property
    def markdown_start_line(self) -> int | None: ...

    @property
    def markdown_end_line(self) -> int | None: ...

    @property
    def confidence(self) -> str | None: ...

    @property
    def alignment_json(self) -> dict[str, Any]: ...


@dataclass(frozen=True, slots=True)
class _CurrentPageShardCoverage:
    """Currentness audit for a page request before shard data is served."""

    requested_page_indices: list[int]
    missing_page_indices: list[int]
    stale_page_indices: list[int]
    current_shards: list[AlignmentPageShard]

    @property
    def has_complete_current_coverage(self) -> bool:
        return not self.missing_page_indices and not self.stale_page_indices


class _PageShardProducerHandle(Protocol):
    def start(self) -> None: ...

    async def next(self) -> AlignmentPageShard | None: ...

    def stop(self) -> None: ...

    async def join(self) -> None: ...


class AlignmentIndexService:
    """Build and serve current page-sharded alignment indexes.

    Read methods only return stored shards whose alignment version and source
    hashes match the document artifact. Source-based builds/replacements are
    explicit mutations; document-id builds/replacements are reserved for repair
    callers. Malformed current rows raise instead of being repaired silently.
    """

    async def build_or_replace_all_alignment_pages_from_source(
        self,
        *,
        source: AlignmentPageBuildSource,
        session: AsyncSession,
        commit_on_success: bool = True,
    ) -> AlignmentBuildOrReplaceResult:
        """Replace all cached page shards from an already validated source snapshot."""

        return await self._replace_alignment_pages(
            source=source,
            session=session,
            commit_on_success=commit_on_success,
        )

    async def _replace_alignment_pages(
        self,
        *,
        source: AlignmentPageBuildSource,
        session: AsyncSession,
        commit_on_success: bool,
    ) -> AlignmentBuildOrReplaceResult:
        alignment_pages = DocumentAlignmentRepository(session)

        try:
            producer: _PageShardProducerHandle = _PageShardProducer(
                document_id=str(source.document_id),
                source=source.source,
                pdf_line_index=source.pdf_line_index,
            )

            try:
                page_count = 0
                async with session.begin_nested():
                    # Delete and stream replacements inside one transaction so
                    # callers do not observe a partially rebuilt cache.
                    await alignment_pages.delete_alignment_pages(
                        document_id=source.document_id
                    )
                    producer.start()
                    pending_pages = 0
                    while True:
                        item = await producer.next()
                        if item is None:
                            break
                        await alignment_pages.add_alignment_page(
                            document_id=source.document_id,
                            shard=item,
                        )
                        page_count += 1
                        pending_pages += 1
                        if pending_pages >= 10:
                            await session.flush()
                            pending_pages = 0
                    if pending_pages:
                        await session.flush()
                    if page_count == 0:
                        raise AlignmentInvariantError(
                            "Alignment build for document "
                            f"{source.document_id} produced no page shards."
                        )

                result = AlignmentBuildOrReplaceResult(
                    cache_replaced=True,
                    page_count=page_count,
                )
            finally:
                producer.stop()
                await producer.join()

            if commit_on_success:
                await session.commit()
            return result
        except Exception:
            if commit_on_success:
                await session.rollback()
            raise

    async def build_or_replace_all_alignment_pages_for_document(
        self,
        *,
        document_id: UUID,
        session: AsyncSession,
        commit_on_success: bool = True,
    ) -> AlignmentBuildOrReplaceResult:
        """Repair path that rebuilds from the document artifact source material."""

        source = await DocumentsRepository(session).get_alignment_page_build_source(
            document_id
        )
        if source is None:
            return AlignmentBuildOrReplaceResult(cache_replaced=False, page_count=0)

        try:
            async with session.begin_nested():
                # Store hashes computed from the exact source inputs before
                # replacing rows that use the same compatibility tuple.
                artifact = await DocumentArtifactRepository(
                    session
                ).update_artifact_source_hashes(
                    document_id=source.document_id,
                    source_hashes=source.source.source_hashes,
                )
                if artifact is None:
                    raise AlignmentSourceOcrNotReadyError(
                        "alignment page build source requires a document "
                        f"artifact for {source.document_id}"
                    )

                result = await self._replace_alignment_pages(
                    source=source,
                    session=session,
                    commit_on_success=False,
                )

            if commit_on_success:
                await session.commit()
            return result
        except Exception:
            if commit_on_success:
                await session.rollback()
            raise

    async def get_current_page_shards(
        self,
        *,
        source: AlignmentReadSource,
        page_indices: set[int],
        session: AsyncSession,
    ) -> list[AlignmentPageShardJson]:
        """Return shard JSON only when every requested page is current and valid.

        Missing or stale pages produce an empty result. Malformed current rows
        still raise because the app owns the persisted cache contract.
        """

        if not page_indices:
            return []

        coverage = await self._read_current_page_shards(
            source=source,
            page_indices=page_indices,
            session=session,
        )
        if coverage.has_complete_current_coverage:
            return [shard.alignment_json for shard in coverage.current_shards]
        return []

    async def require_current_page_shards(
        self,
        *,
        source: AlignmentReadSource,
        page_indices: set[int],
        session: AsyncSession,
    ) -> list[AlignmentPageShardJson]:
        """Return current shard JSON or raise with missing/stale page details."""

        shards = await self._require_current_page_shard_models(
            source=source,
            page_indices=page_indices,
            session=session,
        )
        return [shard.alignment_json for shard in shards]

    async def require_current_alignment_index(
        self,
        *,
        source: AlignmentReadSource,
        page_indices: set[int],
        session: AsyncSession,
    ) -> SelectionAlignmentIndex:
        """Build a typed selection index from current, markdown-compatible shards."""

        shards = await self._require_current_page_shard_models(
            source=source,
            page_indices=page_indices,
            session=session,
        )
        try:
            return SelectionAlignmentIndex.from_page_shards(shards)
        except (AlignmentShardInvariantError, TypeError, ValueError) as exc:
            raise AlignmentInvariantError(str(exc)) from exc

    async def _require_current_page_shard_models(
        self,
        *,
        source: AlignmentReadSource,
        page_indices: set[int],
        session: AsyncSession,
    ) -> tuple[AlignmentPageShard, ...]:
        if not page_indices:
            return ()

        coverage = await self._read_current_page_shards(
            source=source,
            page_indices=page_indices,
            session=session,
        )
        if not coverage.has_complete_current_coverage:
            raise AlignmentUnavailableError(
                requested_page_indices=coverage.requested_page_indices,
                missing_page_indices=coverage.missing_page_indices,
                stale_page_indices=coverage.stale_page_indices,
            )
        return tuple(coverage.current_shards)

    async def _read_current_page_shards(
        self,
        *,
        source: AlignmentReadSource,
        page_indices: set[int],
        session: AsyncSession,
    ) -> _CurrentPageShardCoverage:
        """Classify requested rows as current, stale, or missing before serving."""

        requested_page_indices = sorted(page_indices)
        alignment_pages = DocumentAlignmentRepository(session)
        stored_pages = cast(
            Sequence[_StoredAlignmentPageRow],
            await alignment_pages.list_alignment_pages(
                document_id=source.document_id,
                page_indices=requested_page_indices,
            ),
        )
        # Classify each stored row once. Only version/hash-compatible rows are
        # hydrated; stale malformed JSON remains unavailable cache data.
        stored_page_indices: set[int] = set()
        stale_page_indices: list[int] = []
        current_shards: list[AlignmentPageShard] = []
        for page in stored_pages:
            stored_page_indices.add(page.page_index)
            if self._page_is_current(page, source.source_hashes):
                current_shards.append(
                    _shard_from_page(page, markdown_text=source.ocr_markdown)
                )
            else:
                stale_page_indices.append(page.page_index)
        missing_page_indices = [
            page_index
            for page_index in requested_page_indices
            if page_index not in stored_page_indices
        ]
        return _CurrentPageShardCoverage(
            requested_page_indices=requested_page_indices,
            missing_page_indices=missing_page_indices,
            stale_page_indices=stale_page_indices,
            current_shards=current_shards,
        )

    async def get_current_page_summary(
        self,
        *,
        source: PageAlignmentSummaryReadSource,
        page_index: int,
        session: AsyncSession,
    ) -> AlignmentPageSummary | None:
        """Return a mapped page summary only for a current, valid cache row."""

        summary_row = await DocumentAlignmentRepository(session).get_page_summary_row(
            document_id=source.document_id,
            page_index=page_index,
        )
        if summary_row is None:
            return None
        if not self._page_is_current(summary_row, source.source_hashes):
            return None
        summary = _summary_from_row(summary_row)
        if not summary.is_mapped:
            return None
        return summary

    def _page_is_current(
        self,
        page: _AlignmentCurrentnessRow,
        source_hashes: AlignmentSourceHashes,
    ) -> bool:
        """Check persisted compatibility against the shard format and artifacts."""

        return (
            page.alignment_version == ALIGNMENT_VERSION
            and page.source_ocr_markdown_sha256 == source_hashes.ocr_markdown_sha256
            and page.source_ocr_blocks_sha256 == source_hashes.ocr_blocks_sha256
            and page.source_pdf_sha256 == source_hashes.source_pdf_sha256
        )


def _shard_from_page(
    page: _StoredAlignmentPageRow,
    *,
    markdown_text: str,
) -> AlignmentPageShard:
    """Mechanically hydrate a current DB row into immutable typed lines."""

    try:
        return AlignmentPageShard.from_stored_fields(
            page_index=page.page_index,
            alignment_version=page.alignment_version,
            source_ocr_markdown_sha256=page.source_ocr_markdown_sha256,
            source_ocr_blocks_sha256=page.source_ocr_blocks_sha256,
            source_pdf_sha256=page.source_pdf_sha256,
            pdf_line_count=page.pdf_line_count,
            mapped_line_count=page.mapped_line_count,
            markdown_start_offset=page.markdown_start_offset,
            markdown_end_offset=page.markdown_end_offset,
            markdown_start_line=page.markdown_start_line,
            markdown_end_line=page.markdown_end_line,
            confidence=page.confidence,
            alignment_json=page.alignment_json,
            markdown_text=markdown_text,
        )
    except (AlignmentShardInvariantError, TypeError, ValueError) as exc:
        raise AlignmentInvariantError(str(exc)) from exc


def _summary_from_row(row: PageSummaryRow) -> AlignmentPageSummary:
    """Validate materialized summary columns before exposing them to callers."""

    try:
        return AlignmentPageSummary(
            page_index=row.page_index,
            mapped_line_count=row.mapped_line_count,
            markdown_start_offset=row.markdown_start_offset,
            markdown_end_offset=row.markdown_end_offset,
            markdown_start_line=row.markdown_start_line,
            markdown_end_line=row.markdown_end_line,
            confidence=row.confidence,
        )
    except (AlignmentShardInvariantError, TypeError, ValueError) as exc:
        raise AlignmentInvariantError(str(exc)) from exc


class _PageShardProducer:
    """Stream page-shard building from a worker thread into async DB writes."""

    def __init__(
        self,
        *,
        document_id: str,
        source: AlignmentSourceSnapshot,
        pdf_line_index: PdfLineIndex,
    ) -> None:
        self._document_id = document_id
        self._source = source
        self._pdf_line_index = pdf_line_index
        self._queue: queue.Queue[AlignmentPageShard | BaseException | None] = (
            queue.Queue(maxsize=2)
        )
        self._stop = threading.Event()
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        self._task = asyncio.create_task(asyncio.to_thread(self._produce))

    async def next(self) -> AlignmentPageShard | None:
        item = await asyncio.to_thread(self._queue.get)
        if isinstance(item, BaseException):
            raise item
        return item

    def stop(self) -> None:
        self._stop.set()

    async def join(self) -> None:
        if self._task is not None:
            await self._task

    def _produce(self) -> None:
        try:
            for shard in iter_alignment_page_shards(
                document_id=self._document_id,
                source=self._source,
                pdf_line_index=self._pdf_line_index,
            ):
                if self._stop.is_set():
                    break
                # Preserve the shard JSON shape while removing DB-invalid NULs
                # from strings at the app persistence boundary.
                self._put(strip_nul_chars(shard))
        except BaseException as exc:  # pragma: no cover - defensive producer bridge
            self._put(exc)
        finally:
            self._put(None)

    def _put(self, item: AlignmentPageShard | BaseException | None) -> None:
        while True:
            if self._stop.is_set() and item is not None:
                return
            try:
                self._queue.put(item, timeout=0.1)
                return
            except queue.Full:
                if self._stop.is_set():
                    return
                continue
