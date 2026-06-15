from __future__ import annotations

import asyncio
from dataclasses import dataclass
import math
import queue
import threading
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.documents.alignment_repository import DocumentAlignmentRepository
from app.documents.alignment_read_source import (
    AlignmentReadSourceInvariantError,
    AlignmentReadSourceOcrNotReadyError,
    AlignmentRebuildSource,
    PageAlignmentSummaryReadSource,
    SelectionAlignmentReadSource,
)
from app.documents.artifact_repository import DocumentArtifactRepository
from app.documents.repository import DocumentsRepository
from app.db.sanitization import strip_nul_chars
from doc_processing.selection.alignment import (
    SELECTION_ALIGNMENT_VERSION,
    SelectionAlignmentPageShard,
    iter_selection_alignment_page_shards,
)
from doc_processing.selection.source_hashes import (
    AlignmentSourceHashes,
    AlignmentSourceSnapshot,
)


def _validated_source_for_rebuild(
    rebuild_source: AlignmentRebuildSource,
) -> AlignmentSourceSnapshot:
    source = rebuild_source.source
    if not isinstance(source.markdown_text, str) or not source.markdown_text.strip():
        raise AlignmentReadSourceOcrNotReadyError(
            "alignment rebuild source requires non-empty OCR markdown"
        )
    if source.ocr_blocks is None:
        raise AlignmentReadSourceOcrNotReadyError(
            "alignment rebuild source requires OCR blocks"
        )
    if source.source_pdf is not None and not isinstance(source.source_pdf, bytes):
        raise AlignmentReadSourceInvariantError(
            "alignment rebuild source PDF must be bytes or None"
        )
    try:
        source.source_hashes.require_ocr_currentness(context="alignment rebuild source")
    except ValueError as exc:
        raise AlignmentReadSourceOcrNotReadyError(str(exc)) from exc
    return source


@dataclass(frozen=True)
class AlignmentRebuildResult:
    rebuilt: bool

    def __bool__(self) -> bool:
        return self.rebuilt


class SelectionAlignmentUnavailableError(Exception):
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
        super().__init__("Selection alignment is not available for requested pages.")


class SelectionAlignmentInvariantError(ValueError):
    """Current app-owned alignment cache data is malformed."""


@dataclass(frozen=True, slots=True)
class _CurrentPageShardRead:
    requested_page_indices: list[int]
    stored_pages_by_index: dict[int, Any]
    missing_page_indices: list[int]
    stale_page_indices: list[int]
    current_pages: list[Any]
    current_shards: list[dict[str, Any]]

    @property
    def has_available_coverage(self) -> bool:
        return not self.missing_page_indices and not self.stale_page_indices


class AlignmentIndexService:
    """Build and serve current page-sharded selection alignment indexes.

    Read methods only return stored shards whose alignment version and source
    hashes match the document artifact. Source-based rebuilds are explicit
    mutations; document-id rebuilds are reserved for repair callers.
    """

    async def rebuild_all_alignment_pages_from_source(
        self,
        *,
        source: AlignmentRebuildSource,
        session: AsyncSession,
        commit_on_rebuild: bool = True,
    ) -> AlignmentRebuildResult:
        _validated_source_for_rebuild(source)
        return await self._rebuild_all_alignment_pages_from_valid_source(
            source=source,
            session=session,
            commit_on_rebuild=commit_on_rebuild,
        )

    async def _rebuild_all_alignment_pages_from_valid_source(
        self,
        *,
        source: AlignmentRebuildSource,
        session: AsyncSession,
        commit_on_rebuild: bool,
        artifact_source_hashes: AlignmentSourceHashes | None = None,
    ) -> AlignmentRebuildResult:
        try:
            result = await self._rebuild_all_alignment_pages_mutation(
                source=source,
                session=session,
                artifact_source_hashes=artifact_source_hashes,
            )
            if commit_on_rebuild:
                await session.commit()
            return result
        except Exception:
            if commit_on_rebuild:
                await session.rollback()
            raise

    async def _rebuild_all_alignment_pages_mutation(
        self,
        *,
        source: AlignmentRebuildSource,
        session: AsyncSession,
        artifact_source_hashes: AlignmentSourceHashes | None,
    ) -> AlignmentRebuildResult:
        alignment_pages = DocumentAlignmentRepository(session)
        produced_any = False
        producer: _PageShardProducer | None = None

        try:
            producer = _PageShardProducer(
                document_id=str(source.document_id),
                source=source.source,
            )
            async with session.begin_nested():
                if artifact_source_hashes is not None:
                    artifact = await DocumentArtifactRepository(
                        session
                    ).update_artifact_source_hashes(
                        document_id=source.document_id,
                        source_hashes=artifact_source_hashes,
                    )
                    if artifact is None:
                        raise AlignmentReadSourceOcrNotReadyError(
                            "alignment rebuild source requires a document artifact "
                            f"for {source.document_id}"
                        )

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
                    produced_any = True
                    pending_pages += 1
                    if pending_pages >= 10:
                        await session.flush()
                        pending_pages = 0
                if pending_pages:
                    await session.flush()

            return AlignmentRebuildResult(rebuilt=produced_any)
        finally:
            if producer is not None:
                producer.stop()
                await producer.join()

    async def rebuild_all_alignment_pages_for_document(
        self,
        *,
        document_id: UUID,
        session: AsyncSession,
        commit_on_rebuild: bool = True,
    ) -> AlignmentRebuildResult:
        source = await DocumentsRepository(session).get_alignment_rebuild_source(
            document_id
        )
        if source is None:
            return AlignmentRebuildResult(rebuilt=False)

        source_snapshot = _validated_source_for_rebuild(source)
        return await self._rebuild_all_alignment_pages_from_valid_source(
            source=source,
            session=session,
            commit_on_rebuild=commit_on_rebuild,
            artifact_source_hashes=source_snapshot.source_hashes,
        )

    async def get_current_page_shards(
        self,
        *,
        source: SelectionAlignmentReadSource,
        page_indices: set[int],
        session: AsyncSession,
    ) -> list[dict[str, Any]]:
        if not page_indices:
            return []

        read = await self._read_current_page_shards(
            source=source,
            page_indices=page_indices,
            session=session,
            currentness_context="selection alignment page shard read source",
        )
        if read.has_available_coverage:
            return read.current_shards
        return []

    async def require_current_page_shards(
        self,
        *,
        source: SelectionAlignmentReadSource,
        page_indices: set[int],
        session: AsyncSession,
    ) -> list[dict[str, Any]]:
        if not page_indices:
            return []

        read = await self._read_current_page_shards(
            source=source,
            page_indices=page_indices,
            session=session,
            currentness_context="required selection alignment page shard read source",
        )
        if not read.has_available_coverage:
            raise SelectionAlignmentUnavailableError(
                requested_page_indices=read.requested_page_indices,
                missing_page_indices=read.missing_page_indices,
                stale_page_indices=read.stale_page_indices,
            )
        return read.current_shards

    async def _read_current_page_shards(
        self,
        *,
        source: SelectionAlignmentReadSource,
        page_indices: set[int],
        session: AsyncSession,
        currentness_context: str,
    ) -> _CurrentPageShardRead:
        _require_ocr_currentness(
            source.source_hashes,
            context=currentness_context,
        )
        requested_page_indices = sorted(page_indices)
        alignment_pages = DocumentAlignmentRepository(session)
        stored_pages = await alignment_pages.list_alignment_pages(
            document_id=source.document_id,
            page_indices=requested_page_indices,
        )
        current_pages = self._current_pages(
            stored_pages,
            source.source_hashes,
        )
        current_shards = _validated_current_page_shards(current_pages)
        stored_pages_by_index = {page.page_index: page for page in stored_pages}
        missing_page_indices = [
            page_index
            for page_index in requested_page_indices
            if page_index not in stored_pages_by_index
        ]
        stale_page_indices = [
            page.page_index
            for page in stored_pages
            if not self._pages_are_current([page], source.source_hashes)
        ]
        return _CurrentPageShardRead(
            requested_page_indices=requested_page_indices,
            stored_pages_by_index=stored_pages_by_index,
            missing_page_indices=missing_page_indices,
            stale_page_indices=stale_page_indices,
            current_pages=current_pages,
            current_shards=current_shards,
        )

    async def get_current_page_summary(
        self,
        *,
        source: PageAlignmentSummaryReadSource,
        page_index: int,
        session: AsyncSession,
    ) -> dict[str, Any] | None:
        summary = await self._fresh_page_summary(
            document_id=source.document_id,
            page_index=page_index,
            session=session,
            source_hashes=source.source_hashes,
        )
        return summary

    async def _fresh_page_summary(
        self,
        *,
        document_id: UUID,
        page_index: int,
        session: AsyncSession,
        source_hashes: AlignmentSourceHashes,
    ) -> dict[str, Any] | None:
        _require_ocr_currentness(
            source_hashes,
            context="page alignment summary read source",
        )
        page = await DocumentAlignmentRepository(session).get_alignment_page(
            document_id=document_id,
            page_index=page_index,
        )
        if page is None:
            return None
        if not self._pages_are_current([page], source_hashes):
            return None
        if _page_summary_is_unmapped(page):
            return None
        _validate_mapped_page_summary(page)
        return {
            "page_index": page.page_index,
            "markdown_start_offset": page.markdown_start_offset,
            "markdown_end_offset": page.markdown_end_offset,
            "markdown_start_line": page.markdown_start_line,
            "markdown_end_line": page.markdown_end_line,
            "confidence": page.confidence,
        }

    def _pages_are_current(
        self,
        pages: list[Any],
        source_hashes: AlignmentSourceHashes,
    ) -> bool:
        if (
            not pages
            or source_hashes.ocr_markdown_sha256 is None
            or source_hashes.ocr_blocks_sha256 is None
        ):
            return False
        return all(
            page.alignment_version == SELECTION_ALIGNMENT_VERSION
            and page.source_ocr_markdown_sha256 == source_hashes.ocr_markdown_sha256
            and page.source_ocr_blocks_sha256 == source_hashes.ocr_blocks_sha256
            and page.source_pdf_sha256 == source_hashes.source_pdf_sha256
            for page in pages
        )

    def _current_pages(
        self,
        pages: list[Any],
        source_hashes: AlignmentSourceHashes,
    ) -> list[Any]:
        return [
            page for page in pages if self._pages_are_current([page], source_hashes)
        ]


def _require_ocr_currentness(
    source_hashes: AlignmentSourceHashes,
    *,
    context: str,
) -> None:
    try:
        source_hashes.require_ocr_currentness(context=context)
    except ValueError as exc:
        raise AlignmentReadSourceOcrNotReadyError(str(exc)) from exc


def _validated_current_page_shards(pages: list[Any]) -> list[dict[str, Any]]:
    shards = []
    for page in pages:
        shard = page.alignment_json
        _validate_current_page_shard(shard, page_index=page.page_index)
        shards.append(shard)
    return shards


def _validate_current_page_shard(
    shard: object,
    *,
    page_index: int,
) -> None:
    if not isinstance(shard, dict):
        raise SelectionAlignmentInvariantError(
            f"current alignment page {page_index} alignment_json must be a mapping"
        )
    lines = shard.get("lines")
    if not isinstance(lines, list):
        raise SelectionAlignmentInvariantError(
            f"current alignment page {page_index} alignment_json.lines must be a list"
        )
    shard_page_index = shard.get("page_index")
    _require_non_bool_int(
        shard_page_index,
        f"current alignment page {page_index} alignment_json.page_index",
    )
    if shard_page_index != page_index:
        raise SelectionAlignmentInvariantError(
            f"current alignment page {page_index} alignment_json.page_index "
            "must match row page_index"
        )
    for line_offset, line in enumerate(lines):
        _validate_alignment_line(line, page_index=page_index, line_offset=line_offset)


def _validate_alignment_line(
    line: object,
    *,
    page_index: int,
    line_offset: int,
) -> None:
    if not isinstance(line, dict):
        raise SelectionAlignmentInvariantError(
            f"current alignment page {page_index} line {line_offset} must be a mapping"
        )
    line_page_index = line.get("page_index")
    _require_non_bool_int(
        line_page_index,
        f"current alignment page {page_index} line {line_offset}.page_index",
    )
    if line_page_index != page_index:
        raise SelectionAlignmentInvariantError(
            f"current alignment page {page_index} line {line_offset}.page_index "
            "must match row page_index"
        )
    for field in ("global_line_index", "block_index", "line_index"):
        if field in line:
            _require_non_bool_int(
                line.get(field),
                f"current alignment page {page_index} line {line_offset}.{field}",
            )
    _require_bbox(
        line.get("bbox_2d"),
        f"current alignment page {page_index} line {line_offset}.bbox_2d",
    )
    if not isinstance(line.get("text"), str) and not isinstance(
        line.get("text_excerpt"), str
    ):
        raise SelectionAlignmentInvariantError(
            f"current alignment page {page_index} line {line_offset} "
            "requires a string text or text_excerpt"
        )
    if "markdown_fragments" in line:
        _validate_alignment_fragments(
            line.get("markdown_fragments"),
            page_index=page_index,
            line_offset=line_offset,
        )


def _validate_alignment_fragments(
    fragments: object,
    *,
    page_index: int,
    line_offset: int,
) -> None:
    if not isinstance(fragments, list):
        raise SelectionAlignmentInvariantError(
            f"current alignment page {page_index} line {line_offset} "
            "markdown_fragments must be a list"
        )
    for fragment_offset, fragment in enumerate(fragments):
        if not isinstance(fragment, dict):
            raise SelectionAlignmentInvariantError(
                f"current alignment page {page_index} line {line_offset} "
                f"fragment {fragment_offset} must be a mapping"
            )
        _validate_fragment_offsets(
            fragment.get("markdown_offsets"),
            page_index=page_index,
            line_offset=line_offset,
            fragment_offset=fragment_offset,
        )
        sentence_indices = fragment.get("sentence_indices")
        if sentence_indices is not None:
            _validate_sentence_indices(
                sentence_indices,
                page_index=page_index,
                line_offset=line_offset,
                fragment_offset=fragment_offset,
            )


def _validate_fragment_offsets(
    offsets: object,
    *,
    page_index: int,
    line_offset: int,
    fragment_offset: int,
) -> None:
    if offsets is None:
        return
    context = (
        f"current alignment page {page_index} line {line_offset} "
        f"fragment {fragment_offset}.markdown_offsets"
    )
    if not isinstance(offsets, dict):
        raise SelectionAlignmentInvariantError(f"{context} must be a mapping")
    start = offsets.get("start")
    end = offsets.get("end")
    if not _is_non_bool_int(start) or not _is_non_bool_int(end):
        raise SelectionAlignmentInvariantError(
            f"{context} must contain integer start and end"
        )
    if start >= end:
        raise SelectionAlignmentInvariantError(f"{context} must satisfy start < end")


def _validate_sentence_indices(
    sentence_indices: object,
    *,
    page_index: int,
    line_offset: int,
    fragment_offset: int,
) -> None:
    context = (
        f"current alignment page {page_index} line {line_offset} "
        f"fragment {fragment_offset}.sentence_indices"
    )
    if not isinstance(sentence_indices, list):
        raise SelectionAlignmentInvariantError(f"{context} must be a list")
    if not all(_is_non_bool_int(sentence_id) for sentence_id in sentence_indices):
        raise SelectionAlignmentInvariantError(
            f"{context} must contain only integer indices"
        )


def _require_bbox(value: object, context: str) -> None:
    if not isinstance(value, list) or len(value) != 4:
        raise SelectionAlignmentInvariantError(
            f"{context} must be a list of four finite numbers"
        )
    if not all(_is_finite_non_bool_number(item) for item in value):
        raise SelectionAlignmentInvariantError(
            f"{context} must be a list of four finite numbers"
        )


def _require_non_bool_int(value: object, context: str) -> None:
    if not _is_non_bool_int(value):
        raise SelectionAlignmentInvariantError(f"{context} must be an integer")


def _is_non_bool_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_non_bool_number(value: object) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _page_summary_is_unmapped(page: Any) -> bool:
    return (
        page.markdown_start_offset is None
        and page.markdown_end_offset is None
        and page.markdown_start_line is None
        and page.markdown_end_line is None
    )


def _validate_mapped_page_summary(page: Any) -> None:
    context = f"current alignment page {page.page_index} summary"
    values = {
        "markdown_start_offset": page.markdown_start_offset,
        "markdown_end_offset": page.markdown_end_offset,
        "markdown_start_line": page.markdown_start_line,
        "markdown_end_line": page.markdown_end_line,
    }
    if not all(value is not None for value in values.values()):
        raise SelectionAlignmentInvariantError(
            f"{context} requires complete markdown offsets and line bounds"
        )
    for field, value in values.items():
        if not _is_non_bool_int(value):
            raise SelectionAlignmentInvariantError(f"{context}.{field} must be an int")
    if page.markdown_start_offset >= page.markdown_end_offset:
        raise SelectionAlignmentInvariantError(
            f"{context} requires markdown_start_offset < markdown_end_offset"
        )
    if page.markdown_start_line > page.markdown_end_line:
        raise SelectionAlignmentInvariantError(
            f"{context} requires markdown_start_line <= markdown_end_line"
        )
    if page.confidence not in {"high", "medium"}:
        raise SelectionAlignmentInvariantError(
            f"{context}.confidence must be high or medium"
        )


class _PageShardProducer:
    def __init__(
        self,
        *,
        document_id: str,
        source: AlignmentSourceSnapshot,
    ) -> None:
        self._document_id = document_id
        self._source = source
        self._queue: queue.Queue[SelectionAlignmentPageShard | BaseException | None] = (
            queue.Queue(maxsize=2)
        )
        self._stop = threading.Event()
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        self._task = asyncio.create_task(asyncio.to_thread(self._produce))

    async def next(self) -> SelectionAlignmentPageShard | None:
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
            for shard in iter_selection_alignment_page_shards(
                document_id=self._document_id,
                source=self._source,
            ):
                if self._stop.is_set():
                    break
                self._put(strip_nul_chars(shard))
        except BaseException as exc:  # pragma: no cover - defensive producer bridge
            self._put(exc)
        finally:
            self._put(None)

    def _put(self, item: SelectionAlignmentPageShard | BaseException | None) -> None:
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
