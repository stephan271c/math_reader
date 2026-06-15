from __future__ import annotations

import asyncio
from dataclasses import dataclass
import logging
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
from doc_processing.layout.bbox_index import OcrBlocksPayload
from doc_processing.selection.alignment import (
    SELECTION_ALIGNMENT_VERSION,
    SelectionAlignmentPageShard,
    iter_selection_alignment_page_shards,
)
from doc_processing.selection.source_hashes import (
    SourceHashes,
    build_alignment_source_hashes,
)

logger = logging.getLogger(__name__)


def _source_hashes_for_rebuild(source: AlignmentRebuildSource) -> SourceHashes:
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
    return build_alignment_source_hashes(
        markdown_text=source.markdown_text,
        ocr_blocks=source.ocr_blocks,
        source_pdf=source.source_pdf,
    )


@dataclass(frozen=True)
class AlignmentRebuildResult:
    rebuilt: bool
    error_type: str | None = None
    error_message: str | None = None

    def __bool__(self) -> bool:
        return self.rebuilt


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
        source_hashes = _source_hashes_for_rebuild(source)
        return await self._rebuild_all_alignment_pages_from_valid_source(
            source=source,
            source_hashes=source_hashes,
            session=session,
            commit_on_rebuild=commit_on_rebuild,
        )

    async def _rebuild_all_alignment_pages_from_valid_source(
        self,
        *,
        source: AlignmentRebuildSource,
        source_hashes: SourceHashes,
        session: AsyncSession,
        commit_on_rebuild: bool,
    ) -> AlignmentRebuildResult:
        alignment_pages = DocumentAlignmentRepository(session)
        produced_any = False
        producer: _PageShardProducer | None = None

        try:
            producer = _PageShardProducer(
                document_id=str(source.document_id),
                markdown_text=source.markdown_text,
                ocr_blocks=source.ocr_blocks,
                source_pdf=source.source_pdf,
                source_hashes=source_hashes,
            )
            async with session.begin_nested():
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

            if commit_on_rebuild:
                await session.commit()
            return AlignmentRebuildResult(rebuilt=produced_any)
        except Exception as exc:
            if producer is not None:
                producer.stop()
            logger.warning(
                "Failed to rebuild selection alignment pages for document %s",
                source.document_id,
                exc_info=True,
            )
            if commit_on_rebuild:
                await session.rollback()
            return AlignmentRebuildResult(
                rebuilt=False,
                error_type=type(exc).__name__,
                error_message=str(exc),
            )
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

        source_hashes = _source_hashes_for_rebuild(source)
        artifact = await DocumentArtifactRepository(
            session
        ).update_artifact_source_hashes(
            document_id=document_id,
            source_hashes=source_hashes,
        )
        if artifact is None:
            raise AlignmentReadSourceOcrNotReadyError(
                f"alignment rebuild source requires a document artifact for {document_id}"
            )

        return await self._rebuild_all_alignment_pages_from_valid_source(
            source=source,
            source_hashes=source_hashes,
            session=session,
            commit_on_rebuild=commit_on_rebuild,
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

        alignment_pages = DocumentAlignmentRepository(session)
        stored_pages = await alignment_pages.list_alignment_pages(
            document_id=source.document_id,
            page_indices=sorted(page_indices),
        )
        if len(stored_pages) == len(page_indices) and self._pages_are_current(
            stored_pages,
            source.source_hashes,
        ):
            return [page.alignment_json for page in stored_pages]
        return []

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
        source_hashes: dict[str, str | None],
    ) -> dict[str, Any] | None:
        page = await DocumentAlignmentRepository(session).get_alignment_page(
            document_id=document_id,
            page_index=page_index,
        )
        if page is None:
            return None
        if not self._pages_are_current([page], source_hashes):
            return None
        if page.markdown_start_line is None or page.markdown_end_line is None:
            return None
        return {
            "page_index": page.page_index,
            "markdown_start_offset": page.markdown_start_offset,
            "markdown_end_offset": page.markdown_end_offset,
            "markdown_start_line": page.markdown_start_line,
            "markdown_end_line": page.markdown_end_line,
            "confidence": page.confidence or "medium",
        }

    def _pages_are_current(
        self,
        pages: list[Any],
        source_hashes: dict[str, str | None],
    ) -> bool:
        if (
            not pages
            or source_hashes.get("ocr_markdown_sha256") is None
            or source_hashes.get("ocr_blocks_sha256") is None
        ):
            return False
        return all(
            page.alignment_version == SELECTION_ALIGNMENT_VERSION
            and page.source_ocr_markdown_sha256 == source_hashes["ocr_markdown_sha256"]
            and page.source_ocr_blocks_sha256 == source_hashes["ocr_blocks_sha256"]
            and page.source_pdf_sha256 == source_hashes["source_pdf_sha256"]
            for page in pages
        )


class _PageShardProducer:
    def __init__(
        self,
        *,
        document_id: str,
        markdown_text: str,
        ocr_blocks: OcrBlocksPayload,
        source_pdf: bytes | None,
        source_hashes: SourceHashes,
    ) -> None:
        self._document_id = document_id
        self._markdown_text = markdown_text
        self._ocr_blocks = ocr_blocks
        self._source_pdf = source_pdf
        self._source_hashes = source_hashes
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
                markdown_text=self._markdown_text,
                ocr_blocks=self._ocr_blocks,
                source_pdf=self._source_pdf,
                source_hashes=self._source_hashes,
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
