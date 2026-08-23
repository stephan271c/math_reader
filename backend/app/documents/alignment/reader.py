"""Serve current app-owned document alignment page shards.

Stored rows cache doc-processing shard JSON. The app serves a row only when its
alignment version and source hashes still match the current document artifacts.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, cast
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.documents.repositories.alignment import (
    DocumentAlignmentRepository,
)
from app.documents.alignment.sources import (
    AlignmentReadSource,
)
from doc_processing.selection.alignment import (
    ALIGNMENT_VERSION,
    AlignmentPageShard,
)
from doc_processing.selection.shards import (
    AlignmentShardInvariantError,
    AlignmentPageShardJson,
    SelectionAlignmentIndex,
)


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
    def pipeline_generation_id(self) -> UUID: ...

    @property
    def ocr_revision(self) -> int: ...


class _StoredAlignmentPageRow(_AlignmentCurrentnessRow, Protocol):
    @property
    def page_index(self) -> int: ...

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


class AlignmentIndexReader:
    """Read only format- and source-current alignment cache rows."""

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

    async def require_current_document_alignment_index(
        self,
        *,
        source: AlignmentReadSource,
        session: AsyncSession,
    ) -> SelectionAlignmentIndex:
        """Load one complete current document alignment and build one span index."""

        return await self.require_current_alignment_index(
            source=source,
            page_indices={page.page_index for page in source.pdf_line_index.pages},
            session=session,
        )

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
                expected_generation_id=source.pipeline_generation_id,
                expected_ocr_revision=source.ocr_revision,
            ),
        )
        # Classify each stored row once. Only version/hash-compatible rows are
        # hydrated; stale malformed JSON remains unavailable cache data.
        stored_page_indices: set[int] = set()
        stale_page_indices: list[int] = []
        current_shards: list[AlignmentPageShard] = []
        for page in stored_pages:
            stored_page_indices.add(page.page_index)
            if self._page_is_current(page, source):
                current_shards.append(_shard_from_page(page, source=source))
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

    def _page_is_current(
        self,
        page: _AlignmentCurrentnessRow,
        source: AlignmentReadSource,
    ) -> bool:
        """Check persisted compatibility against the shard format and artifacts."""

        return (
            page.alignment_version == ALIGNMENT_VERSION
            and page.pipeline_generation_id == source.pipeline_generation_id
            and page.ocr_revision == source.ocr_revision
        )


def _shard_from_page(
    page: _StoredAlignmentPageRow,
    *,
    source: AlignmentReadSource,
) -> AlignmentPageShard:
    """Mechanically hydrate a current DB row into immutable typed lines."""

    try:
        return AlignmentPageShard.from_stored_fields(
            page_index=page.page_index,
            alignment_version=page.alignment_version,
            pipeline_generation_id=page.pipeline_generation_id,
            ocr_revision=page.ocr_revision,
            alignment_json=page.alignment_json,
            pdf_line_index=source.pdf_line_index,
            markdown_text=source.ocr_markdown,
        )
    except (AlignmentShardInvariantError, TypeError, ValueError) as exc:
        raise AlignmentInvariantError(str(exc)) from exc
