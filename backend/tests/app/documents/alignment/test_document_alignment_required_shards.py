"""Strict alignment shard availability tests."""

from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import doc_processing.selection.shards as alignment_shards
from app.documents.alignment.service import (
    AlignmentIndexService,
    AlignmentInvariantError,
    AlignmentUnavailableError,
)
from app.documents.alignment.sources import AlignmentReadSource
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentAlignmentPage, DocumentArtifact
from tests.app.documents.alignment.factories import (
    current_alignment_page,
    valid_alignment_line_json,
)

_GENERATION_ID = UUID("00000000-0000-4000-8000-000000000002")


async def test_require_current_page_shards_allows_empty_page_indices(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    source = _selection_read_source(uuid4())

    async with session_factory() as session:
        result = await AlignmentIndexService().require_current_page_shards(
            source=source,
            page_indices=set(),
            session=session,
        )

    assert result == []


async def test_require_current_alignment_index_allows_empty_page_indices(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    source = _selection_read_source(uuid4())

    async with session_factory() as session:
        result = await AlignmentIndexService().require_current_alignment_index(
            source=source,
            page_indices=set(),
            session=session,
        )

    assert result.lines == ()


@pytest.mark.parametrize(
    "method_name",
    ["require_current_page_shards", "require_current_alignment_index"],
)
async def test_required_current_alignment_wrappers_raise_for_missing_pages(
    session_factory: async_sessionmaker[AsyncSession],
    method_name: str,
) -> None:
    source = _selection_read_source(uuid4())

    async with session_factory() as session:
        with pytest.raises(AlignmentUnavailableError) as exc_info:
            await _call_required_current_alignment_method(
                method_name,
                source=source,
                page_indices={0},
                session=session,
            )

    assert exc_info.value.details == {
        "requested_page_indices": [0],
        "missing_page_indices": [0],
        "stale_page_indices": [],
    }


async def test_require_current_page_shards_raises_for_partial_coverage(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=_GENERATION_ID,
            title="Partial Alignment",
            original_filename="partial-alignment.pdf",
            file_size=3,
            checksum_sha256="c" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        session.add(DocumentArtifact(document_id=document.id, ocr_revision=0))
        source = _selection_read_source(document.id)
        session.add(
            current_alignment_page(
                document_id=document.id,
                page_index=0,
                pipeline_generation_id=source.pipeline_generation_id,
            )
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(AlignmentUnavailableError) as exc_info:
            await AlignmentIndexService().require_current_page_shards(
                source=source,
                page_indices={0, 1},
                session=session,
            )

    assert exc_info.value.details == {
        "requested_page_indices": [0, 1],
        "missing_page_indices": [1],
        "stale_page_indices": [],
    }


async def test_require_current_page_shards_validates_current_rows_before_partial_miss(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=_GENERATION_ID,
            title="Partial Corrupt Alignment",
            original_filename="partial-corrupt-alignment.pdf",
            file_size=3,
            checksum_sha256="9" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        session.add(DocumentArtifact(document_id=document.id, ocr_revision=0))
        source = _selection_read_source(document.id)
        session.add(
            current_alignment_page(
                document_id=document.id,
                page_index=0,
                pipeline_generation_id=source.pipeline_generation_id,
                alignment_json={
                    "page_index": 0,
                    "lines": [
                        {
                            **valid_alignment_line_json(),
                            "bbox_2d": [0.0, 0.0, 100.0],
                        }
                    ],
                },
            )
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(AlignmentInvariantError, match="bbox_2d"):
            await AlignmentIndexService().require_current_page_shards(
                source=source,
                page_indices={0, 1},
                session=session,
            )


@pytest.mark.parametrize(
    "method_name",
    ["require_current_page_shards", "require_current_alignment_index"],
)
async def test_required_current_alignment_wrappers_raise_for_stale_pages(
    session_factory: async_sessionmaker[AsyncSession],
    method_name: str,
) -> None:
    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=_GENERATION_ID,
            title="Stale Alignment",
            original_filename="stale-alignment.pdf",
            file_size=3,
            checksum_sha256="d" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        session.add(DocumentArtifact(document_id=document.id, ocr_revision=0))
        source = _selection_read_source(document.id)
        stale_generation_id = uuid4()
        session.add(
            current_alignment_page(
                document_id=document.id,
                page_index=0,
                pipeline_generation_id=stale_generation_id,
            )
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(AlignmentUnavailableError) as exc_info:
            await _call_required_current_alignment_method(
                method_name,
                source=source,
                page_indices={0},
                session=session,
            )

    assert exc_info.value.details == {
        "requested_page_indices": [0],
        "missing_page_indices": [],
        "stale_page_indices": [0],
    }


async def test_require_current_page_shards_returns_current_page_json(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=_GENERATION_ID,
            title="Current Alignment",
            original_filename="current-alignment.pdf",
            file_size=3,
            checksum_sha256="e" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        session.add(DocumentArtifact(document_id=document.id, ocr_revision=0))
        source = _selection_read_source(document.id)
        page = current_alignment_page(
            document_id=document.id,
            page_index=0,
            pipeline_generation_id=source.pipeline_generation_id,
        )
        session.add(page)
        expected_json = page.alignment_json
        await session.commit()

    async with session_factory() as session:
        result = await AlignmentIndexService().require_current_page_shards(
            source=source,
            page_indices={0},
            session=session,
        )

    assert result == [expected_json]


async def test_alignment_read_rejects_pages_after_same_generation_ocr_republication(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=_GENERATION_ID,
            title="Republished OCR",
            original_filename="republished-ocr.pdf",
            file_size=3,
            checksum_sha256="1" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        document_id = document.id
        session.add(DocumentArtifact(document_id=document_id, ocr_revision=0))
        source = _selection_read_source(document_id)
        session.add(
            current_alignment_page(
                document_id=document_id,
                page_index=0,
                pipeline_generation_id=_GENERATION_ID,
            )
        )
        await session.commit()

    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        artifact.ocr_revision = 1
        await session.commit()

    async with session_factory() as session:
        assert (
            await AlignmentIndexService().get_current_page_shards(
                source=source,
                page_indices={0},
                session=session,
            )
            == []
        )


async def test_alignment_read_refreshes_an_identity_mapped_page(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=_GENERATION_ID,
            title="Identity map refresh",
            original_filename="identity-map-refresh.pdf",
            file_size=3,
            checksum_sha256="2" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        document_id = document.id
        session.add(DocumentArtifact(document_id=document_id, ocr_revision=0))
        page = current_alignment_page(
            document_id=document_id,
            page_index=0,
            pipeline_generation_id=_GENERATION_ID,
        )
        session.add(page)
        await session.commit()

    async with session_factory() as reading_session:
        cached_page = await reading_session.get(
            DocumentAlignmentPage,
            (document_id, 0),
        )
        assert cached_page is not None
        original_json = cached_page.alignment_json

        async with session_factory() as writing_session:
            stored_page = await writing_session.get(
                DocumentAlignmentPage,
                (document_id, 0),
            )
            assert stored_page is not None
            replacement_json = {**stored_page.alignment_json, "replacement": True}
            stored_page.alignment_json = replacement_json
            await writing_session.commit()

        assert cached_page.alignment_json == original_json
        result = await AlignmentIndexService().get_current_page_shards(
            source=_selection_read_source(document_id),
            page_indices={0},
            session=reading_session,
        )

    assert result == [replacement_json]


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("version", 3, r"alignment_json.version"),
        ("alignment_policy_id", "unknown-policy-v1", r"alignment_policy_id"),
        (
            "alignment_policy_provenance_version",
            0,
            r"alignment_policy_provenance_version",
        ),
        ("normalization_profile_id", "wrong-profile", r"normalization_profile_id"),
        ("pdf_line_index_version", 1, r"pdf_line_index_version"),
    ],
)
async def test_current_page_shard_rejects_stale_or_mismatched_policy_metadata(
    session_factory: async_sessionmaker[AsyncSession],
    field: str,
    value: object,
    match: str,
) -> None:
    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=_GENERATION_ID,
            title="Mismatched Policy Metadata",
            original_filename="mismatched-policy-metadata.pdf",
            file_size=3,
            checksum_sha256="4" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        session.add(DocumentArtifact(document_id=document.id, ocr_revision=0))
        source = _selection_read_source(document.id)
        session.add(
            current_alignment_page(
                document_id=document.id,
                page_index=0,
                pipeline_generation_id=source.pipeline_generation_id,
                alignment_json={field: value},
            )
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(AlignmentInvariantError, match=match):
            await AlignmentIndexService().require_current_page_shards(
                source=source,
                page_indices={0},
                session=session,
            )


async def test_require_current_alignment_index_returns_typed_current_lines(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=_GENERATION_ID,
            title="Current Alignment Index",
            original_filename="current-alignment-index.pdf",
            file_size=3,
            checksum_sha256="e" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        session.add(DocumentArtifact(document_id=document.id, ocr_revision=0))
        source = _selection_read_source(document.id)
        session.add(
            current_alignment_page(
                document_id=document.id,
                page_index=0,
                pipeline_generation_id=source.pipeline_generation_id,
            )
        )
        await session.commit()

    async with session_factory() as session:
        result = await AlignmentIndexService().require_current_alignment_index(
            source=source,
            page_indices={0},
            session=session,
        )

    assert len(result.lines) == 1
    line = result.lines[0]
    assert line.page_index == 0
    assert line.global_line_index == 0
    assert line.markdown_fragments[0].markdown_start == 0
    assert line.markdown_fragments[0].markdown_end == 16


async def test_require_current_alignment_index_hydrates_each_line_once(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=_GENERATION_ID,
            title="Single-pass Alignment Index",
            original_filename="single-pass-alignment-index.pdf",
            file_size=3,
            checksum_sha256="1" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        session.add(DocumentArtifact(document_id=document.id, ocr_revision=0))
        source = _selection_read_source(document.id)
        session.add(
            current_alignment_page(
                document_id=document.id,
                pipeline_generation_id=source.pipeline_generation_id,
            )
        )
        await session.commit()

    original_parser = alignment_shards.parse_alignment_line_read_model
    parsed_contexts: list[str] = []

    def counting_parser(*args: Any, **kwargs: Any):
        parsed_contexts.append(kwargs["line_context"])
        return original_parser(*args, **kwargs)

    monkeypatch.setattr(
        alignment_shards,
        "parse_alignment_line_read_model",
        counting_parser,
    )

    async with session_factory() as session:
        await AlignmentIndexService().require_current_alignment_index(
            source=source,
            page_indices={0},
            session=session,
        )

    assert parsed_contexts == ["current alignment page 0 line 0"]


async def test_current_page_classification_checks_each_stored_row_once(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=_GENERATION_ID,
            title="Single-pass Currentness",
            original_filename="single-pass-currentness.pdf",
            file_size=3,
            checksum_sha256="2" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        session.add(DocumentArtifact(document_id=document.id, ocr_revision=0))
        source = _selection_read_source(document.id)
        session.add(
            current_alignment_page(
                document_id=document.id,
                page_index=0,
                pipeline_generation_id=source.pipeline_generation_id,
            )
        )
        session.add(
            current_alignment_page(
                document_id=document.id,
                page_index=1,
                pipeline_generation_id=source.pipeline_generation_id,
                alignment_version=0,
                alignment_json=[],
            )
        )
        await session.commit()

    original_check = AlignmentIndexService._page_is_current
    checked_pages: list[int] = []

    def counting_check(self, page, source_hashes):
        checked_pages.append(page.page_index)
        return original_check(self, page, source_hashes)

    monkeypatch.setattr(AlignmentIndexService, "_page_is_current", counting_check)

    async with session_factory() as session:
        with pytest.raises(AlignmentUnavailableError):
            await AlignmentIndexService().require_current_alignment_index(
                source=source,
                page_indices={0, 1},
                session=session,
            )

    assert checked_pages == [0, 1]


async def test_current_alignment_hydration_enforces_markdown_bounds(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    markdown_text = "Short."
    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=_GENERATION_ID,
            title="Out-of-bounds Current Alignment",
            original_filename="out-of-bounds-current-alignment.pdf",
            file_size=3,
            checksum_sha256="3" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        session.add(DocumentArtifact(document_id=document.id, ocr_revision=0))
        source = _selection_read_source(document.id, markdown_text=markdown_text)
        line = valid_alignment_line_json()
        line["markdown_fragments"] = [
            {"markdown_offsets": {"start": 0, "end": len(markdown_text) + 1}}
        ]
        session.add(
            current_alignment_page(
                document_id=document.id,
                pipeline_generation_id=source.pipeline_generation_id,
                markdown_end_offset=len(markdown_text) + 1,
                alignment_json={"lines": [line]},
            )
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(AlignmentInvariantError, match="markdown length"):
            await AlignmentIndexService().require_current_alignment_index(
                source=source,
                page_indices={0},
                session=session,
            )


def test_mutating_decoded_json_does_not_mutate_hydrated_alignment_lines() -> None:
    pipeline_generation_id = uuid4()
    page = current_alignment_page(
        document_id=uuid4(),
        pipeline_generation_id=pipeline_generation_id,
    )
    decoded_json = page.alignment_json
    shard = alignment_shards.AlignmentPageShard.from_stored_fields(
        page_index=page.page_index,
        alignment_version=page.alignment_version,
        pipeline_generation_id=page.pipeline_generation_id,
        pdf_line_count=page.pdf_line_count,
        mapped_line_count=page.mapped_line_count,
        markdown_start_offset=page.markdown_start_offset,
        markdown_end_offset=page.markdown_end_offset,
        markdown_start_line=page.markdown_start_line,
        markdown_end_line=page.markdown_end_line,
        confidence=page.confidence,
        alignment_json=decoded_json,
        markdown_text="Mapped markdown.",
    )
    index = alignment_shards.SelectionAlignmentIndex.from_page_shards((shard,))

    decoded_json["lines"][0]["text"] = "Mutated after hydration."

    assert index.lines[0].text == "Mapped markdown."


def test_current_row_ignores_redundant_generation_in_legacy_json() -> None:
    page = current_alignment_page(document_id=uuid4())
    decoded_json = {
        **page.alignment_json,
        "pipeline_generation_id": str(uuid4()),
    }

    shard = alignment_shards.AlignmentPageShard.from_stored_fields(
        page_index=page.page_index,
        alignment_version=page.alignment_version,
        pipeline_generation_id=page.pipeline_generation_id,
        pdf_line_count=page.pdf_line_count,
        mapped_line_count=page.mapped_line_count,
        markdown_start_offset=page.markdown_start_offset,
        markdown_end_offset=page.markdown_end_offset,
        markdown_start_line=page.markdown_start_line,
        markdown_end_line=page.markdown_end_line,
        confidence=page.confidence,
        alignment_json=decoded_json,
        markdown_text="Mapped markdown.",
    )

    assert shard.pipeline_generation_id == page.pipeline_generation_id
    assert shard.lines[0].text == "Mapped markdown."


async def test_require_current_page_shards_raises_for_malformed_current_page_json(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=_GENERATION_ID,
            title="Corrupt Current Alignment",
            original_filename="corrupt-current-alignment.pdf",
            file_size=3,
            checksum_sha256="f" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        session.add(DocumentArtifact(document_id=document.id, ocr_revision=0))
        source = _selection_read_source(document.id)
        session.add(
            current_alignment_page(
                document_id=document.id,
                page_index=0,
                pipeline_generation_id=source.pipeline_generation_id,
                alignment_json={"lines": [{"page_index": 0}]},
            )
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(AlignmentInvariantError):
            await AlignmentIndexService().require_current_page_shards(
                source=source,
                page_indices={0},
                session=session,
            )


async def test_require_current_alignment_index_raises_for_malformed_current_page_json(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=_GENERATION_ID,
            title="Corrupt Current Alignment Index",
            original_filename="corrupt-current-alignment-index.pdf",
            file_size=3,
            checksum_sha256="f" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        session.add(DocumentArtifact(document_id=document.id, ocr_revision=0))
        source = _selection_read_source(document.id)
        session.add(
            current_alignment_page(
                document_id=document.id,
                page_index=0,
                pipeline_generation_id=source.pipeline_generation_id,
                alignment_json={"lines": [{"page_index": 0}]},
            )
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(AlignmentInvariantError):
            await AlignmentIndexService().require_current_alignment_index(
                source=source,
                page_indices={0},
                session=session,
            )


async def test_require_current_page_shards_requires_pdf_line_identity_fields(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=_GENERATION_ID,
            title="Incomplete Current Alignment Line",
            original_filename="incomplete-current-alignment-line.pdf",
            file_size=3,
            checksum_sha256="7" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        session.add(DocumentArtifact(document_id=document.id, ocr_revision=0))
        source = _selection_read_source(document.id)
        line = valid_alignment_line_json()
        del line["global_line_index"]
        session.add(
            current_alignment_page(
                document_id=document.id,
                page_index=0,
                pipeline_generation_id=source.pipeline_generation_id,
                alignment_json={"lines": [line]},
            )
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(AlignmentInvariantError, match="global_line_index"):
            await AlignmentIndexService().require_current_page_shards(
                source=source,
                page_indices={0},
                session=session,
            )


def _selection_read_source(
    document_id: Any,
    *,
    markdown_text: str = "Mapped markdown.",
) -> AlignmentReadSource:
    return AlignmentReadSource(
        ocr_revision=0,
        document_id=document_id,
        ocr_markdown=markdown_text,
        pipeline_generation_id=_GENERATION_ID,
    )


async def _call_required_current_alignment_method(
    method_name: str,
    *,
    source: AlignmentReadSource,
    page_indices: set[int],
    session: AsyncSession,
) -> object:
    service = AlignmentIndexService()
    if method_name == "require_current_page_shards":
        return await service.require_current_page_shards(
            source=source,
            page_indices=page_indices,
            session=session,
        )
    if method_name == "require_current_alignment_index":
        return await service.require_current_alignment_index(
            source=source,
            page_indices=page_indices,
            session=session,
        )
    raise AssertionError(f"unknown alignment method {method_name!r}")
