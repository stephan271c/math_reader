"""Strict alignment shard availability tests."""

from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import doc_processing.selection.shards as alignment_shards
from app.documents.alignment.reader import (
    AlignmentIndexReader,
    AlignmentInvariantError,
    AlignmentUnavailableError,
)
from app.documents.alignment.sources import AlignmentReadSource
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentAlignmentPage, DocumentArtifact
from tests.app.documents.alignment.factories import (
    current_alignment_page,
    valid_pdf_line_index,
)

_GENERATION_ID = UUID("00000000-0000-4000-8000-000000000002")


async def test_require_current_page_shards_allows_empty_page_indices(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    source = _selection_read_source(uuid4())

    async with session_factory() as session:
        result = await AlignmentIndexReader().require_current_page_shards(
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
        result = await AlignmentIndexReader().require_current_alignment_index(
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
            await AlignmentIndexReader().require_current_page_shards(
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
                    "mappings": [
                        {
                            "markdown_start": 0,
                            "markdown_end": 16,
                            "global_pdf_line_index": None,
                            "page_index": 0,
                            "inferred_bbox": [0.0, 0.0, 100.0],
                        }
                    ],
                },
            )
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(AlignmentInvariantError, match="inferred_bbox"):
            await AlignmentIndexReader().require_current_page_shards(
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
        result = await AlignmentIndexReader().require_current_page_shards(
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
            await AlignmentIndexReader().get_current_page_shards(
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
            replacement_json = {"mappings": []}
            stored_page.alignment_json = replacement_json
            await writing_session.commit()

        assert cached_page.alignment_json == original_json
        result = await AlignmentIndexReader().get_current_page_shards(
            source=_selection_read_source(document_id),
            page_indices={0},
            session=reading_session,
        )

    assert result == [replacement_json]


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("version", 3, r"only mappings"),
        ("alignment_policy_id", "unknown-policy-v1", r"only mappings"),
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
            await AlignmentIndexReader().require_current_page_shards(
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
        result = await AlignmentIndexReader().require_current_alignment_index(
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


async def test_current_alignment_hydration_enforces_markdown_bounds(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    markdown_text = "Short."
    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=_GENERATION_ID,
            title="Out-of-bounds Current Alignment",
            original_filename="out-of-bounds-current-alignment.pdf",
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        session.add(DocumentArtifact(document_id=document.id, ocr_revision=0))
        source = _selection_read_source(document.id, markdown_text=markdown_text)
        session.add(
            current_alignment_page(
                document_id=document.id,
                pipeline_generation_id=source.pipeline_generation_id,
                alignment_json={
                    "mappings": [
                        {
                            "markdown_start": 0,
                            "markdown_end": len(markdown_text) + 1,
                            "global_pdf_line_index": 0,
                        }
                    ]
                },
            )
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(AlignmentInvariantError, match="exceeds OCR Markdown"):
            await AlignmentIndexReader().require_current_alignment_index(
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
        ocr_revision=page.ocr_revision,
        pdf_line_index=valid_pdf_line_index(),
        alignment_json=decoded_json,
        markdown_text="Mapped markdown.",
    )
    index = alignment_shards.SelectionAlignmentIndex.from_page_shards((shard,))

    decoded_json["mappings"][0]["markdown_end"] = 1

    assert index.lines[0].text == "Mapped markdown."
    assert index.lines[0].markdown_fragments[0].markdown_end == 16


async def test_require_current_page_shards_raises_for_malformed_current_page_json(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=_GENERATION_ID,
            title="Corrupt Current Alignment",
            original_filename="corrupt-current-alignment.pdf",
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
            await AlignmentIndexReader().require_current_page_shards(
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
            await AlignmentIndexReader().require_current_alignment_index(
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
                    "mappings": [
                        {
                            "markdown_start": 0,
                            "markdown_end": 16,
                            "global_pdf_line_index": 99,
                        }
                    ]
                },
            )
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(AlignmentInvariantError, match="missing canonical PDF line"):
            await AlignmentIndexReader().require_current_page_shards(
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
        pdf_line_index=valid_pdf_line_index(2),
    )


async def _call_required_current_alignment_method(
    method_name: str,
    *,
    source: AlignmentReadSource,
    page_indices: set[int],
    session: AsyncSession,
) -> object:
    service = AlignmentIndexReader()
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


async def test_repeated_document_reads_observe_same_revision_rebuild_and_deletion(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    from app.documents.repositories.alignment import DocumentAlignmentRepository

    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=_GENERATION_ID,
            title="Repeated alignment reads",
            original_filename="repeated-alignment.pdf",
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        source = AlignmentReadSource(
            document_id=document.id,
            pipeline_generation_id=_GENERATION_ID,
            ocr_revision=0,
            ocr_markdown="Mapped markdown.",
            pdf_line_index=valid_pdf_line_index(),
        )
        session.add(DocumentArtifact(document_id=document.id, ocr_revision=0))
        session.add(
            current_alignment_page(
                document_id=document.id,
                pipeline_generation_id=_GENERATION_ID,
            )
        )
        await session.commit()

    reader = AlignmentIndexReader()
    async with session_factory() as session:
        original = await reader.require_current_document_alignment_index(
            source=source,
            session=session,
        )

    async with session_factory() as session:
        repository = DocumentAlignmentRepository(session)
        previous = await repository.get_alignment_page(
            document_id=source.document_id,
            page_index=0,
        )
        assert previous is not None
        previous_build = previous.alignment_build_id
        replacements = await repository.replace_alignment_pages(
            document_id=source.document_id,
            shards=[
                alignment_shards.AlignmentPageShard(
                    page_index=0,
                    alignment_json={
                        "mappings": [
                            {
                                "markdown_start": 7,
                                "markdown_end": 16,
                                "global_pdf_line_index": 0,
                            }
                        ]
                    },
                    pipeline_generation_id=_GENERATION_ID,
                    ocr_revision=0,
                    pdf_line_index=source.pdf_line_index,
                    markdown_text=source.ocr_markdown,
                )
            ],
        )
        assert replacements[0].alignment_build_id != previous_build
        await session.commit()

    async with session_factory() as session:
        rebuilt = await reader.require_current_document_alignment_index(
            source=source,
            session=session,
        )
    assert (
        original.lines_for_page(0)[0].markdown_fragments[0].text == "Mapped markdown."
    )
    assert rebuilt.lines_for_page(0)[0].markdown_fragments[0].text == "markdown."

    async with session_factory() as session:
        await DocumentAlignmentRepository(session).delete_alignment_pages(
            document_id=source.document_id,
        )
        await session.commit()
    async with session_factory() as session:
        with pytest.raises(AlignmentUnavailableError) as error:
            await reader.require_current_document_alignment_index(
                source=source,
                session=session,
            )
    assert error.value.details["missing_page_indices"] == [0]
