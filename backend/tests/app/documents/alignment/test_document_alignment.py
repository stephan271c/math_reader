"""Alignment index service tests.

Scenario map:
- page shard production lifecycle;
- source-hash currentness/build ownership remains in AlignmentIndexService.
"""

from __future__ import annotations

import hashlib
from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy import inspect
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.documents.alignment.service import AlignmentIndexService
from app.documents.alignment.sources import (
    AlignmentPageBuildSource,
    AlignmentSourceInvariantError,
    AlignmentSourceOcrNotReadyError,
    PageAlignmentSummaryReadSource,
    AlignmentReadSource,
    page_alignment_summary_read_source_from_document,
    alignment_read_source_from_document,
)
from app.documents.repositories.artifacts import set_artifact_source_hashes
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.documents.repositories.documents import DocumentsRepository
from doc_processing.selection.alignment import AlignmentPageShard
from doc_processing.layout.ocr_content import CanonicalOcrContent
from doc_processing.layout.pdf_line_index import (
    PDF_LINE_INDEX_VERSION,
    build_pdf_line_index,
)
from doc_processing.selection.source_hashes import (
    ArtifactSourceDigests,
    AlignmentSourceHashes,
    AlignmentSourceSnapshot,
    build_alignment_source_hashes,
    build_artifact_source_digest_update,
    compute_ocr_markdown_sha256,
)
from tests.alignment_fixtures import alignment_source_fixture
from tests.app.documents.alignment.factories import (
    current_alignment_source_hashes,
)


def _selection_source(
    document_id: Any,
    *,
    source_hashes: AlignmentSourceHashes | None = None,
    markdown_text: str = "Mapped markdown.",
) -> AlignmentReadSource:
    return AlignmentReadSource(
        document_id=document_id,
        ocr_markdown=markdown_text,
        source_hashes=source_hashes or current_alignment_source_hashes(markdown_text),
    )


def _summary_source(
    document_id: Any,
    *,
    source_hashes: AlignmentSourceHashes | None = None,
) -> PageAlignmentSummaryReadSource:
    return PageAlignmentSummaryReadSource(
        document_id=document_id,
        source_hashes=source_hashes or current_alignment_source_hashes(),
    )


async def test_get_current_page_shards_allows_empty_page_indices_without_artifact(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    source = _selection_source(uuid4())

    async with session_factory() as session:
        result = await AlignmentIndexService().get_current_page_shards(
            source=source,
            page_indices=set(),
            session=session,
        )

    assert result == []


def test_alignment_source_hashes_require_current_ocr_hashes() -> None:
    with pytest.raises(ValueError, match="ocr_markdown_sha256"):
        AlignmentSourceHashes(
            ocr_markdown_sha256=None,
            ocr_blocks_sha256=None,
            source_pdf_sha256=None,  # type: ignore[arg-type]
        )


def test_alignment_source_hashes_require_current_ocr_blocks_hash() -> None:
    with pytest.raises(ValueError, match="ocr_blocks_sha256"):
        AlignmentSourceHashes(
            ocr_markdown_sha256="a" * 64,
            ocr_blocks_sha256=None,
            source_pdf_sha256=None,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("ocr_markdown_sha256", "match"),
    [
        ("a" * 63, "ocr_markdown_sha256"),
        ("z" * 64, "ocr_markdown_sha256"),
    ],
)
def test_alignment_source_hashes_reject_invalid_ocr_markdown_digest(
    ocr_markdown_sha256: str,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        AlignmentSourceHashes(
            ocr_markdown_sha256=ocr_markdown_sha256,
            ocr_blocks_sha256="b" * 64,
            source_pdf_sha256="c" * 64,
        )


def test_build_alignment_source_hashes_requires_canonical_content_and_pdf() -> None:
    valid_source = alignment_source_fixture()
    content = CanonicalOcrContent.from_admitted(
        markdown=valid_source.markdown_text,
        blocks=valid_source.ocr_blocks,
    )

    with pytest.raises(TypeError, match="CanonicalOcrContent"):
        build_alignment_source_hashes(
            content={"markdown": valid_source.markdown_text},  # type: ignore[arg-type]
            source_pdf=valid_source.source_pdf,
        )

    with pytest.raises(ValueError, match="source_pdf"):
        build_alignment_source_hashes(
            content=content,
            source_pdf=b"",
        )


def test_build_artifact_source_digest_update_allows_partial_artifact_inputs() -> None:
    digests = build_artifact_source_digest_update(
        markdown_text=None,
        ocr_blocks=None,
        source_pdf=b"%PDF-1.4",
    )

    assert isinstance(digests, ArtifactSourceDigests)
    assert digests.as_artifact_update() == {
        "ocr_markdown_sha256": None,
        "ocr_blocks_sha256": None,
        "source_pdf_sha256": hashlib.sha256(b"%PDF-1.4").hexdigest(),
    }


def test_build_artifact_source_digest_update_reuses_trusted_pdf_digest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trusted_digest = "d" * 64

    def fail_rehash(data: bytes | str) -> str:
        del data
        raise AssertionError("trusted source PDF must not be hashed again")

    monkeypatch.setattr(
        "doc_processing.selection.source_hashes.sha256_hex",
        fail_rehash,
    )

    digests = build_artifact_source_digest_update(
        markdown_text=None,
        ocr_blocks=None,
        source_pdf=b"%PDF-1.4",
        trusted_source_pdf_sha256=trusted_digest,
    )

    assert digests.source_pdf_sha256 == trusted_digest


def test_build_artifact_source_digest_update_rejects_malformed_markdown() -> None:
    with pytest.raises(TypeError, match="markdown_text"):
        build_artifact_source_digest_update(
            markdown_text=123,  # type: ignore[arg-type]
            ocr_blocks=None,
            source_pdf=None,
        )


def test_selection_read_source_rejects_raw_source_hash_dict() -> None:
    with pytest.raises(TypeError, match="AlignmentSourceHashes"):
        AlignmentReadSource(
            document_id=uuid4(),
            ocr_markdown="Mapped markdown.",
            source_hashes={  # type: ignore[arg-type]
                "ocr_markdown_sha256": "a" * 64,
                "ocr_blocks_sha256": "b" * 64,
                "source_pdf_sha256": None,
            },
        )


def test_selection_read_source_trusts_persisted_markdown_hash_without_rehashing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_markdown_hash(_: str) -> str:
        raise AssertionError("trusted alignment reads must not rehash OCR markdown")

    monkeypatch.setattr(
        "doc_processing.selection.source_hashes.compute_ocr_markdown_sha256",
        fail_markdown_hash,
    )
    source = AlignmentReadSource(
        document_id=uuid4(),
        ocr_markdown="Mapped markdown.",
        source_hashes=AlignmentSourceHashes(
            ocr_markdown_sha256="a" * 64,
            ocr_blocks_sha256="b" * 64,
            source_pdf_sha256="c" * 64,
        ),
    )

    assert source.source_hashes.ocr_markdown_sha256 == "a" * 64


def test_page_summary_read_source_rejects_raw_source_hash_dict() -> None:
    with pytest.raises(TypeError, match="AlignmentSourceHashes"):
        PageAlignmentSummaryReadSource(
            document_id=uuid4(),
            source_hashes={  # type: ignore[arg-type]
                "ocr_markdown_sha256": "a" * 64,
                "ocr_blocks_sha256": "b" * 64,
                "source_pdf_sha256": None,
            },
        )


def test_alignment_page_shard_rejects_raw_source_hash_dict() -> None:
    with pytest.raises(TypeError, match="AlignmentSourceHashes"):
        AlignmentPageShard(
            page_index=0,
            alignment_json={},
            source_hashes={  # type: ignore[arg-type]
                "ocr_markdown_sha256": "a" * 64,
                "ocr_blocks_sha256": "b" * 64,
                "source_pdf_sha256": None,
            },
            pdf_line_count=0,
            mapped_line_count=0,
            markdown_start_offset=None,
            markdown_end_offset=None,
            markdown_start_line=None,
            markdown_end_line=None,
            confidence=None,
        )


def test_selection_read_source_requires_loaded_artifact() -> None:
    document = Document(
        id=uuid4(),
        title="Missing Artifact",
        original_filename="missing-artifact.pdf",
        file_size=3,
        checksum_sha256="b" * 64,
        status=DocumentStatus.ocr_ready,
    )
    document.artifact = None

    with pytest.raises(AlignmentSourceOcrNotReadyError):
        alignment_read_source_from_document(document)


@pytest.mark.parametrize("ocr_markdown", [None, 123, "", " \n\t"])
def test_selection_read_source_requires_ocr_markdown(ocr_markdown: object) -> None:
    document = Document(
        id=uuid4(),
        title="Missing OCR Markdown",
        original_filename="missing-ocr-markdown.pdf",
        file_size=3,
        checksum_sha256="d" * 64,
        status=DocumentStatus.ocr_ready,
    )
    document.artifact = DocumentArtifact(
        source_pdf=b"pdf",
        ocr_markdown=ocr_markdown,  # type: ignore[arg-type]
        ocr_blocks_json=[],
        ocr_markdown_sha256=None,
        ocr_blocks_sha256="0" * 64,
        source_pdf_sha256="1" * 64,
    )

    with pytest.raises(AlignmentSourceOcrNotReadyError):
        alignment_read_source_from_document(document)


def test_page_summary_read_source_requires_loaded_artifact() -> None:
    document = Document(
        id=uuid4(),
        title="Missing Artifact",
        original_filename="missing-artifact.pdf",
        file_size=3,
        checksum_sha256="e" * 64,
        status=DocumentStatus.ocr_ready,
    )
    document.artifact = None

    with pytest.raises(AlignmentSourceOcrNotReadyError):
        page_alignment_summary_read_source_from_document(document)


async def test_read_source_requires_artifact_relationship_loaded_without_lazy_load(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Unloaded Artifact",
            original_filename="unloaded-artifact.pdf",
            file_size=3,
            checksum_sha256="2" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        document_id = document.id
        session.add(
            DocumentArtifact(
                document_id=document_id,
                ocr_markdown="Mapped markdown.",
                ocr_markdown_sha256="3" * 64,
                ocr_blocks_sha256="4" * 64,
                source_pdf_sha256=None,
            )
        )
        await session.commit()

    async with session_factory() as session:
        document = await DocumentsRepository(session).get_basic(document_id)
        assert document is not None
        assert "artifact" in inspect(document).unloaded

        with pytest.raises(AlignmentSourceInvariantError):
            alignment_read_source_from_document(document)

        assert "artifact" in inspect(document).unloaded


async def test_read_source_requires_hash_fields_loaded_without_lazy_load(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    source_fixture = alignment_source_fixture("Mapped markdown.")
    async with session_factory() as session:
        document = Document(
            title="Unloaded Hashes",
            original_filename="unloaded-hashes.pdf",
            file_size=3,
            checksum_sha256="5" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        artifact = DocumentArtifact(
            document_id=document.id,
            source_pdf=source_fixture.source_pdf,
            ocr_markdown=source_fixture.markdown_text,
            ocr_blocks_json=source_fixture.ocr_blocks,
        )
        set_artifact_source_hashes(artifact)
        session.add(artifact)
        document_id = document.id
        await session.commit()

    async with session_factory() as session:
        document = await DocumentsRepository(session).get(document_id)
        assert document is not None
        assert document.artifact is not None
        # Public repository loaders intentionally return complete read shapes.
        # Expire one field to exercise extractor fail-fast behavior for a broken
        # ORM shape without reintroducing the generic artifact-field loader in tests.
        session.expire(document.artifact, ["ocr_markdown_sha256"])
        assert "ocr_markdown_sha256" in inspect(document.artifact).unloaded

        with pytest.raises(AlignmentSourceInvariantError):
            alignment_read_source_from_document(document)

        assert "ocr_markdown_sha256" in inspect(document.artifact).unloaded


def test_selection_read_source_copies_explicit_source_hashes() -> None:
    document = Document(
        id=uuid4(),
        title="Loaded Artifact",
        original_filename="loaded-artifact.pdf",
        file_size=3,
        checksum_sha256="6" * 64,
        status=DocumentStatus.ocr_ready,
    )
    document.artifact = DocumentArtifact(
        ocr_markdown="Mapped markdown.",
        ocr_markdown_sha256=compute_ocr_markdown_sha256("Mapped markdown."),
        ocr_blocks_sha256="8" * 64,
        source_pdf_sha256="c" * 64,
    )

    source = alignment_read_source_from_document(document)

    assert source.document_id == document.id
    assert source.ocr_markdown == "Mapped markdown."
    assert source.source_hashes.as_alignment_json() == {
        "ocr_markdown_sha256": compute_ocr_markdown_sha256("Mapped markdown."),
        "ocr_blocks_sha256": "8" * 64,
        "source_pdf_sha256": "c" * 64,
    }


@pytest.mark.parametrize(
    "missing_hash_field",
    ["ocr_markdown_sha256", "ocr_blocks_sha256", "source_pdf_sha256"],
)
def test_read_sources_require_ocr_currentness_hashes(
    missing_hash_field: str,
) -> None:
    document = Document(
        id=uuid4(),
        title="Missing Source Hash",
        original_filename="missing-source-hash.pdf",
        file_size=3,
        checksum_sha256="9" * 64,
        status=DocumentStatus.ocr_ready,
    )
    document.artifact = DocumentArtifact(
        ocr_markdown="Mapped markdown.",
        ocr_markdown_sha256="a" * 64,
        ocr_blocks_sha256="b" * 64,
        source_pdf_sha256="c" * 64,
    )
    setattr(document.artifact, missing_hash_field, None)

    with pytest.raises(AlignmentSourceOcrNotReadyError):
        alignment_read_source_from_document(document)

    with pytest.raises(AlignmentSourceOcrNotReadyError):
        page_alignment_summary_read_source_from_document(document)


async def test_repository_selection_read_source_returns_none_for_missing_document(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        source = await DocumentsRepository(session).get_alignment_read_source(uuid4())

    assert source is None


async def test_repository_selection_read_source_returns_loaded_dto(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    source_fixture = alignment_source_fixture("Mapped markdown.")
    async with session_factory() as session:
        document = Document(
            title="Selection Source",
            original_filename="selection-source.pdf",
            file_size=3,
            checksum_sha256="a" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        artifact = DocumentArtifact(
            document_id=document.id,
            source_pdf=source_fixture.source_pdf,
            ocr_markdown=source_fixture.markdown_text,
            ocr_blocks_json=source_fixture.ocr_blocks,
        )
        set_artifact_source_hashes(artifact)
        session.add(artifact)
        document_id = document.id
        expected_hashes = {
            "ocr_markdown_sha256": artifact.ocr_markdown_sha256,
            "ocr_blocks_sha256": artifact.ocr_blocks_sha256,
            "source_pdf_sha256": artifact.source_pdf_sha256,
        }
        await session.commit()

    async with session_factory() as session:
        source = await DocumentsRepository(session).get_alignment_read_source(
            document_id
        )

    assert source is not None
    assert source.document_id == document_id
    assert source.ocr_markdown == "Mapped markdown."
    assert source.source_hashes.as_alignment_json() == expected_hashes


async def test_repository_selection_read_source_raises_for_missing_artifact(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            title="No Artifact",
            original_filename="no-artifact.pdf",
            file_size=3,
            checksum_sha256="b" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        document_id = document.id
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(AlignmentSourceOcrNotReadyError):
            await DocumentsRepository(session).get_alignment_read_source(document_id)


async def test_repository_selection_read_source_raises_for_missing_ocr_markdown(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Missing OCR Markdown",
            original_filename="missing-ocr-markdown.pdf",
            file_size=3,
            checksum_sha256="c" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        session.add(
            DocumentArtifact(
                document_id=document.id,
                source_pdf=b"pdf",
                ocr_markdown=None,
                ocr_blocks_json=[],
                ocr_markdown_sha256=None,
                ocr_blocks_sha256="d" * 64,
                source_pdf_sha256=None,
            )
        )
        document_id = document.id
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(AlignmentSourceOcrNotReadyError):
            await DocumentsRepository(session).get_alignment_read_source(document_id)


async def test_repository_alignment_page_build_source_returns_none_for_missing_document(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        source = await DocumentsRepository(session).get_alignment_page_build_source(
            uuid4()
        )

    assert source is None


async def test_repository_alignment_page_build_source_returns_loaded_dto(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    source_fixture = alignment_source_fixture("Mapped markdown.")
    async with session_factory() as session:
        document = Document(
            title="Build Source",
            original_filename="build-source.pdf",
            file_size=3,
            checksum_sha256=hashlib.sha256(source_fixture.source_pdf).hexdigest(),
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        artifact = DocumentArtifact(
            document_id=document.id,
            source_pdf=source_fixture.source_pdf,
            ocr_markdown=source_fixture.markdown_text,
            ocr_blocks_json=source_fixture.ocr_blocks,
        )
        set_artifact_source_hashes(artifact)
        pdf_line_index = build_pdf_line_index(source_fixture.source_pdf)
        artifact.pdf_line_index_json = pdf_line_index.to_payload()
        artifact.pdf_line_index_version = PDF_LINE_INDEX_VERSION
        artifact.pdf_line_index_source_pdf_sha256 = artifact.source_pdf_sha256
        session.add(artifact)
        document_id = document.id
        await session.commit()

    async with session_factory() as session:
        source = await DocumentsRepository(session).get_alignment_page_build_source(
            document_id
        )

    assert source == AlignmentPageBuildSource(
        document_id=document_id,
        source=AlignmentSourceSnapshot(
            content=CanonicalOcrContent.from_admitted(
                markdown=source_fixture.markdown_text,
                blocks=source_fixture.ocr_blocks,
            ),
            source_pdf=source_fixture.source_pdf,
            source_pdf_sha256=hashlib.sha256(source_fixture.source_pdf).hexdigest(),
        ),
        pdf_line_index=build_pdf_line_index(source_fixture.source_pdf),
    )


@pytest.mark.parametrize(
    ("ocr_markdown", "ocr_blocks_json", "source_pdf"),
    [
        (None, [[]], b"pdf"),
        ("", [[]], b"pdf"),
        ("Mapped markdown.", None, b"pdf"),
        ("Mapped markdown.", [], b"pdf"),
        ("Mapped markdown.", [[]], None),
        ("Mapped markdown.", [[]], b""),
    ],
)
async def test_repository_alignment_page_build_source_raises_without_ocr_source(
    session_factory: async_sessionmaker[AsyncSession],
    ocr_markdown: str | None,
    ocr_blocks_json: object | None,
    source_pdf: bytes | None,
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Incomplete Build Source",
            original_filename="incomplete-build-source.pdf",
            file_size=3,
            checksum_sha256="1" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        session.add(
            DocumentArtifact(
                document_id=document.id,
                source_pdf=source_pdf,
                ocr_markdown=ocr_markdown,
                ocr_blocks_json=ocr_blocks_json,  # type: ignore[arg-type]
            )
        )
        document_id = document.id
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(AlignmentSourceOcrNotReadyError):
            await DocumentsRepository(session).get_alignment_page_build_source(
                document_id
            )


async def test_repository_alignment_page_build_source_raises_for_missing_artifact(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            title="No Build Artifact",
            original_filename="no-build-artifact.pdf",
            file_size=3,
            checksum_sha256="2" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        document_id = document.id
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(AlignmentSourceOcrNotReadyError):
            await DocumentsRepository(session).get_alignment_page_build_source(
                document_id
            )


async def test_repository_page_summary_read_source_returns_none_for_missing_document(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        source = await DocumentsRepository(
            session
        ).get_page_alignment_summary_read_source(uuid4())

    assert source is None


async def test_repository_page_summary_read_source_returns_loaded_hashes(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    source_fixture = alignment_source_fixture("Mapped markdown.")
    async with session_factory() as session:
        document = Document(
            title="Page Summary Source",
            original_filename="page-summary-source.pdf",
            file_size=3,
            checksum_sha256="e" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        artifact = DocumentArtifact(
            document_id=document.id,
            source_pdf=source_fixture.source_pdf,
            ocr_markdown=source_fixture.markdown_text,
            ocr_blocks_json=source_fixture.ocr_blocks,
        )
        set_artifact_source_hashes(artifact)
        session.add(artifact)
        document_id = document.id
        expected_hashes = {
            "ocr_markdown_sha256": artifact.ocr_markdown_sha256,
            "ocr_blocks_sha256": artifact.ocr_blocks_sha256,
            "source_pdf_sha256": artifact.source_pdf_sha256,
        }
        await session.commit()

    async with session_factory() as session:
        source = await DocumentsRepository(
            session
        ).get_page_alignment_summary_read_source(document_id)

    assert source is not None
    assert source.document_id == document_id
    assert source.source_hashes.as_alignment_json() == expected_hashes
