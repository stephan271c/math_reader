from __future__ import annotations

import json

import pytest

from app.chat.agent.tool.read_file import (
    MAX_READ_FILE_LINE_CHARS,
    MAX_READ_FILE_SOURCE_ARTIFACT_BYTES,
    MAX_READ_FILE_SOURCE_COUNT,
    MAX_READ_FILE_TOTAL_CHARS,
    read_file_impl,
    read_file_with_sources_impl,
)
from app.documents.enums import DocumentStatus
from app.documents.models import Document
from app.documents.regions import AppLineRegion, MAX_CITATION_TARGET_REGIONS
from app.rag.models import DocumentChunk


def _line_span(markdown: str, start_line: int, end_line: int) -> tuple[int, int]:
    lines = markdown.splitlines(keepends=True)
    return (
        sum(len(line) for line in lines[: start_line - 1]),
        sum(len(line) for line in lines[:end_line]),
    )


async def test_read_file_reads_default_window(
    app_factory,
    session_factory,
) -> None:
    markdown = "\n".join(f"Line {index}" for index in range(1, 602))
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        title="paper.pdf", ocr_markdown=markdown
    )

    result = await read_file_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=str(document_id),
    )

    assert result["title"] == "paper.pdf"
    assert result["content_type"] == "ocr_markdown"
    assert result["line_numbering"] == "1-indexed"
    assert result["offset"] == 1
    assert result["limit"] == 200
    assert result["total_lines"] == 601
    assert result["start_line"] == 1
    assert result["end_line"] == 200
    assert result["has_more"] is True
    assert result["next_offset"] == 201
    assert result["truncated_by"] == "line_limit"
    assert result["text"].splitlines()[0] == "00001 | Line 1"
    assert result["text"].splitlines()[-1] == "00200 | Line 200"


async def test_read_file_allows_project_document(
    app_factory,
    session_factory,
) -> None:
    project_id, _ = await app_factory.create_project_with_document(title="first.pdf")
    second_document_id = await app_factory.add_project_document(
        project_id,
        title="second.pdf",
        with_ocr=True,
    )
    await app_factory.add_artifact(
        second_document_id, ocr_markdown="Second document markdown."
    )

    result = await read_file_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=str(second_document_id),
    )

    assert result["document_id"] == str(second_document_id)
    assert result["text"] == "00001 | Second document markdown."


async def test_read_file_exposes_overlapping_chunks_as_citation_sources(
    app_factory,
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    markdown = "\n".join(f"Line {index}" for index in range(1, 13))
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        title="paper.pdf", ocr_markdown=markdown
    )
    spans = [
        _line_span(markdown, start, end) for start, end in ((1, 4), (5, 8), (9, 12))
    ]
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.status = DocumentStatus.indexed
        session.add_all(
            [
                DocumentChunk(
                    document_id=document_id,
                    chunk_id="chunk_001",
                    text="Lines one through four",
                    search_text="lines one through four",
                    markdown_start_offset=spans[0][0],
                    markdown_end_offset=spans[0][1],
                    statement_part_memberships_json=[],
                ),
                DocumentChunk(
                    document_id=document_id,
                    chunk_id="chunk_002",
                    text="Lines five through eight",
                    search_text="lines five through eight",
                    markdown_start_offset=spans[1][0],
                    markdown_end_offset=spans[1][1],
                    statement_part_memberships_json=[],
                ),
                DocumentChunk(
                    document_id=document_id,
                    chunk_id="chunk_003",
                    text="Lines nine through twelve",
                    search_text="lines nine through twelve",
                    markdown_start_offset=spans[2][0],
                    markdown_end_offset=spans[2][1],
                    statement_part_memberships_json=[],
                ),
            ]
        )
        await session.commit()

    async def resolve_pages(results, *, session) -> None:
        del session
        for result in results:
            result.page_indices = [int(result.chunk_id.rsplit("_", 1)[1]) - 1]

    monkeypatch.setattr(
        "app.chat.agent.tool.read_file.resolve_current_retrieval_geometry",
        resolve_pages,
    )

    result, artifact = await read_file_with_sources_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=str(document_id),
        offset=4,
        limit=5,
    )

    assert result["start_line"] == 4
    assert result["end_line"] == 8
    assert set(artifact) == {"sources"}
    assert [source["sourceRef"] for source in artifact["sources"]] == [
        "chunk_001",
        "chunk_002",
    ]
    assert [source["title"] for source in artifact["sources"]] == [
        "paper.pdf",
        "paper.pdf",
    ]
    assert [source["target"] for source in artifact["sources"]] == [
        {"kind": "pdf", "pageIndices": [0], "regions": []},
        {"kind": "pdf", "pageIndices": [1], "regions": []},
    ]
    assert (
        len(json.dumps(artifact, ensure_ascii=True, separators=(",", ":")).encode())
        <= MAX_READ_FILE_SOURCE_ARTIFACT_BYTES
    )


async def test_read_file_bounds_overlapping_source_count_and_serialized_size(
    app_factory,
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        title="large-source-set.pdf",
        ocr_markdown="Only line",
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.status = DocumentStatus.indexed
        session.add_all(
            [
                DocumentChunk(
                    document_id=document_id,
                    chunk_id=f"chunk_{index:03d}",
                    text=f"Chunk {index}",
                    search_text=f"chunk {index}",
                    markdown_start_offset=0,
                    markdown_end_offset=len("Only line"),
                    statement_part_memberships_json=[],
                )
                for index in range(MAX_READ_FILE_SOURCE_COUNT + 5)
            ]
        )
        await session.commit()

    async def resolve_large_geometry(results, *, session) -> None:
        del session
        for result in results:
            result.line_regions = [
                AppLineRegion(
                    page_index=index,
                    bbox_2d=(1.0, 2.0, 3.0, 4.0),
                    global_line_index=index,
                )
                for index in range(MAX_CITATION_TARGET_REGIONS + 16)
            ]
            result.page_indices = list(range(MAX_CITATION_TARGET_REGIONS + 16))

    monkeypatch.setattr(
        "app.chat.agent.tool.read_file.resolve_current_retrieval_geometry",
        resolve_large_geometry,
    )

    _, artifact = await read_file_with_sources_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=str(document_id),
    )

    serialized_size = len(
        json.dumps(artifact, ensure_ascii=True, separators=(",", ":")).encode()
    )
    assert len(artifact["sources"]) <= MAX_READ_FILE_SOURCE_COUNT
    assert len(artifact["sources"]) < MAX_READ_FILE_SOURCE_COUNT
    assert all(
        source["target"] is not None
        and source["target"]["kind"] == "lines"
        and len(source["target"]["regions"]) <= MAX_CITATION_TARGET_REGIONS
        for source in artifact["sources"]
    )
    assert serialized_size <= MAX_READ_FILE_SOURCE_ARTIFACT_BYTES


async def test_read_file_hides_embedding_checkpoints_until_rag_is_published(
    app_factory,
    session_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        title="paper.pdf",
        ocr_markdown="Alpha\nBeta",
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.status = DocumentStatus.indexing_pending
        session.add_all(
            [
                DocumentChunk(
                    document_id=document_id,
                    chunk_id="embedded",
                    text="Alpha",
                    search_text="alpha",
                    markdown_start_offset=0,
                    markdown_end_offset=5,
                    statement_part_memberships_json=[],
                    embedding=[0.1] * 1024,
                ),
                DocumentChunk(
                    document_id=document_id,
                    chunk_id="pending",
                    text="Beta",
                    search_text="beta",
                    markdown_start_offset=6,
                    markdown_end_offset=10,
                    statement_part_memberships_json=[],
                    embedding=None,
                ),
            ]
        )
        await session.commit()

    result, artifact = await read_file_with_sources_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=str(document_id),
    )

    assert result["text"] == "00001 | Alpha\n00002 | Beta"
    assert artifact["sources"] == []


async def test_read_file_honors_source_line_limit_and_splits_long_lines(
    app_factory,
    session_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        title="paper.pdf",
        ocr_markdown="\n".join(
            ["Alpha", "Beta", "x" * (MAX_READ_FILE_LINE_CHARS + 1), "Delta"]
        ),
    )

    result = await read_file_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=str(document_id),
        offset=3,
        limit=1,
    )

    lines = result["text"].splitlines()
    assert result["start_line"] == 3
    assert result["end_line"] == 3
    assert result["has_more"] is True
    assert result["next_offset"] == 4
    assert result["truncated_by"] == "line_limit"
    assert lines[0].startswith("00003 | ")
    assert len(lines[0].removeprefix("00003 | ")) == MAX_READ_FILE_LINE_CHARS
    assert lines[1] == "00003.1 | x"


async def test_read_file_reports_line_limit_truncation(
    app_factory,
    session_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        title="paper.pdf", ocr_markdown="\n".join(["Alpha", "Beta", "Gamma"])
    )

    result = await read_file_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=str(document_id),
        limit=2,
    )

    assert result["end_line"] == 2
    assert result["has_more"] is True
    assert result["next_offset"] == 3
    assert result["truncated_by"] == "line_limit"
    assert result["text"].splitlines() == ["00001 | Alpha", "00002 | Beta"]


async def test_read_file_reports_total_char_truncation(
    app_factory,
    session_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        title="paper.pdf",
        ocr_markdown="\n".join("x" * 2000 for _ in range(30)),
    )

    result = await read_file_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=str(document_id),
        limit=30,
    )

    text = result["text"]
    assert len(text) <= MAX_READ_FILE_TOTAL_CHARS
    assert result["end_line"] == 24
    assert result["has_more"] is True
    assert result["next_offset"] == 25
    assert result["truncated_by"] == "total_chars"
    assert len(text.splitlines()) == 24


async def test_read_file_truncates_single_line_that_exceeds_total_char_limit(
    app_factory,
    session_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        title="paper.pdf",
        ocr_markdown="\n".join(["x" * (MAX_READ_FILE_TOTAL_CHARS + 1000), "Beta"]),
    )

    result = await read_file_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=str(document_id),
        limit=2,
    )

    text = result["text"]
    assert len(text) <= MAX_READ_FILE_TOTAL_CHARS
    assert result["start_line"] == 1
    assert result["end_line"] == 1
    assert result["has_more"] is True
    assert result["next_offset"] == 2
    assert result["truncated_by"] == "total_chars"
    assert text.startswith("00001 | ")
    assert text.endswith("[line truncated to fit total character limit]")


async def test_read_file_clamps_limit(
    app_factory,
    session_factory,
) -> None:
    markdown = "\n".join(f"Line {index}" for index in range(1, 2102))
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        title="paper.pdf", ocr_markdown=markdown
    )

    result = await read_file_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=str(document_id),
        limit=9999,
    )

    assert result["limit"] == 2000
    assert result["end_line"] == 2000
    assert result["has_more"] is True
    assert result["next_offset"] == 2001
    assert result["truncated_by"] == "line_limit"


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("offset", 0, "offset must be greater than or equal to 1"),
        ("offset", -1, "offset must be greater than or equal to 1"),
        ("limit", 0, "limit must be greater than or equal to 1"),
        ("limit", -1, "limit must be greater than or equal to 1"),
    ],
)
async def test_read_file_rejects_nonpositive_window_bounds(
    app_factory,
    session_factory,
    field: str,
    value: int,
    message: str,
) -> None:
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        title="paper.pdf", ocr_markdown="Alpha"
    )

    kwargs = {field: value}
    with pytest.raises(ValueError, match=message):
        await read_file_impl(
            session_factory=session_factory,
            project_id=project_id,
            document_id=str(document_id),
            **kwargs,
        )


async def test_read_file_rejects_unlinked_document(
    app_factory,
    session_factory,
) -> None:
    _, document_id = await app_factory.create_project_with_ocr_document(
        title="paper.pdf"
    )
    second_project_id = await app_factory.create_project(name="Second")

    with pytest.raises(ValueError, match="not linked to the configured project"):
        await read_file_impl(
            session_factory=session_factory,
            project_id=second_project_id,
            document_id=str(document_id),
        )


async def test_read_file_rejects_document_without_ocr(
    app_factory,
    session_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document(
        title="paper.pdf"
    )

    with pytest.raises(ValueError, match="OCR markdown"):
        await read_file_impl(
            session_factory=session_factory,
            project_id=project_id,
            document_id=str(document_id),
        )


async def test_read_file_rejects_offset_beyond_document(
    app_factory,
    session_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        title="paper.pdf", ocr_markdown="Alpha\nBeta"
    )

    with pytest.raises(ValueError, match="2 lines total"):
        await read_file_impl(
            session_factory=session_factory,
            project_id=project_id,
            document_id=str(document_id),
            offset=3,
        )
