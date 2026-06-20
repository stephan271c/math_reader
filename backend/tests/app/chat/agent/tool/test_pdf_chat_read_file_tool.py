from __future__ import annotations


import pytest

from app.chat.agent.tool.read_file import (
    MAX_READ_FILE_LINE_CHARS,
    MAX_READ_FILE_TOTAL_CHARS,
    read_file_impl,
)


from tests.app.chat_agent_helpers import _project_scope, _seed_ready_document


async def test_read_file_reads_default_window(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Markdown Read"})
    ).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
            data={"title": "paper.pdf"},
        )
    ).json()
    markdown = "\n".join(f"Line {index}" for index in range(1, 602))
    await _seed_ready_document(session_factory, document["id"], markdown=markdown)

    result = await read_file_impl(
        session_factory=session_factory,
        scope=_project_scope(project["id"]),
        document_id=document["id"],
    )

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
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Project Markdown Read"})
    ).json()
    await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("first.pdf", pdf_bytes, "application/pdf")},
        data={"title": "first.pdf"},
    )
    second_document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("second.pdf", pdf_bytes, "application/pdf")},
            data={"title": "second.pdf"},
        )
    ).json()
    await _seed_ready_document(
        session_factory,
        second_document["id"],
        markdown="Second document markdown.",
    )

    result = await read_file_impl(
        session_factory=session_factory,
        scope=_project_scope(project["id"]),
        document_id=second_document["id"],
    )

    assert result["document_id"] == second_document["id"]
    assert result["text"] == "00001 | Second document markdown."


async def test_read_file_honors_source_line_limit_and_splits_long_lines(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Markdown Slice"})
    ).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
            data={"title": "paper.pdf"},
        )
    ).json()
    await _seed_ready_document(
        session_factory,
        document["id"],
        markdown="\n".join(
            ["Alpha", "Beta", "x" * (MAX_READ_FILE_LINE_CHARS + 1), "Delta"]
        ),
    )

    result = await read_file_impl(
        session_factory=session_factory,
        scope=_project_scope(project["id"]),
        document_id=document["id"],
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
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Markdown Line Limit"})
    ).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
            data={"title": "paper.pdf"},
        )
    ).json()
    await _seed_ready_document(
        session_factory,
        document["id"],
        markdown="\n".join(["Alpha", "Beta", "Gamma"]),
    )

    result = await read_file_impl(
        session_factory=session_factory,
        scope=_project_scope(project["id"]),
        document_id=document["id"],
        limit=2,
    )

    assert result["end_line"] == 2
    assert result["has_more"] is True
    assert result["next_offset"] == 3
    assert result["truncated_by"] == "line_limit"
    assert result["text"].splitlines() == ["00001 | Alpha", "00002 | Beta"]


async def test_read_file_reports_total_char_truncation(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Markdown Char Limit"})
    ).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
            data={"title": "paper.pdf"},
        )
    ).json()
    await _seed_ready_document(
        session_factory,
        document["id"],
        markdown="\n".join("x" * 2000 for _ in range(30)),
    )

    result = await read_file_impl(
        session_factory=session_factory,
        scope=_project_scope(project["id"]),
        document_id=document["id"],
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
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Huge Markdown Line"})
    ).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
            data={"title": "paper.pdf"},
        )
    ).json()
    await _seed_ready_document(
        session_factory,
        document["id"],
        markdown="\n".join(["x" * (MAX_READ_FILE_TOTAL_CHARS + 1000), "Beta"]),
    )

    result = await read_file_impl(
        session_factory=session_factory,
        scope=_project_scope(project["id"]),
        document_id=document["id"],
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
    assert text.endswith("[line truncated to fit read_file total char limit]")


async def test_read_file_clamps_limit(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Markdown Clamp"})
    ).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
            data={"title": "paper.pdf"},
        )
    ).json()
    markdown = "\n".join(f"Line {index}" for index in range(1, 2102))
    await _seed_ready_document(session_factory, document["id"], markdown=markdown)

    result = await read_file_impl(
        session_factory=session_factory,
        scope=_project_scope(project["id"]),
        document_id=document["id"],
        limit=9999,
    )

    assert result["limit"] == 2000
    assert result["end_line"] == 2000
    assert result["has_more"] is True
    assert result["next_offset"] == 2001
    assert result["truncated_by"] == "line_limit"


async def test_read_file_rejects_unlinked_document(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    first_project = (
        await client.post("/api/v1/projects", json={"name": "First"})
    ).json()
    second_project = (
        await client.post("/api/v1/projects", json={"name": "Second"})
    ).json()
    document = (
        await client.post(
            f"/api/v1/projects/{first_project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
            data={"title": "paper.pdf"},
        )
    ).json()
    await _seed_ready_document(session_factory, document["id"])

    with pytest.raises(ValueError, match="not linked to the configured project"):
        await read_file_impl(
            session_factory=session_factory,
            scope=_project_scope(second_project["id"]),
            document_id=document["id"],
        )


async def test_read_file_rejects_document_without_ocr(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "No OCR"})).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
            data={"title": "paper.pdf"},
        )
    ).json()

    with pytest.raises(ValueError, match="OCR markdown"):
        await read_file_impl(
            session_factory=session_factory,
            scope=_project_scope(project["id"]),
            document_id=document["id"],
        )


async def test_read_file_rejects_offset_beyond_document(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Offset Beyond"})
    ).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
            data={"title": "paper.pdf"},
        )
    ).json()
    await _seed_ready_document(session_factory, document["id"], markdown="Alpha\nBeta")

    with pytest.raises(ValueError, match="2 lines total"):
        await read_file_impl(
            session_factory=session_factory,
            scope=_project_scope(project["id"]),
            document_id=document["id"],
            offset=3,
        )
