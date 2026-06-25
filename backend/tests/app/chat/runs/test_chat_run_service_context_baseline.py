from __future__ import annotations

from typing import Any, cast
from uuid import uuid4

import pytest

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.models import ChatThread
from app.chat.runs.baseline import (
    ChatContextBaselineInvalidError,
    ensure_context_baseline,
    pdf_chat_context_baseline_from_metadata,
    selection_with_trusted_document_title,
)
from app.chat.runs.current_pdf import (
    ChatCurrentPdfStateInvalidError,
    current_pdf_state_from_thread,
)
from app.projects.snapshots import ProjectDocumentSnapshot


class _FakeBaselineSession:
    def __init__(self) -> None:
        self.flush_calls = 0

    async def flush(self) -> None:
        self.flush_calls += 1


class _FakeBaselineDocumentLoader:
    def __init__(self, documents: list[ProjectDocumentSnapshot]) -> None:
        self.session = _FakeBaselineSession()
        self._documents = documents
        self.list_calls = 0

    async def list(self) -> list[ProjectDocumentSnapshot]:
        self.list_calls += 1
        return list(self._documents)


def _baseline_snapshot(
    document_id: str = "doc-1",
    *,
    title: str = "Paper.pdf",
    status: str = "uploaded",
) -> ProjectDocumentSnapshot:
    return ProjectDocumentSnapshot(
        id=document_id,
        title=title,
        status=status,
        checksum_sha256="checksum",
        source_pdf_sha256=None,
        ocr_markdown_sha256=None,
        ocr_blocks_sha256=None,
    )


def _valid_context_baseline_metadata() -> dict[str, object]:
    snapshot = _baseline_snapshot()
    snapshot_metadata = {
        **snapshot.to_metadata(),
        "legacy_snapshot_key": "ignored",
    }
    return {
        "projectDocuments": {
            "total_count": 1,
            "rendered_count": 1,
            "truncated": False,
            "items": [
                {
                    "id": "doc-1",
                    "title": "Paper.pdf",
                    "status": "no_ocr_markdown",
                    "is_current": True,
                }
            ],
        },
        "projectDocumentSnapshots": [snapshot_metadata],
        "projectDocumentIds": ["doc-1"],
        "initialCurrentPdfName": "Paper.pdf",
        "initialCurrentPdfDocumentId": "doc-1",
        "initialCurrentPdfPage": {
            "document_id": "doc-1",
            "page_index": 0,
            "page_number": 1,
            "markdown_start_line": None,
            "mapping_method": None,
        },
    }


def test_project_document_baseline_snapshot_metadata_rejects_absent_digest_keys() -> (
    None
):
    snapshot = ProjectDocumentSnapshot.from_metadata(
        {
            "id": "doc-1",
            "title": "Old baseline.pdf",
            "status": "uploaded",
        }
    )

    assert snapshot is None


def test_selection_with_trusted_document_title_uses_complete_baseline_snapshot() -> (
    None
):
    selection = {
        "document_id": "doc-1",
        "document_title": "Client title.pdf",
        "text": "selected text",
        "pages": [],
    }
    baseline = {
        "projectDocuments": {
            "total_count": 0,
            "rendered_count": 0,
            "truncated": False,
            "items": [],
        },
        "projectDocumentSnapshots": [
            {
                "id": "doc-1",
                "title": "  Complete\nsnapshot title.pdf  ",
                "status": "uploaded",
                "checksum_sha256": "checksum",
                "source_pdf_sha256": None,
                "ocr_markdown_sha256": None,
                "ocr_blocks_sha256": None,
            }
        ],
        "initialCurrentPdfName": None,
        "initialCurrentPdfDocumentId": None,
        "initialCurrentPdfPage": None,
    }

    enriched = selection_with_trusted_document_title(selection, baseline)

    assert enriched == {
        **selection,
        "document_title": "Complete snapshot title.pdf",
    }


def test_current_pdf_state_from_thread_rejects_invalid_optional_page_fields() -> None:
    original_metadata = {
        "current_pdf_state": {
            "name": "paper.pdf",
            "document_id": "doc-1",
            "page": {
                "document_id": "doc-1",
                "page_index": 1,
                "page_number": 2,
                "markdown_start_line": False,
            },
        }
    }
    thread = ChatThread(
        project_id=uuid4(),
        title="Thread",
        metadata_json=original_metadata.copy(),
    )

    with pytest.raises(
        ChatCurrentPdfStateInvalidError,
        match="Persisted current PDF state metadata is invalid",
    ):
        current_pdf_state_from_thread(thread)

    assert thread.metadata_json == original_metadata


def test_pdf_chat_context_baseline_from_metadata_accepts_valid_full_baseline() -> None:
    baseline = pdf_chat_context_baseline_from_metadata(
        _valid_context_baseline_metadata()
    )

    assert baseline == {
        "projectDocuments": {
            "total_count": 1,
            "rendered_count": 1,
            "truncated": False,
            "items": [
                {
                    "id": "doc-1",
                    "title": "Paper.pdf",
                    "status": "no_ocr_markdown",
                    "is_current": True,
                }
            ],
        },
        "projectDocumentSnapshots": [_baseline_snapshot().to_metadata()],
        "initialCurrentPdfName": "Paper.pdf",
        "initialCurrentPdfDocumentId": "doc-1",
        "initialCurrentPdfPage": {
            "document_id": "doc-1",
            "page_index": 0,
            "page_number": 1,
            "markdown_start_line": None,
            "mapping_method": None,
        },
    }


def test_pdf_chat_context_baseline_from_metadata_drops_unknown_legacy_key() -> None:
    baseline = pdf_chat_context_baseline_from_metadata(
        _valid_context_baseline_metadata()
    )

    assert baseline is not None
    assert "projectDocumentIds" not in baseline


@pytest.mark.parametrize(
    "metadata",
    [
        {
            **_valid_context_baseline_metadata(),
            "initialCurrentPdfPage": {
                "document_id": "doc-1",
                "page_index": False,
                "page_number": 1,
            },
        },
        {
            **_valid_context_baseline_metadata(),
            "initialCurrentPdfName": 7,
        },
        {
            **_valid_context_baseline_metadata(),
            "projectDocuments": {
                "total_count": True,
                "rendered_count": 1,
                "truncated": False,
                "items": [],
            },
        },
        {
            **_valid_context_baseline_metadata(),
            "projectDocumentSnapshots": [
                {
                    "id": "doc-1",
                    "title": "Partial legacy snapshot.pdf",
                    "status": "uploaded",
                }
            ],
        },
    ],
)
def test_pdf_chat_context_baseline_from_metadata_rejects_malformed_known_fields(
    metadata: object,
) -> None:
    assert pdf_chat_context_baseline_from_metadata(metadata) is None


@pytest.mark.parametrize(
    "missing_key",
    [
        "projectDocuments",
        "projectDocumentSnapshots",
        "initialCurrentPdfName",
        "initialCurrentPdfDocumentId",
        "initialCurrentPdfPage",
    ],
)
def test_pdf_chat_context_baseline_from_metadata_rejects_missing_required_fields(
    missing_key: str,
) -> None:
    metadata = _valid_context_baseline_metadata()
    metadata.pop(missing_key)

    assert pdf_chat_context_baseline_from_metadata(metadata) is None


async def test_missing_context_baseline_builds_and_persists() -> None:
    document = _baseline_snapshot("doc-fresh", title="Fresh.pdf")
    loader = _FakeBaselineDocumentLoader([document])
    thread = ChatThread(
        project_id=uuid4(),
        title="Thread",
        metadata_json={
            "retained": "thread metadata",
        },
    )

    baseline = await ensure_context_baseline(
        thread=thread,
        current_pdf=CurrentPdfContext(name="Fresh.pdf", document_id="doc-fresh"),
        current_page={
            "document_id": "doc-fresh",
            "page_index": 2,
            "page_number": 3,
        },
        document_loader=cast(Any, loader),
    )

    assert loader.list_calls == 1
    assert loader.session.flush_calls == 1
    assert thread.metadata_json["retained"] == "thread metadata"
    assert thread.metadata_json["context_baseline"] == baseline
    assert baseline["initialCurrentPdfName"] == "Fresh.pdf"
    assert baseline["initialCurrentPdfDocumentId"] == "doc-fresh"
    assert baseline["initialCurrentPdfPage"] == {
        "document_id": "doc-fresh",
        "page_index": 2,
        "page_number": 3,
    }
    assert baseline["projectDocumentSnapshots"] == [document.to_metadata()]
    assert "projectDocumentIds" not in baseline


async def test_malformed_existing_context_baseline_raises_without_rebuild() -> None:
    document = _baseline_snapshot("doc-fresh", title="Fresh.pdf")
    loader = _FakeBaselineDocumentLoader([document])
    original_metadata = {
        "retained": "thread metadata",
        "context_baseline": {
            "initialCurrentPdfName": 7,
            "projectDocumentIds": ["legacy-doc"],
            "initialCurrentPdfPage": {
                "document_id": "legacy-doc",
                "page_index": False,
                "page_number": 1,
            },
        },
    }
    thread = ChatThread(
        project_id=uuid4(),
        title="Thread",
        metadata_json=original_metadata.copy(),
    )

    with pytest.raises(
        ChatContextBaselineInvalidError,
        match="Persisted chat context baseline metadata is invalid",
    ):
        await ensure_context_baseline(
            thread=thread,
            current_pdf=CurrentPdfContext(name="Fresh.pdf", document_id="doc-fresh"),
            current_page={
                "document_id": "doc-fresh",
                "page_index": 2,
                "page_number": 3,
            },
            document_loader=cast(Any, loader),
        )

    assert loader.list_calls == 0
    assert loader.session.flush_calls == 0
    assert thread.metadata_json == original_metadata


async def test_non_dict_thread_metadata_builds_and_persists_baseline() -> None:
    document = _baseline_snapshot("doc-fresh", title="Fresh.pdf")
    loader = _FakeBaselineDocumentLoader([document])
    thread = ChatThread(
        project_id=uuid4(),
        title="Thread",
        metadata_json=cast(Any, ["not", "metadata"]),
    )

    baseline = await ensure_context_baseline(
        thread=thread,
        current_pdf=CurrentPdfContext(name="Fresh.pdf", document_id="doc-fresh"),
        current_page=None,
        document_loader=cast(Any, loader),
    )

    assert loader.list_calls == 1
    assert loader.session.flush_calls == 1
    assert thread.metadata_json == {"context_baseline": baseline}
    assert baseline["initialCurrentPdfName"] == "Fresh.pdf"
    assert baseline["initialCurrentPdfDocumentId"] == "doc-fresh"
    assert baseline["initialCurrentPdfPage"] is None
    assert baseline["projectDocumentSnapshots"] == [document.to_metadata()]


async def test_valid_existing_context_baseline_reuses_without_rebuild() -> None:
    document = _baseline_snapshot("doc-fresh", title="Fresh.pdf")
    loader = _FakeBaselineDocumentLoader([document])
    existing_baseline = _valid_context_baseline_metadata()
    thread = ChatThread(
        project_id=uuid4(),
        title="Thread",
        metadata_json={
            "retained": "thread metadata",
            "context_baseline": existing_baseline,
        },
    )

    baseline = await ensure_context_baseline(
        thread=thread,
        current_pdf=CurrentPdfContext(name="Fresh.pdf", document_id="doc-fresh"),
        current_page={
            "document_id": "doc-fresh",
            "page_index": 2,
            "page_number": 3,
        },
        document_loader=cast(Any, loader),
    )

    assert loader.list_calls == 0
    assert loader.session.flush_calls == 0
    assert baseline == pdf_chat_context_baseline_from_metadata(existing_baseline)
    assert thread.metadata_json == {
        "retained": "thread metadata",
        "context_baseline": existing_baseline,
    }
