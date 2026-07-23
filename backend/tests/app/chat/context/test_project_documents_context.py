from __future__ import annotations

from uuid import uuid4

import pytest

from app.chat.context import project_documents as project_documents_module
from app.chat.context import rendering as rendering_module
from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.generated_records import GeneratedContextRecord
from app.chat.context.generated_snapshots import ProjectDocumentsContextSnapshot
from app.chat.context.project_document_context_types import ProjectDocumentContextEvent
from app.chat.context.project_documents import (
    project_document_context_diff,
    project_documents_context_from_snapshots,
)
from app.chat.context.rendering import render_project_documents_context
from app.chat.context.types import PdfChatContextBaseline
from app.projects.snapshots import ProjectDocumentSnapshot


class CountingProjectDocumentLoader:
    def __init__(self, documents: list[ProjectDocumentSnapshot]) -> None:
        self.session = None
        self._documents = documents
        self.list_calls = 0

    async def list(self) -> list[ProjectDocumentSnapshot]:
        self.list_calls += 1
        return list(self._documents)


def _snapshot(
    document_id: str,
    *,
    title: str,
    status: str = "uploaded",
    checksum_sha256: str | None = None,
    source_pdf_sha256: str | None = None,
    ocr_markdown_sha256: str | None = None,
    ocr_blocks_sha256: str | None = None,
) -> ProjectDocumentSnapshot:
    return ProjectDocumentSnapshot(
        id=document_id,
        title=title,
        status=status,
        checksum_sha256=checksum_sha256,
        source_pdf_sha256=source_pdf_sha256,
        ocr_markdown_sha256=ocr_markdown_sha256,
        ocr_blocks_sha256=ocr_blocks_sha256,
    )


def _baseline(
    snapshots: list[ProjectDocumentSnapshot] | None = None,
) -> PdfChatContextBaseline:
    return PdfChatContextBaseline(
        schema_version=PdfChatContextBaseline.SCHEMA_VERSION,
        project_document_snapshots=tuple(snapshots or []),
        initial_current_pdf=CurrentPdfContext(),
    )


def test_project_document_context_sizing_formats_each_candidate_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    documents = [
        _snapshot(f"doc-{index}", title=f"Document {index}.pdf") for index in range(750)
    ]
    formatted_indices: list[int] = []
    render_item = rendering_module.render_project_document_item_line

    def count_item_format(index, item):
        formatted_indices.append(index)
        return render_item(index, item)

    monkeypatch.setattr(
        rendering_module,
        "render_project_document_item_line",
        count_item_format,
    )
    monkeypatch.setattr(
        project_documents_module,
        "MAX_PROJECT_DOCUMENT_CONTEXT_CHARS",
        1_000_000,
    )

    context = project_documents_context_from_snapshots(
        documents=documents,
        current_document_id=None,
    )

    assert formatted_indices == list(range(1, 501))
    assert context["rendered_count"] == 500
    assert context["truncated"] is True


def test_project_document_context_preserves_exact_fit_and_one_over(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    documents = [
        _snapshot("doc-1", title="First.pdf"),
        _snapshot("doc-2", title="Second.pdf"),
    ]
    monkeypatch.setattr(
        project_documents_module,
        "MAX_PROJECT_DOCUMENT_CONTEXT_CHARS",
        1_000_000,
    )
    full_context = project_documents_context_from_snapshots(
        documents=documents,
        current_document_id=None,
    )
    rendered = render_project_documents_context(full_context)
    assert rendered is not None

    monkeypatch.setattr(
        project_documents_module,
        "MAX_PROJECT_DOCUMENT_CONTEXT_CHARS",
        len(rendered),
    )
    exact_fit = project_documents_context_from_snapshots(
        documents=documents,
        current_document_id=None,
    )
    monkeypatch.setattr(
        project_documents_module,
        "MAX_PROJECT_DOCUMENT_CONTEXT_CHARS",
        len(rendered) - 1,
    )
    one_over = project_documents_context_from_snapshots(
        documents=documents,
        current_document_id=None,
    )

    assert exact_fit["rendered_count"] == 2
    assert exact_fit["truncated"] is False
    assert one_over["rendered_count"] == 1
    assert one_over["truncated"] is True


def test_project_document_context_keeps_oversized_first_item(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    documents = [
        _snapshot("doc-1", title="First.pdf"),
        _snapshot("doc-2", title="Second.pdf"),
    ]
    monkeypatch.setattr(
        project_documents_module,
        "MAX_PROJECT_DOCUMENT_CONTEXT_CHARS",
        1,
    )

    context = project_documents_context_from_snapshots(
        documents=documents,
        current_document_id=None,
    )

    assert context["items"] == [
        {
            "id": "doc-1",
            "title": "First.pdf",
            "status": "no_ocr_markdown",
            "is_current": False,
        }
    ]
    assert context["rendered_count"] == 1
    assert context["truncated"] is True


async def test_project_document_context_diff_loads_once_and_classifies_documents() -> (
    None
):
    unchanged = _snapshot("unchanged", title="Unchanged.pdf")
    changed_before = _snapshot("changed", title="Changed.pdf")
    changed_after = _snapshot(
        "changed",
        title="Changed.pdf",
        ocr_markdown_sha256="ocr-markdown",
    )
    added = _snapshot("added", title="Added.pdf")
    loader = CountingProjectDocumentLoader([added, changed_after, unchanged])
    baseline = _baseline([changed_before, unchanged])

    diff = await project_document_context_diff(
        baseline=baseline,
        generated_context_records=(),
        human_message_id=uuid4(),
        document_loader=loader,
    )

    assert loader.list_calls == 1
    assert [event.snapshot.id for event in diff.added] == ["added"]
    assert [event.snapshot.id for event in diff.changed] == ["changed"]


async def test_project_document_context_diff_excludes_current_human_records() -> None:
    human_message_id = uuid4()
    document = _snapshot("current-turn-added", title="Current Turn.pdf")
    event = ProjectDocumentContextEvent(
        snapshot=document,
        model_status="no_ocr_markdown",
    )
    generated_record = GeneratedContextRecord(
        human_message_id=human_message_id,
        snapshot=ProjectDocumentsContextSnapshot(
            event="project_document_added",
            project_document_events=(event,),
        ),
    )
    loader = CountingProjectDocumentLoader([document])
    baseline = _baseline()

    diff = await project_document_context_diff(
        baseline=baseline,
        generated_context_records=(generated_record,),
        human_message_id=human_message_id,
        document_loader=loader,
    )

    assert [event.snapshot.id for event in diff.added] == [document.id]
    assert diff.changed == ()


async def test_project_document_context_diff_uses_latest_generated_snapshots() -> None:
    baseline_unchanged = _snapshot("baseline", title="Baseline.pdf")
    generated_before = _snapshot("generated", title="Generated.pdf")
    generated_after = _snapshot(
        "generated",
        title="Generated.pdf",
        ocr_markdown_sha256="new-ocr",
    )
    added = _snapshot("added", title="Added.pdf")
    prior_human_id = uuid4()
    prior_record = GeneratedContextRecord(
        human_message_id=prior_human_id,
        snapshot=ProjectDocumentsContextSnapshot(
            event="project_document_added",
            project_document_events=(
                ProjectDocumentContextEvent(
                    snapshot=generated_before,
                    model_status="no_ocr_markdown",
                ),
            ),
        ),
    )
    loader = CountingProjectDocumentLoader([baseline_unchanged, generated_after, added])

    diff = await project_document_context_diff(
        baseline=_baseline([baseline_unchanged]),
        generated_context_records=(prior_record,),
        human_message_id=uuid4(),
        document_loader=loader,
    )

    assert [event.snapshot.id for event in diff.added] == ["added"]
    assert [event.snapshot.id for event in diff.changed] == ["generated"]
    assert diff.changed[0].model_status == "ocr_markdown_no_rag_chunks"
