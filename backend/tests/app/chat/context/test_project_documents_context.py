from __future__ import annotations

import pytest

from app.chat.context import project_documents as project_documents_module
from app.chat.context import rendering as rendering_module
from app.chat.context.project_documents import (
    ProjectDocumentSnapshotLedgerInvalidError,
    project_document_context_diff,
    project_document_snapshot_ledger_from_metadata,
    project_document_snapshot_ledger_to_metadata,
    project_documents_context_from_snapshots,
)
from app.chat.context.rendering import render_project_documents_context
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
    pipeline_generation_id: str = "generation-1",
    ocr_revision: int = 0,
) -> ProjectDocumentSnapshot:
    return ProjectDocumentSnapshot(
        id=document_id,
        title=title,
        status=status,
        pipeline_generation_id=pipeline_generation_id,
        ocr_revision=ocr_revision,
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
        ocr_revision=1,
    )
    added = _snapshot("added", title="Added.pdf")
    diff = project_document_context_diff(
        known_snapshots=(changed_before, unchanged),
        documents=(added, changed_after, unchanged),
    )

    assert [event.snapshot.id for event in diff.added] == ["added"]
    assert [event.snapshot.id for event in diff.changed] == ["changed"]


@pytest.mark.parametrize(
    ("previous", "current"),
    [
        (
            _snapshot("doc", title="Before.pdf"),
            _snapshot("doc", title="After.pdf"),
        ),
        (
            _snapshot("doc", title="Paper.pdf", status="uploaded"),
            _snapshot("doc", title="Paper.pdf", status="indexed"),
        ),
        (
            _snapshot("doc", title="Paper.pdf", pipeline_generation_id="old"),
            _snapshot("doc", title="Paper.pdf", pipeline_generation_id="new"),
        ),
        (
            _snapshot("doc", title="Paper.pdf", ocr_revision=1),
            _snapshot("doc", title="Paper.pdf", ocr_revision=2),
        ),
    ],
)
def test_project_document_context_diff_detects_chat_visible_revision_changes(
    previous: ProjectDocumentSnapshot,
    current: ProjectDocumentSnapshot,
) -> None:
    diff = project_document_context_diff(
        known_snapshots=(previous,),
        documents=(current,),
    )

    assert diff.added == ()
    assert [event.snapshot for event in diff.changed] == [current]


def test_project_document_context_diff_uses_only_bounded_known_snapshots() -> None:
    document = _snapshot("current-turn-added", title="Current Turn.pdf")
    diff = project_document_context_diff(
        known_snapshots=(),
        documents=(document,),
    )

    assert [event.snapshot.id for event in diff.added] == [document.id]
    assert diff.changed == ()


def test_project_document_snapshot_ledger_uses_revision_schema_v2() -> None:
    document = _snapshot("doc-1", title="Paper.pdf", ocr_revision=2)
    metadata = project_document_snapshot_ledger_to_metadata((document,))

    assert metadata["schema_version"] == 2
    assert project_document_snapshot_ledger_from_metadata(metadata) == (document,)

    metadata["schema_version"] = 1
    with pytest.raises(
        ProjectDocumentSnapshotLedgerInvalidError,
        match="unsupported version",
    ):
        project_document_snapshot_ledger_from_metadata(metadata)
