from __future__ import annotations

from uuid import uuid4

from app.chat.context.generated_metadata import project_document_events_context_metadata
from app.chat.context.generated_records import ProjectDocumentGeneratedContext
from app.chat.context.project_document_context_types import ProjectDocumentContextEvent
from app.chat.context.project_documents import project_document_context_diff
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
    baseline: PdfChatContextBaseline = {
        "projectDocuments": {
            "total_count": 2,
            "rendered_count": 2,
            "truncated": False,
            "items": [
                {
                    "id": changed_before.id,
                    "title": changed_before.title,
                    "status": "no_ocr_markdown",
                    "is_current": False,
                },
                {
                    "id": unchanged.id,
                    "title": unchanged.title,
                    "status": "no_ocr_markdown",
                    "is_current": False,
                },
            ],
        },
        "projectDocumentSnapshots": [
            changed_before.to_metadata(),
            unchanged.to_metadata(),
        ],
        "initialCurrentPdfName": None,
        "initialCurrentPdfDocumentId": None,
        "initialCurrentPdfPage": None,
    }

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
        item={
            "id": document.id,
            "title": document.title,
            "status": "uploaded",
            "is_current": False,
        },
        snapshot=document,
    )
    generated_record = ProjectDocumentGeneratedContext(
        event="project_document_added",
        human_message_id=human_message_id,
        metadata_json=project_document_events_context_metadata((event,)),
        project_document_events=(event,),
    )
    loader = CountingProjectDocumentLoader([document])
    baseline: PdfChatContextBaseline = {
        "projectDocuments": {
            "total_count": 0,
            "rendered_count": 0,
            "truncated": False,
            "items": [],
        },
        "projectDocumentSnapshots": [],
        "initialCurrentPdfName": None,
        "initialCurrentPdfDocumentId": None,
        "initialCurrentPdfPage": None,
    }

    diff = await project_document_context_diff(
        baseline=baseline,
        generated_context_records=(generated_record,),
        human_message_id=human_message_id,
        document_loader=loader,
    )

    assert [event.snapshot.id for event in diff.added] == [document.id]
    assert diff.changed == ()
