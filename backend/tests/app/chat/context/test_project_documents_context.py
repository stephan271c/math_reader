from __future__ import annotations

from uuid import uuid4

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.generated_records import GeneratedContextRecord
from app.chat.context.generated_snapshots import ProjectDocumentsContextSnapshot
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


def _baseline(
    snapshots: list[ProjectDocumentSnapshot] | None = None,
) -> PdfChatContextBaseline:
    return PdfChatContextBaseline(
        schema_version=PdfChatContextBaseline.SCHEMA_VERSION,
        project_document_snapshots=tuple(snapshots or []),
        initial_current_pdf=CurrentPdfContext(),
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
