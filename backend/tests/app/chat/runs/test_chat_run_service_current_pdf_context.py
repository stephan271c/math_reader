from __future__ import annotations

from typing import Any, cast
from uuid import UUID, uuid4

import pytest

from app.chat.context.current_pdf import (
    CurrentPdfContext,
    CurrentPdfMarkdownLineWindow,
    CurrentPdfPage,
    CurrentPdfStateInvariantError,
)
from app.chat.context.rendering import render_reading_position_context
from app.chat.context.types import PdfChatContextBaseline
from app.chat.runs.current_pdf import (
    ResolvedCurrentPdf,
    resolve_current_pdf_for_workspace,
    should_add_new_reading_position,
)
from app.chat.runs.mentioned_statements import mentioned_statements_for_current_pdf
from app.chat.runs.turn_context import should_include_checkpoint_reading_position
from app.chat.exceptions import ChatCurrentDocumentInvalidError
from app.chat.thread_workspace_state import ThreadWorkspaceState
from app.projects.snapshots import ProjectDocumentSnapshot
from app.statement_index.types import MentionedStatementSnapshot


def _baseline(current_pdf: CurrentPdfContext) -> PdfChatContextBaseline:
    return PdfChatContextBaseline(
        project_document_snapshots=(),
        initial_current_pdf=current_pdf,
    )


class _DocumentLoader:
    def __init__(self, documents: list[ProjectDocumentSnapshot]) -> None:
        self.documents = documents
        self.list_calls = 0
        self.lookup_calls = 0

    async def list(self) -> list[ProjectDocumentSnapshot]:
        self.list_calls += 1
        return list(self.documents)

    async def documents_by_id(self) -> dict[UUID, ProjectDocumentSnapshot]:
        self.lookup_calls += 1
        return {UUID(document.id): document for document in self.documents}


async def test_workspace_without_active_document_produces_empty_current_pdf() -> None:
    loader = _DocumentLoader([])
    workspace = ThreadWorkspaceState(
        schema_version=1,
        open_document_ids=(),
        active_document_id=None,
        page_by_document_id={},
    )

    resolved_current_pdf = await resolve_current_pdf_for_workspace(
        session=cast(Any, None),
        workspace_state=workspace,
        document_loader=cast(Any, loader),
    )

    assert resolved_current_pdf.context == CurrentPdfContext()
    assert resolved_current_pdf.active_document_id is None
    assert resolved_current_pdf.document is None
    assert loader.list_calls == 0
    assert loader.lookup_calls == 0


async def test_active_document_without_page_uses_trusted_backend_title() -> None:
    document_id = uuid4()
    document = ProjectDocumentSnapshot(
        id=str(document_id),
        title="Trusted backend title.pdf",
        original_filename="stored name – 数学.pdf",
        status="uploaded",
        pipeline_generation_id="generation-trusted",
        ocr_revision=0,
    )
    loader = _DocumentLoader([document])
    workspace = ThreadWorkspaceState(
        schema_version=1,
        open_document_ids=(document_id,),
        active_document_id=document_id,
        page_by_document_id={},
    )

    resolved_current_pdf = await resolve_current_pdf_for_workspace(
        session=cast(Any, None),
        workspace_state=workspace,
        document_loader=cast(Any, loader),
    )

    assert resolved_current_pdf.context == CurrentPdfContext(
        name="Trusted backend title.pdf",
        reference="stored name – 数学.pdf",
        document_id=str(document_id),
        page=None,
    )
    assert resolved_current_pdf.active_document_id == document_id
    assert resolved_current_pdf.document is document
    assert loader.list_calls == 0
    assert loader.lookup_calls == 1


async def test_admitted_current_pdf_reaches_mentions_without_second_loader_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()
    document = ProjectDocumentSnapshot(
        id=str(document_id),
        title="Admitted.pdf",
        original_filename="Admitted.pdf",
        status="uploaded",
        pipeline_generation_id="generation-admitted",
        ocr_revision=0,
    )
    loader = _DocumentLoader([document])
    workspace = ThreadWorkspaceState(
        schema_version=1,
        open_document_ids=(document_id,),
        active_document_id=document_id,
        page_by_document_id={},
    )
    resolved = await resolve_current_pdf_for_workspace(
        session=cast(Any, None),
        workspace_state=workspace,
        document_loader=cast(Any, loader),
    )
    query: dict[str, object] = {}
    statement = MentionedStatementSnapshot(
        statement_index=1,
        name="Lemma 1",
        reference_names=(),
        used_by_names=(),
        markdown_start_line=None,
        markdown_end_line=None,
        proof_markdown_start_line=None,
        proof_markdown_end_line=None,
    )

    async def resolve_mentions(*, session: object, document_id, text: str):
        query.update(session=session, document_id=document_id, text=text)
        return (statement,)

    monkeypatch.setattr(
        "app.chat.runs.mentioned_statements.resolve_mentioned_statement_context",
        resolve_mentions,
    )
    mentioned = await mentioned_statements_for_current_pdf(
        session=cast(Any, None),
        current_pdf=resolved,
        human_content="Lemma 1",
    )

    assert loader.list_calls == 0
    assert loader.lookup_calls == 1
    assert query["document_id"] == document_id
    assert mentioned is not None
    assert mentioned.document_id == document.id
    assert mentioned.document_title == document.title
    assert mentioned.mentioned_statements == (statement,)


async def test_no_current_pdf_skips_loader_and_mention_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loader = _DocumentLoader([])
    workspace = ThreadWorkspaceState(
        schema_version=1,
        open_document_ids=(),
        active_document_id=None,
        page_by_document_id={},
    )

    async def fail_resolve_mentions(**kwargs):
        raise AssertionError(f"unexpected mention query: {kwargs}")

    monkeypatch.setattr(
        "app.chat.runs.mentioned_statements.resolve_mentioned_statement_context",
        fail_resolve_mentions,
    )
    resolved = await resolve_current_pdf_for_workspace(
        session=cast(Any, None),
        workspace_state=workspace,
        document_loader=cast(Any, loader),
    )

    assert (
        await mentioned_statements_for_current_pdf(
            session=cast(Any, None),
            current_pdf=resolved,
            human_content="Lemma 1",
        )
        is None
    )
    assert loader.list_calls == 0
    assert loader.lookup_calls == 0


async def test_foreign_active_document_is_rejected_at_workspace_admission() -> None:
    foreign_document_id = uuid4()
    loader = _DocumentLoader([])
    workspace = ThreadWorkspaceState(
        schema_version=1,
        open_document_ids=(foreign_document_id,),
        active_document_id=foreign_document_id,
        page_by_document_id={},
    )

    with pytest.raises(ChatCurrentDocumentInvalidError) as exc_info:
        await resolve_current_pdf_for_workspace(
            session=cast(Any, None),
            workspace_state=workspace,
            document_loader=cast(Any, loader),
        )

    assert exc_info.value.status_code == 422
    assert exc_info.value.code == "chat_current_document_invalid"
    assert exc_info.value.message == (
        "Current PDF document is not linked to the thread project."
    )
    assert loader.list_calls == 0
    assert loader.lookup_calls == 1


def test_resolved_current_pdf_rejects_partial_or_mismatched_facts() -> None:
    document_id = uuid4()
    document = ProjectDocumentSnapshot(
        id=str(document_id),
        title="Admitted.pdf",
        original_filename="Admitted.pdf",
        status="uploaded",
        pipeline_generation_id="generation-admitted",
        ocr_revision=0,
    )

    with pytest.raises(ValueError, match="complete"):
        ResolvedCurrentPdf(
            context=CurrentPdfContext(),
            active_document_id=document_id,
            document=None,
        )
    with pytest.raises(ValueError, match="same document"):
        ResolvedCurrentPdf(
            context=CurrentPdfContext(
                name=document.title,
                reference=document.title,
                document_id=str(uuid4()),
            ),
            active_document_id=document_id,
            document=document,
        )


def test_unmapped_page_is_immutable_and_renders_derived_page_number() -> None:
    document_id = str(uuid4())
    current_pdf = CurrentPdfContext(
        name="Paper.pdf",
        reference="Paper.pdf",
        document_id=document_id,
        page=CurrentPdfPage(page_index=2, markdown_window=None),
    )

    rendered = render_reading_position_context(current_pdf)

    assert rendered is not None
    assert "Current visible page: 3" in rendered
    assert "OCR markdown line window for this page: unavailable" in rendered
    assert current_pdf.to_metadata() == {
        "name": "Paper.pdf",
        "reference": "Paper.pdf",
        "document_id": document_id,
        "page": {"page_index": 2, "markdown_window": None},
    }


@pytest.mark.parametrize(
    ("start_line", "end_line", "confidence"),
    [
        (0, 1, "high"),
        (-1, 1, "high"),
        (3, 2, "high"),
        (1, 2, "low"),
    ],
)
def test_markdown_window_rejects_impossible_values(
    start_line: int,
    end_line: int,
    confidence: str,
) -> None:
    with pytest.raises(ValueError):
        CurrentPdfMarkdownLineWindow(
            start_line=start_line,
            end_line=end_line,
            confidence=confidence,  # type: ignore[arg-type]
        )


def test_page_requires_enclosing_document_identity() -> None:
    with pytest.raises(ValueError, match="enclosing document"):
        CurrentPdfContext(
            page=CurrentPdfPage(page_index=0, markdown_window=None),
        )


@pytest.mark.parametrize("page_index", [-1, True, 1.5])
def test_page_rejects_negative_or_non_strict_index(page_index: object) -> None:
    with pytest.raises(ValueError, match="non-negative integer"):
        CurrentPdfPage(
            page_index=page_index,  # type: ignore[arg-type]
            markdown_window=None,
        )


def test_exact_metadata_round_trip_returns_fresh_containers() -> None:
    current_pdf = CurrentPdfContext(
        name="Paper.pdf",
        reference="Paper.pdf",
        document_id="doc-1",
        page=CurrentPdfPage(
            page_index=1,
            markdown_window=CurrentPdfMarkdownLineWindow(
                start_line=10,
                end_line=14,
                confidence="medium",
            ),
        ),
    )
    metadata = current_pdf.to_metadata()
    page = metadata["page"]
    assert page is not None
    page["page_index"] = 99
    window = page["markdown_window"]
    assert window is not None
    window["start_line"] = 999

    assert CurrentPdfContext.from_metadata(current_pdf.to_metadata()) == current_pdf
    assert current_pdf.page is not None
    assert current_pdf.page.page_number == 2
    assert current_pdf.to_metadata()["page"] == {
        "page_index": 1,
        "markdown_window": {
            "start_line": 10,
            "end_line": 14,
            "confidence": "medium",
        },
    }


def test_metadata_requires_complete_markdown_window() -> None:
    with pytest.raises(CurrentPdfStateInvariantError):
        CurrentPdfContext.from_metadata(
            {
                "name": "Paper.pdf",
                "reference": "Paper.pdf",
                "document_id": "doc-1",
                "page": {
                    "page_index": 0,
                    "markdown_window": {"start_line": 1, "end_line": 2},
                },
            }
        )


def test_mapping_availability_changes_position_but_confidence_alone_does_not() -> None:
    document_id = str(uuid4())
    unmapped = CurrentPdfContext(
        name="Paper.pdf",
        reference="Paper.pdf",
        document_id=document_id,
        page=CurrentPdfPage(page_index=0, markdown_window=None),
    )
    high = CurrentPdfContext(
        name="Paper.pdf",
        reference="Paper.pdf",
        document_id=document_id,
        page=CurrentPdfPage(
            page_index=0,
            markdown_window=CurrentPdfMarkdownLineWindow(
                start_line=4,
                end_line=8,
                confidence="high",
            ),
        ),
    )
    medium = CurrentPdfContext(
        name="Paper.pdf",
        reference="Paper.pdf",
        document_id=document_id,
        page=CurrentPdfPage(
            page_index=0,
            markdown_window=CurrentPdfMarkdownLineWindow(
                start_line=4,
                end_line=8,
                confidence="medium",
            ),
        ),
    )

    assert should_add_new_reading_position(
        current_pdf=high,
        baseline=_baseline(unmapped),
        latest_reading_position=None,
    )
    assert not should_add_new_reading_position(
        current_pdf=medium,
        baseline=_baseline(unmapped),
        latest_reading_position=high,
    )


def test_sparse_reading_position_sequence_uses_last_announced_position() -> None:
    document_id = str(uuid4())
    page_a = CurrentPdfContext(
        name="Paper.pdf",
        reference="Paper.pdf",
        document_id=document_id,
        page=CurrentPdfPage(page_index=0, markdown_window=None),
    )
    page_b = CurrentPdfContext(
        name="Paper.pdf",
        reference="Paper.pdf",
        document_id=document_id,
        page=CurrentPdfPage(page_index=1, markdown_window=None),
    )
    baseline = _baseline(page_a)
    last_announced: CurrentPdfContext | None = None
    emitted: list[bool] = []

    for current_pdf in (page_a, page_b, page_a, page_b):
        should_emit = should_add_new_reading_position(
            current_pdf=current_pdf,
            baseline=baseline,
            latest_reading_position=last_announced,
        )
        emitted.append(should_emit)
        if should_emit:
            last_announced = current_pdf

    assert emitted == [False, True, False, False]
    assert last_announced == page_b


def test_checkpoint_reading_position_announces_changed_page_once() -> None:
    current = CurrentPdfContext(
        name="Paper.pdf",
        reference="Paper.pdf",
        document_id=str(uuid4()),
        page=CurrentPdfPage(page_index=7, markdown_window=None),
    )

    assert should_include_checkpoint_reading_position(
        is_initial_turn=False,
        current_pdf=current,
        latest_reading_position=None,
    )
    assert not should_include_checkpoint_reading_position(
        is_initial_turn=False,
        current_pdf=current,
        latest_reading_position=current,
    )
