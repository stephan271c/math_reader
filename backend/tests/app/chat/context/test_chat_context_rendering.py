from __future__ import annotations

from uuid import UUID, uuid4

import pytest
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    SystemMessage,
)

import app.db.models  # noqa: F401
from app.chat.context.current_pdf import (
    CurrentPdfContext,
    CurrentPdfMarkdownLineWindow,
    CurrentPdfPage,
)
from app.chat.context.types import PdfChatContextBaseline
from app.chat.context.mentioned_statements_context import MentionedStatementsContext
from app.chat.context.turn_context_snapshot import (
    TurnContextBuildInputs,
    TurnContextMessage,
    build_turn_context_messages,
)
from app.chat.context.selection_types import (
    ChatSelectionPage,
    ChatSelectionRect,
    ChatSelection,
    MAX_SELECTION_COUNT,
    MAX_SELECTION_PAGES_BODY_CHARS,
    MAX_SELECTION_TEXT_CHARS,
)
from app.chat.context import rendering as selection_rendering
from app.chat.context import project_documents as project_documents_module
from app.chat.context.rendering import (
    render_active_selections_context,
    render_project_documents_context,
)
from app.chat.context.project_document_context_types import ProjectDocumentContextEvent
from app.chat.context.project_documents import project_documents_context_from_snapshots
from app.chat.context.model_document_status import model_document_status
from app.chat.agent.prompt import build_pdf_chat_system_prompt
from app.chat.agent.turn_input import (
    build_current_turn_agent_messages_from_drafts,
    build_pdf_turn_agent_input,
)
from app.documents.enums import DocumentStatus
from app.projects.snapshots import ProjectDocumentSnapshot
from app.statement_index.types import MentionedStatementSnapshot


from tests.app.chat_agent_helpers import _prepared_pdf_chat_context
from tests.app.chat_selection_helpers import admitted_chat_selection


def _rendered_auxiliary_block(content: str, label: str) -> str:
    prefix = f"    {label}"
    start = content.index(prefix)
    if label == "Pages:":
        return content[start : content.index("\n", start)]
    return content[start : content.index("\n    Text:", start)]


def _rendered_auxiliary_body(content: str, label: str) -> str:
    block = _rendered_auxiliary_block(content, label)
    if label == "Pages:":
        return block.removeprefix("    Pages: ")
    return "\n".join(line.removeprefix("    ") for line in block.splitlines()[1:])


def _selection_snapshot(**overrides: object) -> ChatSelection:
    payload: dict[str, object] = {
        "document_id": str(uuid4()),
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}],
            }
        ],
        "text": "x",
    }
    payload.update(overrides)
    return admitted_chat_selection(payload)


def test_pdf_chat_prompt_states_source_reading_and_citation_policy() -> None:
    prompt = build_pdf_chat_system_prompt(
        _prepared_pdf_chat_context(
            project_id=UUID("9db6430f-139d-4c7d-a5ea-1659c16fe3d4"),
            current_pdf=CurrentPdfContext(
                name="Active Paper.pdf", reference="Active Paper.pdf"
            ),
        )
    )

    assert "Answer from available evidence" in prompt
    assert "[source:<source_ref>]" in prompt
    assert "When evidence supplies source_ref" in prompt
    assert "does not supply source_ref, do not invent a marker" in prompt
    assert "never alter, combine, or reconstruct refs" in prompt
    assert "Do not expose document UUIDs, citation IDs" in prompt
    assert "statement indexes, or internal provenance" in prompt
    assert "Read sources using their returned file_path" in prompt
    assert "source_ref identifies evidence for citation" in prompt
    assert "Only create or edit Markdown under /notes/" in prompt
    assert "when the user explicitly asks" in prompt
    assert "otherwise answer only in chat" in prompt
    assert "Save generated Markdown" not in prompt
    for tool_local_term in (
        "scope='current_pdf'",
        "scope='document'",
        "read_file(",
        "next_offset",
        "next_read_ref",
    ):
        assert tool_local_term not in prompt


def test_pdf_chat_prompt_includes_baseline_manifest_and_initial_page() -> None:
    prompt = build_pdf_chat_system_prompt(
        _prepared_pdf_chat_context(
            project_id=UUID("9db6430f-139d-4c7d-a5ea-1659c16fe3d4"),
            context_baseline=PdfChatContextBaseline(
                project_document_snapshots=(
                    ProjectDocumentSnapshot(
                        id="00000000-0000-0000-0000-000000000001",
                        title="Paper.pdf",
                        original_filename="数学 notes & proof.pdf",
                        status="ocr_ready",
                        pipeline_generation_id="generation-1",
                        ocr_revision=1,
                    ),
                ),
                initial_current_pdf=CurrentPdfContext(
                    name="Paper.pdf",
                    reference="数学 notes & proof.pdf",
                    document_id="00000000-0000-0000-0000-000000000001",
                    page=CurrentPdfPage(
                        page_index=6,
                        markdown_window=CurrentPdfMarkdownLineWindow(
                            start_line=201,
                            end_line=246,
                            confidence="high",
                        ),
                    ),
                ),
            ),
        )
    )

    assert '<project_documents count="1" rendered="1" truncated="false">' in prompt
    assert 'document_id="00000000-0000-0000-0000-000000000001"' in prompt
    assert "status=" not in prompt
    assert 'current="true"' in prompt
    assert "<initial_reading_position>" in prompt
    assert "Initial visible page: 7" in prompt
    assert "Document id: 00000000-0000-0000-0000-000000000001" in prompt
    assert "file_path: /documents/00000000-0000-0000-0000-000000000001.md" in prompt
    assert 'source="project" reference="数学 notes &amp; proof.pdf"' in prompt
    assert "start_line: 201" in prompt
    assert "OCR markdown line window for this page: 201-246 (high)" in prompt
    assert "read_file(" not in prompt


def test_generated_context_messages_precede_human_message() -> None:
    human_message_id = uuid4()
    selection = {
        "document_id": "e0a5a4a8-6f71-48c8-b91d-33ac8d004733",
        "document_title": "Active Paper.pdf",
        "pages": [{"page_index": 0, "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}]}],
        "text": "Selected theorem text",
    }
    selection_snapshot = _selection_snapshot(**selection)
    document_id = str(selection_snapshot.document_id)

    drafts = build_turn_context_messages(
        TurnContextBuildInputs(
            selections=[selection_snapshot],
            current_pdf=CurrentPdfContext(
                name="Active Paper.pdf",
                reference="Active Paper.pdf",
                document_id=document_id,
                page=CurrentPdfPage(
                    page_index=0,
                    markdown_window=CurrentPdfMarkdownLineWindow(
                        start_line=10,
                        end_line=12,
                        confidence="high",
                    ),
                ),
            ),
            include_reading_position=True,
        )
    )
    messages = build_current_turn_agent_messages_from_drafts(
        human_message_id=human_message_id,
        human_content="Explain this",
        generated_context_drafts=drafts,
    )

    assert len(drafts) == 2
    assert isinstance(messages[0], SystemMessage)
    assert "<reading_position>" in str(messages[0].content)
    assert '<active_selections count="1">' in str(messages[0].content)
    assert "Document title: Active Paper.pdf" in str(messages[0].content)
    content = str(messages[0].content)
    assert 'source="project" reference="Active Paper.pdf"' in content
    assert f"file_path: /documents/{document_id}.md" in content
    assert "start_line: 10" in content
    assert "Selected theorem text" in content
    assert isinstance(messages[1], HumanMessage)
    assert messages[1].content == "Explain this"


def test_current_turn_agent_input_omits_empty_generated_context_message() -> None:
    human_message_id = uuid4()

    messages = build_current_turn_agent_messages_from_drafts(
        human_message_id=human_message_id,
        human_content="Explain this",
        generated_context_drafts=(),
    )

    assert [type(message) for message in messages] == [HumanMessage]
    assert messages[0].content == "Explain this"


def test_project_document_generated_context_aggregates_by_event_type() -> None:
    added_ids = [str(uuid4()), str(uuid4())]
    changed_ids = [str(uuid4()), str(uuid4())]

    drafts = build_turn_context_messages(
        TurnContextBuildInputs(
            selections=[],
            current_pdf=CurrentPdfContext(),
            project_documents_added=tuple(
                ProjectDocumentContextEvent(
                    snapshot=ProjectDocumentSnapshot(
                        id=document_id,
                        title=f"Added {index}.pdf",
                        original_filename=f"Added {index}.pdf",
                        status="uploaded",
                        pipeline_generation_id="generation-added",
                        ocr_revision=0,
                    ),
                    model_status="no_ocr_markdown",
                )
                for index, document_id in enumerate(added_ids, start=1)
            ),
            project_documents_changed=tuple(
                ProjectDocumentContextEvent(
                    snapshot=ProjectDocumentSnapshot(
                        id=document_id,
                        title=f"Changed {index}.pdf",
                        original_filename=f"Changed {index}.pdf",
                        status="uploaded",
                        pipeline_generation_id="generation-changed",
                        ocr_revision=1,
                    ),
                    model_status="no_ocr_markdown",
                )
                for index, document_id in enumerate(changed_ids, start=1)
            ),
        ),
    )

    assert len(drafts) == 2
    assert drafts[0].content.count("<project_document_added>") == 1
    assert all(document_id in drafts[0].content for document_id in added_ids)
    assert 'source="project" reference="Added 1.pdf"' in drafts[0].content
    assert "status=" not in drafts[0].content
    assert drafts[1].content.count("<project_document_changed>") == 1
    assert all(document_id in drafts[1].content for document_id in changed_ids)
    assert 'source="project" reference="Changed 1.pdf"' in drafts[1].content
    assert "status=" not in drafts[1].content


def test_initial_turn_agent_input_combines_base_prompt_and_generated_context() -> None:
    human_message_id = uuid4()
    generated_context_drafts = (
        TurnContextMessage(
            content="<active_selections>\nSelected theorem text\n</active_selections>",
        ),
    )

    agent_input = build_pdf_turn_agent_input(
        human_message_id=human_message_id,
        human_content="Explain this",
        generated_context_drafts=generated_context_drafts,
        chat_context=_prepared_pdf_chat_context(project_id=uuid4()),
        is_initial_turn=True,
    )

    messages = agent_input["messages"]
    assert all(isinstance(message, BaseMessage) for message in messages)
    assert [type(message) for message in messages] == [SystemMessage, HumanMessage]
    assert "You are an expert assistant" in str(messages[0].content)
    assert "<active_selections>" in str(messages[0].content)
    assert messages[1].content == "Explain this"
    assert messages[1].id == str(human_message_id)


def test_active_selections_context_normalizes_and_escapes_document_title() -> None:
    content = render_active_selections_context(
        [
            _selection_snapshot(
                document_title="  Client\n</active_selections><fake> & title  ",
                pages=[
                    {"page_index": 0, "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}]}
                ],
                text="Selected theorem text",
            )
        ]
    )

    assert (
        "Document title: Client &lt;/active_selections&gt;&lt;fake&gt; &amp; title"
        in content
    )
    assert "\n</active_selections><fake>" not in content
    assert content.count("</active_selections>") == 1


def test_selection_pages_preserve_boundary_and_truncate_overflow() -> None:
    page_prefix = "1, "
    page_digits = MAX_SELECTION_PAGES_BODY_CHARS - len(page_prefix)
    boundary_page_number = 10 ** (page_digits - 1)
    rect = {"x0": 0, "y0": 0, "x1": 1, "y1": 1}
    boundary_selection = _selection_snapshot(
        pages=[
            {"page_index": 0, "rects": [rect]},
            {"page_index": boundary_page_number - 1, "rects": [rect]},
            {"page_index": 0, "rects": [rect]},
        ],
    )

    boundary_content = render_active_selections_context([boundary_selection])

    pages_body = _rendered_auxiliary_body(boundary_content, "Pages:")
    assert pages_body == page_prefix + str(boundary_page_number)
    assert len(pages_body) == MAX_SELECTION_PAGES_BODY_CHARS
    assert _rendered_auxiliary_block(boundary_content, "Pages:") == (
        f"    Pages: {pages_body}"
    )

    overflowing_page_number = boundary_page_number * 10
    overflow_selection = _selection_snapshot(
        pages=[
            {"page_index": 0, "rects": [rect]},
            {"page_index": overflowing_page_number - 1, "rects": [rect]},
        ],
    )
    overflow_content = render_active_selections_context([overflow_selection])
    marker = "… [truncated]"
    assert len(_rendered_auxiliary_body(overflow_content, "Pages:")) == (
        MAX_SELECTION_PAGES_BODY_CHARS
    )
    assert _rendered_auxiliary_body(overflow_content, "Pages:").endswith(marker)
    assert "<selected_text>x</selected_text>" in overflow_content


def test_large_pages_collection_stops_after_body_exhaustion() -> None:
    rect = ChatSelectionRect(x0=0, y0=0, x1=1, y1=1)

    class ManyPages(list[ChatSelectionPage]):
        consumed = 0

        def __iter__(self):
            for index in range(10_000):
                self.consumed += 1
                if self.consumed > 250:
                    raise AssertionError("pages were consumed after body exhaustion")
                yield ChatSelectionPage(page_index=index, rects=(rect,))

    pages = ManyPages()
    rendered = selection_rendering._render_selection_pages_block(pages)

    assert pages.consumed < 250
    assert len(rendered.removeprefix("Pages: ")) == MAX_SELECTION_PAGES_BODY_CHARS
    assert rendered.endswith("… [truncated]")


def test_each_of_32_selections_receives_a_fresh_page_body_budget() -> None:
    overflowing_page_number = 10**MAX_SELECTION_PAGES_BODY_CHARS
    selections = []
    for index in range(MAX_SELECTION_COUNT):
        selections.append(
            _selection_snapshot(
                document_id=str(UUID(int=index + 1)),
                pages=[
                    {
                        "page_index": overflowing_page_number - 1,
                        "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}],
                    }
                ],
            )
        )

    content = render_active_selections_context(selections)

    assert content.startswith(f'<active_selections count="{MAX_SELECTION_COUNT}">')
    for index in range(MAX_SELECTION_COUNT):
        selection_start = content.index(f'<selection index="{index + 1}">')
        selection_end = content.index("  </selection>", selection_start)
        rendered_selection = content[selection_start:selection_end]
        pages_body = _rendered_auxiliary_body(rendered_selection, "Pages:")
        assert len(pages_body) == MAX_SELECTION_PAGES_BODY_CHARS
        assert pages_body.endswith("… [truncated]")


def test_selection_rendering_preserves_full_text_and_ordinary_page_ordering() -> None:
    selected_text = "t" * MAX_SELECTION_TEXT_CHARS
    rect = {"x0": 0, "y0": 0, "x1": 1, "y1": 1}
    selection = _selection_snapshot(
        pages=[
            {"page_index": 2, "rects": [rect]},
            {"page_index": 0, "rects": [rect]},
            {"page_index": 2, "rects": [rect]},
            {"page_index": 1, "rects": [rect]},
        ],
        text=selected_text,
    )

    content = render_active_selections_context([selection])

    assert _rendered_auxiliary_body(content, "Pages:") == "1, 2, 3"
    assert f"<selected_text>{selected_text}</selected_text>" in content


def test_active_selections_context_renders_multiple_documents_in_append_order() -> None:
    selections = [
        _selection_snapshot(
            document_title="A.pdf",
            pages=[
                {
                    "page_index": 0,
                    "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}],
                }
            ],
            text="first excerpt",
        ),
        _selection_snapshot(
            document_title="B.pdf",
            pages=[
                {
                    "page_index": 2,
                    "rects": [{"x0": 1, "y0": 1, "x1": 2, "y1": 2}],
                }
            ],
            text="second excerpt",
        ),
    ]

    content = render_active_selections_context(selections)

    assert content.startswith('<active_selections count="2">')
    assert content.count("<selection index=") == 2
    assert content.index('<selection index="1">') < content.index("first excerpt")
    assert content.index("first excerpt") < content.index('<selection index="2">')
    assert content.index('<selection index="2">') < content.index("second excerpt")


def test_generated_context_omits_reading_position_when_not_changed() -> None:
    drafts = build_turn_context_messages(
        TurnContextBuildInputs(
            selections=[],
            current_pdf=CurrentPdfContext(
                name="Active Paper.pdf",
                reference="Active Paper.pdf",
                document_id="e0a5a4a8-6f71-48c8-b91d-33ac8d004733",
            ),
        )
    )

    assert drafts == ()


def test_project_document_manifest_is_bounded_and_escaped() -> None:
    documents = [
        ProjectDocumentSnapshot(
            id=str(uuid4()),
            title='A <bad "title">.pdf',
            original_filename='A <bad "title">.pdf',
            status=DocumentStatus.ocr_ready.value,
            pipeline_generation_id=str(uuid4()),
            ocr_revision=1,
        )
        for _ in range(3)
    ]
    current_id = documents[1].id

    context = project_documents_context_from_snapshots(
        documents=documents,
        current_document_id=current_id,
    )
    rendered = render_project_documents_context(context)

    assert rendered is not None
    assert '<project_documents count="3" rendered="3" truncated="false">' in rendered
    assert 'current="true"' in rendered
    assert "&lt;bad &quot;title&quot;&gt;" in rendered
    assert "status=" not in rendered


def test_project_document_manifest_exact_format() -> None:
    rendered = render_project_documents_context(
        {
            "total_count": 3,
            "included_count": 2,
            "truncated": True,
            "items": [
                {
                    "id": "00000000-0000-0000-0000-000000000001",
                    "title": "Current <Paper>.pdf",
                    "source": "project",
                    "reference": "Current <Paper>.pdf",
                    "is_current": True,
                },
                {
                    "id": "00000000-0000-0000-0000-000000000002",
                    "title": "Pending.pdf",
                    "source": "project",
                    "reference": "Pending.pdf",
                    "is_current": False,
                },
            ],
        }
    )

    assert rendered == (
        '<project_documents count="3" rendered="2" truncated="true">\n'
        '1. title="Current &lt;Paper&gt;.pdf" '
        'document_id="00000000-0000-0000-0000-000000000001" source="project" '
        'reference="Current &lt;Paper&gt;.pdf" file_path="/documents/00000000-0000-0000-0000-000000000001.md" current="true"\n'
        '2. title="Pending.pdf" document_id="00000000-0000-0000-0000-000000000002" '
        'source="project" reference="Pending.pdf" file_path="/documents/00000000-0000-0000-0000-000000000002.md"\n'
        "... 1 more documents omitted from initial context.\n"
        "</project_documents>"
    )


def test_project_document_projection_derives_order_counts_status_and_current(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    documents = [
        ProjectDocumentSnapshot(
            id="00000000-0000-0000-0000-000000000003",
            title="Pending first.pdf",
            original_filename="Pending first.pdf",
            status="uploaded",
            pipeline_generation_id="generation-pending-first",
            ocr_revision=0,
        ),
        ProjectDocumentSnapshot(
            id="00000000-0000-0000-0000-000000000004",
            title="OCR ready.pdf",
            original_filename="OCR ready.pdf",
            status="uploaded",
            pipeline_generation_id="generation-ocr-ready",
            ocr_revision=1,
        ),
        ProjectDocumentSnapshot(
            id="00000000-0000-0000-0000-000000000005",
            title="Current.pdf",
            original_filename="Current.pdf",
            status="indexed",
            pipeline_generation_id="generation-current",
            ocr_revision=1,
        ),
        ProjectDocumentSnapshot(
            id="00000000-0000-0000-0000-000000000006",
            title="Pending last.pdf",
            original_filename="Pending last.pdf",
            status="uploaded",
            pipeline_generation_id="generation-pending-last",
            ocr_revision=0,
        ),
    ]
    monkeypatch.setattr(project_documents_module, "MAX_PROJECT_DOCUMENT_ENTRIES", 2)

    context = project_documents_context_from_snapshots(
        documents=documents,
        current_document_id="00000000-0000-0000-0000-000000000005",
    )

    assert context == {
        "total_count": 4,
        "included_count": 2,
        "truncated": True,
        "items": [
            {
                "id": "00000000-0000-0000-0000-000000000005",
                "title": "Current.pdf",
                "source": "project",
                "reference": "Current.pdf",
                "is_current": True,
            },
            {
                "id": "00000000-0000-0000-0000-000000000004",
                "title": "OCR ready.pdf",
                "source": "project",
                "reference": "OCR ready.pdf",
                "is_current": False,
            },
        ],
    }


def test_project_document_manifest_omits_processing_status() -> None:
    rendered = render_project_documents_context(
        {
            "total_count": 1,
            "included_count": 1,
            "truncated": False,
            "items": [
                {
                    "id": "00000000-0000-0000-0000-000000000001",
                    "title": "Paper.pdf",
                    "source": "project",
                    "reference": "Paper.pdf",
                    "is_current": False,
                }
            ],
        }
    )

    assert rendered is not None
    assert "status=" not in rendered


def test_model_document_status_maps_internal_document_state() -> None:
    for raw_status in ("uploaded", "ocr_pending", "failed"):
        assert model_document_status(raw_status) == "no_ocr_markdown"

    for raw_status in (
        "ocr_ready",
        "statements_pending",
        "statements_ready",
        "statement_failed",
        "indexing_pending",
        "chunks_pending",
        "indexing_failed",
    ):
        assert model_document_status(raw_status) == "ocr_markdown_no_rag_chunks"

    # DocumentStatus.indexed is still emitted by the current DB pipeline.
    assert model_document_status("indexed") == "fully_indexed"
    assert model_document_status("indexed", has_ocr_markdown=True) == "fully_indexed"
    assert (
        model_document_status("uploaded", has_ocr_markdown=True)
        == "ocr_markdown_no_rag_chunks"
    )


def test_project_document_manifest_does_not_render_current_model_status() -> None:
    document = ProjectDocumentSnapshot(
        id=str(uuid4()),
        title="OCR Ready.pdf",
        original_filename="OCR Ready.pdf",
        status=DocumentStatus.ocr_ready.value,
        pipeline_generation_id=str(uuid4()),
        ocr_revision=1,
    )

    context = project_documents_context_from_snapshots(
        documents=[document],
        current_document_id=None,
    )
    rendered = render_project_documents_context(context)

    assert rendered is not None
    assert "status=" not in rendered


def test_mentioned_rendering_uses_enclosing_document_and_all_children() -> None:
    snapshot = MentionedStatementsContext(
        document_id="00000000-0000-0000-0000-000000000001",
        document_title="Historical & Paper.pdf",
        document_reference="Historical & Paper.pdf",
        mentioned_statements=(
            MentionedStatementSnapshot(
                statement_index=2,
                name="Theorem 2",
                reference_names=("Lemma 1",),
                used_by_names=(),
                markdown_start_line=10,
                markdown_end_line=12,
                proof_markdown_start_line=14,
                proof_markdown_end_line=18,
            ),
            MentionedStatementSnapshot(
                statement_index=3,
                name="Corollary 3",
                reference_names=(),
                used_by_names=("Proposition 4",),
                markdown_start_line=None,
                markdown_end_line=20,
                proof_markdown_start_line=None,
                proof_markdown_end_line=None,
            ),
        ),
    )

    rendered = snapshot.render()

    assert 'document_id="00000000-0000-0000-0000-000000000001"' in rendered
    assert 'document_title="Historical &amp; Paper.pdf"' in rendered
    assert 'source="project" reference="Historical &amp; Paper.pdf"' in rendered
    assert "- Theorem 2" in rendered
    assert "markdown_lines: 10-12" in rendered
    assert "start_line: 10" in rendered
    assert "proof_markdown_lines: 14-18" in rendered
    assert "references: Lemma 1" in rendered
    assert "- Corollary 3" in rendered
    assert "markdown_lines: 20" in rendered
    assert "used_by: Proposition 4" in rendered
