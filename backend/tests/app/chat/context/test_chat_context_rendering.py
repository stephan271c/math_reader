from __future__ import annotations

from uuid import UUID, uuid4

import pytest
from langchain_core.messages import (
    AIMessage,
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
from app.chat.context.events.registry import (
    GeneratedContextBuildInputs,
    build_generated_context_drafts,
)
from app.chat.context.generated_types import GeneratedContextMessageDraft
from app.chat.context.generated_snapshots import (
    ActiveSelectionsContextSnapshot,
    MentionedStatementsContextSnapshot,
)
from app.chat.context.model_document_status import ModelDocumentStatus
from app.chat.context.selection_types import (
    ChatSelectionPageSnapshot,
    ChatSelectionRectSnapshot,
    ChatSelectionSnapshot,
    MAX_SELECTION_COUNT,
    MAX_SELECTION_PAGES_BODY_CHARS,
    MAX_SELECTION_STATEMENTS_BODY_CHARS,
    MAX_SELECTION_TEXT_CHARS,
)
from app.chat.context import rendering as selection_rendering
from app.chat.context import project_documents as project_documents_module
from app.chat.context.rendering import (
    render_active_selections_context,
    render_project_documents_context,
)
from app.chat.context.persisted_generated import (
    persisted_chat_messages_to_langchain_messages,
)
from app.chat.context.project_document_context_types import ProjectDocumentContextEvent
from app.chat.context.project_documents import project_documents_context_from_snapshots
from app.chat.context.model_document_status import model_document_status
from app.chat.agent.prompt import build_pdf_chat_system_prompt
from app.chat.agent.turn_input import (
    build_current_turn_agent_messages_from_drafts,
    build_pdf_turn_agent_input,
)
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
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


def _selection_snapshot(**overrides: object) -> ChatSelectionSnapshot:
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


def _selection_with_statement_names(
    names: list[str],
    **overrides: object,
) -> ChatSelectionSnapshot:
    indices = list(range(1, len(names) + 1))
    return _selection_snapshot(
        statements=[
            {"statement_index": index, "name": name}
            for index, name in zip(indices, names, strict=True)
        ],
        selection_expansion={
            "original_offsets": {"start": 0, "end": 1},
            "expanded_offsets": {"start": 0, "end": 1},
            "threshold": 0.5,
            "expanded_statement_indices": indices,
            "expanded_statement_names": names,
        },
        **overrides,
    )


def _statement_names_filling_body(*, overflow: int = 0) -> list[str]:
    lengths = [280] * 6
    lengths.append(
        MAX_SELECTION_STATEMENTS_BODY_CHARS
        - len("- ")
        - sum(lengths)
        - len("\n- ") * 6
        + overflow
    )
    return [str(index) + "s" * (length - 1) for index, length in enumerate(lengths)]


def _turn_context_snapshot(frozen_model_context: str) -> dict[str, object]:
    return {
        "version": 1,
        "frozen_model_context": frozen_model_context,
        "selections": [],
        "project_documents_added": [],
        "project_documents_changed": [],
        "mentioned_statements": None,
        "emitted_reading_position": None,
        "last_announced_reading_position": None,
    }


def test_pdf_chat_prompt_excludes_turn_context() -> None:
    prompt = build_pdf_chat_system_prompt(
        _prepared_pdf_chat_context(
            project_id=UUID("9db6430f-139d-4c7d-a5ea-1659c16fe3d4"),
            current_pdf=CurrentPdfContext(name="Active Paper.pdf"),
        )
    )

    assert "Current open PDF: Active Paper.pdf" not in prompt
    assert "Active PDF selection:" not in prompt
    assert "Pages: 1" not in prompt
    assert "Selected theorem text" not in prompt
    assert "scope='current_pdf'" in prompt
    assert "statement_search" in prompt
    assert "reference graph" in prompt
    assert "inspect_active_selections" not in prompt


def test_pdf_chat_prompt_handles_empty_baseline_context() -> None:
    prompt = build_pdf_chat_system_prompt(
        _prepared_pdf_chat_context(
            project_id=UUID("9db6430f-139d-4c7d-a5ea-1659c16fe3d4")
        )
    )

    assert "Turn context:" not in prompt
    assert "Current open PDF: none" not in prompt
    assert "Active PDF selection: none" not in prompt


def test_pdf_chat_prompt_includes_baseline_manifest_and_initial_page() -> None:
    prompt = build_pdf_chat_system_prompt(
        _prepared_pdf_chat_context(
            project_id=UUID("9db6430f-139d-4c7d-a5ea-1659c16fe3d4"),
            context_baseline={
                "schemaVersion": 3,
                "projectDocumentSnapshots": [
                    {
                        "id": "doc-1",
                        "title": "Paper.pdf",
                        "status": "ocr_ready",
                        "checksum_sha256": None,
                        "source_pdf_sha256": None,
                        "ocr_markdown_sha256": "ocr-markdown",
                        "ocr_blocks_sha256": None,
                    }
                ],
                "initialCurrentPdf": {
                    "name": "Paper.pdf",
                    "document_id": "doc-1",
                    "page": {
                        "page_index": 6,
                        "markdown_window": {
                            "start_line": 201,
                            "end_line": 246,
                            "confidence": "high",
                        },
                    },
                },
            },
        )
    )

    assert '<project_documents count="1" rendered="1" truncated="false">' in prompt
    assert 'document_id="doc-1"' in prompt
    assert 'status="ocr_markdown_no_rag_chunks"' in prompt
    assert 'status="ocr_ready"' not in prompt
    assert "has_ocr" not in prompt
    assert 'current="true"' in prompt
    assert "<initial_reading_position>" in prompt
    assert "Initial visible page: 7" in prompt
    assert 'read_file(document_id="doc-1", offset=201, limit=46)' in prompt


def test_generated_context_messages_precede_human_message() -> None:
    human_message_id = uuid4()
    selection = {
        "document_id": "e0a5a4a8-6f71-48c8-b91d-33ac8d004733",
        "document_title": "Active Paper.pdf",
        "pages": [{"page_index": 0, "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}]}],
        "text": "Selected theorem text",
        "statements": [
            {
                "statement_index": 2,
                "name": "Theorem 2",
                "references": [1],
                "used_by": [3],
                "reference_names": ["Lemma 1"],
                "used_by_names": ["Corollary 3"],
                "matched_parts": ["statement"],
                "coverage": 0.75,
                "markdown_location": {
                    "start_line": 10,
                    "end_line": 12,
                    "start_offset": 100,
                    "end_offset": 180,
                },
                "proof_markdown_location": {
                    "start_line": 13,
                    "end_line": 30,
                    "start_offset": 181,
                    "end_offset": 620,
                },
            }
        ],
        "selection_expansion": {
            "original_offsets": {"start": 0, "end": 22},
            "expanded_offsets": {"start": 0, "end": 22},
            "threshold": 0.5,
            "expanded_statement_indices": [2],
            "expanded_statement_names": ["Theorem 2"],
        },
    }
    selection_snapshot = _selection_snapshot(**selection)
    document_id = str(selection_snapshot.document_id)

    drafts = build_generated_context_drafts(
        GeneratedContextBuildInputs(
            selections=[selection_snapshot],
            current_pdf=CurrentPdfContext(
                name="Active Paper.pdf",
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

    assert [draft.event for draft in drafts] == [
        "reading_position",
        "active_selections",
    ]
    assert isinstance(messages[0], SystemMessage)
    assert "<reading_position>" in str(messages[0].content)
    assert '<active_selections count="1">' in str(messages[0].content)
    assert "Document title: Active Paper.pdf" in str(messages[0].content)
    content = str(messages[0].content)
    assert "Statements:\n    - Theorem 2" in content
    assert "references: Lemma 1" in content
    assert "used_by: Corollary 3" in content
    assert "Selected theorem text" in content
    for hidden_detail in (
        "Expanded statements",
        "coverage",
        "matched",
        "markdown_lines",
        "markdown_offsets",
        "proof_markdown_lines",
        "proof_markdown_offsets",
        "index 2",
        "references: 1",
        "used_by: 3",
    ):
        assert hidden_detail not in content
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

    drafts = build_generated_context_drafts(
        GeneratedContextBuildInputs(
            selections=[],
            current_pdf=CurrentPdfContext(),
            project_documents_added=tuple(
                ProjectDocumentContextEvent(
                    snapshot=ProjectDocumentSnapshot(
                        id=document_id,
                        title=f"Added {index}.pdf",
                        status="uploaded",
                        checksum_sha256=None,
                        source_pdf_sha256=None,
                        ocr_markdown_sha256=None,
                        ocr_blocks_sha256=None,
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
                        status="uploaded",
                        checksum_sha256=None,
                        source_pdf_sha256=None,
                        ocr_markdown_sha256="ocr",
                        ocr_blocks_sha256=None,
                    ),
                    model_status="no_ocr_markdown",
                )
                for index, document_id in enumerate(changed_ids, start=1)
            ),
        ),
    )

    assert [draft.event for draft in drafts] == [
        "project_document_added",
        "project_document_changed",
    ]
    assert drafts[0].content.count("<project_document_added>") == 1
    assert all(document_id in drafts[0].content for document_id in added_ids)
    assert drafts[1].content.count("<project_document_changed>") == 1
    assert all(document_id in drafts[1].content for document_id in changed_ids)
    assert [
        event["snapshot"]["id"]
        for event in drafts[0].metadata_json["project_document_events"]
    ] == added_ids
    assert [
        event["snapshot"]["id"]
        for event in drafts[1].metadata_json["project_document_events"]
    ] == changed_ids


def test_initial_turn_agent_input_combines_base_prompt_and_generated_context() -> None:
    human_message_id = uuid4()
    selection = admitted_chat_selection(
        {
            "document_id": str(uuid4()),
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}],
                }
            ],
            "text": "Selected theorem text",
        }
    )
    generated_context_drafts = (
        GeneratedContextMessageDraft(
            snapshot=ActiveSelectionsContextSnapshot(selections=(selection,)),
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


def test_active_selections_context_hides_unaccepted_statement_metadata() -> None:
    content = render_active_selections_context(
        [
            _selection_snapshot(
                pages=[
                    {
                        "page_index": 0,
                        "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}],
                    }
                ],
                text="Selected theorem text",
                statements=[
                    {
                        "statement_index": 2,
                        "name": "Theorem 2",
                        "markdown_location": {
                            "start_line": 10,
                            "end_line": None,
                            "start_offset": 100,
                            "end_offset": None,
                        },
                        "proof_markdown_location": {
                            "start_line": None,
                            "end_line": 30,
                            "start_offset": None,
                            "end_offset": 620,
                        },
                    }
                ],
            )
        ]
    )

    assert "Statements:" not in content
    assert "Theorem 2" not in content
    assert "markdown_lines" not in content
    assert "markdown_offsets" not in content


def test_active_selections_context_renders_only_compact_accepted_statements() -> None:
    content = render_active_selections_context(
        [
            _selection_snapshot(
                pages=[
                    {
                        "page_index": 0,
                        "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}],
                    }
                ],
                text="Selected text",
                statements=[
                    {
                        "statement_index": 1,
                        "name": "Hidden Lemma 1",
                        "coverage": 0.499,
                        "matched_parts": ["statement"],
                    },
                    {
                        "statement_index": 2,
                        "name": "Theorem & 2",
                        "coverage": 0.5,
                        "matched_parts": ["statement", "proof"],
                        "references": [1, 1],
                        "used_by": [3],
                        "reference_names": ["Lemma <1>"],
                        "used_by_names": ["Corollary 3"],
                        "markdown_location": {
                            "start_line": 10,
                            "end_line": 12,
                            "start_offset": 100,
                            "end_offset": 180,
                        },
                    },
                    {
                        "statement_index": 3,
                        "name": "Lemma 3",
                        "coverage": 0.75,
                    },
                ],
                selection_expansion={
                    "original_offsets": {"start": 0, "end": 1},
                    "expanded_offsets": {"start": 0, "end": 20},
                    "threshold": 0.5,
                    "expanded_statement_indices": [2, 3, 2],
                    "expanded_statement_names": ["Theorem & 2", "Lemma 3"],
                },
            )
        ]
    )

    assert _rendered_auxiliary_block(content, "Statements:") == (
        "    Statements:\n"
        "    - Theorem &amp; 2\n"
        "      references: Lemma &lt;1&gt;\n"
        "      used_by: Corollary 3\n"
        "    - Lemma 3"
    )
    assert "Hidden Lemma 1" not in content
    for hidden_detail in (
        "Expanded statements",
        "coverage",
        "matched",
        "markdown_lines",
        "markdown_offsets",
        "statement_index",
        "references: 1",
        "used_by: 3",
    ):
        assert hidden_detail not in content


def test_selection_auxiliary_bodies_preserve_boundaries_and_truncate_overflow() -> None:
    page_prefix = "1, "
    page_digits = MAX_SELECTION_PAGES_BODY_CHARS - len(page_prefix)
    boundary_page_number = 10 ** (page_digits - 1)
    rect = {"x0": 0, "y0": 0, "x1": 1, "y1": 1}
    boundary_names = _statement_names_filling_body()
    boundary_selection = _selection_with_statement_names(
        boundary_names,
        pages=[
            {"page_index": 0, "rects": [rect]},
            {"page_index": boundary_page_number - 1, "rects": [rect]},
            {"page_index": 0, "rects": [rect]},
        ],
    )

    boundary_content = render_active_selections_context([boundary_selection])

    pages_body = _rendered_auxiliary_body(boundary_content, "Pages:")
    statements_body = _rendered_auxiliary_body(boundary_content, "Statements:")
    assert pages_body == page_prefix + str(boundary_page_number)
    assert len(pages_body) == MAX_SELECTION_PAGES_BODY_CHARS
    assert len(statements_body) == MAX_SELECTION_STATEMENTS_BODY_CHARS
    assert _rendered_auxiliary_block(boundary_content, "Pages:") == (
        f"    Pages: {pages_body}"
    )
    assert _rendered_auxiliary_block(boundary_content, "Statements:") == (
        "    Statements:\n"
        + "\n".join(f"    {line}" for line in statements_body.splitlines())
    )

    overflowing_page_number = boundary_page_number * 10
    overflow_selection = _selection_with_statement_names(
        _statement_names_filling_body(overflow=1),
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
    assert len(_rendered_auxiliary_body(overflow_content, "Statements:")) == (
        MAX_SELECTION_STATEMENTS_BODY_CHARS
    )
    assert _rendered_auxiliary_body(overflow_content, "Pages:").endswith(marker)
    assert _rendered_auxiliary_body(overflow_content, "Statements:").endswith(marker)
    assert "\n    Text:\n      x\n" in overflow_content


def test_statement_body_counts_internal_syntax_but_not_outer_framing() -> None:
    selection = _selection_snapshot(
        statements=[
            {
                "statement_index": 1,
                "name": "Theorem\nContinuation",
                "reference_names": ["Lemma", "Definition"],
                "used_by_names": ["Corollary"],
            }
        ],
        selection_expansion={
            "original_offsets": {"start": 0, "end": 1},
            "expanded_offsets": {"start": 0, "end": 1},
            "threshold": 0.5,
            "expanded_statement_indices": [1],
        },
    )
    content = render_active_selections_context([selection])

    assert _rendered_auxiliary_body(content, "Statements:") == (
        "- Theorem\nContinuation\n  references: Lemma; Definition\n  used_by: Corollary"
    )


def test_statement_relationship_names_render_exactly_without_deduplication() -> None:
    selection = _selection_snapshot(
        statements=[
            {
                "statement_index": 1,
                "name": "Theorem 1",
                "reference_names": [" Lemma <1> ", " Lemma <1> "],
            }
        ],
        selection_expansion={
            "original_offsets": {"start": 0, "end": 1},
            "expanded_offsets": {"start": 0, "end": 1},
            "threshold": 0.5,
            "expanded_statement_indices": [1],
        },
    )

    content = render_active_selections_context([selection])

    assert (
        "  references:  Lemma &lt;1&gt; ;  Lemma &lt;1&gt; "
        in _rendered_auxiliary_body(content, "Statements:")
    )


def test_selection_statement_escaping_counts_escaped_atoms_in_body_budget() -> None:
    escaped_ampersand = "&amp;"
    boundary_names = _statement_names_filling_body()
    boundary_names[-1] = "a" * (len(boundary_names[-1]) - 5) + "&"

    boundary_content = render_active_selections_context(
        [_selection_with_statement_names(boundary_names)]
    )
    boundary_body = _rendered_auxiliary_body(boundary_content, "Statements:")
    assert len(boundary_body) == MAX_SELECTION_STATEMENTS_BODY_CHARS
    assert boundary_body.endswith(escaped_ampersand)

    overflow_names = list(boundary_names)
    overflow_names[-1] += "x"
    overflow_content = render_active_selections_context(
        [_selection_with_statement_names(overflow_names)]
    )
    overflow_body = _rendered_auxiliary_body(overflow_content, "Statements:")
    assert overflow_body.endswith("… [truncated]")
    truncated_prefix = overflow_body.removesuffix("… [truncated]")
    assert not any(
        truncated_prefix.endswith(escaped_ampersand[:partial_length])
        for partial_length in range(1, len(escaped_ampersand))
    )


def test_large_pages_collection_stops_after_body_exhaustion() -> None:
    rect = ChatSelectionRectSnapshot(x0=0, y0=0, x1=1, y1=1)

    class ManyPages(list[ChatSelectionPageSnapshot]):
        consumed = 0

        def __iter__(self):
            for index in range(10_000):
                self.consumed += 1
                if self.consumed > 250:
                    raise AssertionError("pages were consumed after body exhaustion")
                yield ChatSelectionPageSnapshot(page_index=index, rects=(rect,))

    pages = ManyPages()
    rendered = selection_rendering._render_selection_pages_block(pages)

    assert pages.consumed < 250
    assert len(rendered.removeprefix("Pages: ")) == MAX_SELECTION_PAGES_BODY_CHARS
    assert rendered.endswith("… [truncated]")


def test_each_of_32_selections_receives_fresh_auxiliary_body_budgets() -> None:
    overflowing_page_number = 10**MAX_SELECTION_PAGES_BODY_CHARS
    selections = []
    for index in range(MAX_SELECTION_COUNT):
        selections.append(
            _selection_with_statement_names(
                _statement_names_filling_body(overflow=1),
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
        selection_start = content.index(f'<selection index="{index}">')
        selection_end = content.index("  </selection>", selection_start)
        rendered_selection = content[selection_start:selection_end]
        pages_body = _rendered_auxiliary_body(rendered_selection, "Pages:")
        statements_body = _rendered_auxiliary_body(rendered_selection, "Statements:")
        assert len(pages_body) == MAX_SELECTION_PAGES_BODY_CHARS
        assert len(statements_body) == MAX_SELECTION_STATEMENTS_BODY_CHARS
        assert pages_body.endswith("… [truncated]")
        assert statements_body.endswith("… [truncated]")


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
    assert f"\n    Text:\n      {selected_text}\n" in content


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
    assert content.index('<selection index="0">') < content.index("first excerpt")
    assert content.index("first excerpt") < content.index('<selection index="1">')
    assert content.index('<selection index="1">') < content.index("second excerpt")


def test_generated_context_omits_reading_position_when_not_changed() -> None:
    drafts = build_generated_context_drafts(
        GeneratedContextBuildInputs(
            selections=[],
            current_pdf=CurrentPdfContext(
                name="Active Paper.pdf",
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
            status=DocumentStatus.ocr_ready.value,
            checksum_sha256=uuid4().hex,
            source_pdf_sha256=None,
            ocr_markdown_sha256=uuid4().hex,
            ocr_blocks_sha256=None,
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
    assert 'status="ocr_markdown_no_rag_chunks"' in rendered
    assert "ocr_markdown_sha256" not in rendered
    assert "has_ocr" not in rendered


def test_project_document_manifest_exact_format() -> None:
    rendered = render_project_documents_context(
        {
            "total_count": 3,
            "rendered_count": 2,
            "truncated": True,
            "items": [
                {
                    "id": 'doc-1&"',
                    "title": "Current <Paper>.pdf",
                    "status": "fully_indexed",
                    "is_current": True,
                },
                {
                    "id": "doc-2",
                    "title": "Pending.pdf",
                    "status": "no_ocr_markdown",
                    "is_current": False,
                },
            ],
        }
    )

    assert rendered == (
        '<project_documents count="3" rendered="2" truncated="true">\n'
        "Each entry is a project PDF available to the tools. Use document_id "
        "with retrieve_project_context(scope='document') or "
        "read_file(document_id=...).\n"
        '1. title="Current &lt;Paper&gt;.pdf" '
        'document_id="doc-1&amp;&quot;" status="fully_indexed" current="true"\n'
        '2. title="Pending.pdf" document_id="doc-2" status="no_ocr_markdown"\n'
        "... 1 more documents omitted. Use list_project_documents for the "
        "complete list.\n"
        "</project_documents>"
    )


def test_project_document_projection_derives_order_counts_status_and_current(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    documents = [
        ProjectDocumentSnapshot(
            id="pending-first",
            title="Pending first.pdf",
            status="uploaded",
            checksum_sha256=None,
            source_pdf_sha256=None,
            ocr_markdown_sha256=None,
            ocr_blocks_sha256=None,
        ),
        ProjectDocumentSnapshot(
            id="ocr-ready",
            title="OCR ready.pdf",
            status="uploaded",
            checksum_sha256=None,
            source_pdf_sha256=None,
            ocr_markdown_sha256="ocr",
            ocr_blocks_sha256=None,
        ),
        ProjectDocumentSnapshot(
            id="current",
            title="Current.pdf",
            status="indexed",
            checksum_sha256=None,
            source_pdf_sha256=None,
            ocr_markdown_sha256="ocr-current",
            ocr_blocks_sha256=None,
        ),
        ProjectDocumentSnapshot(
            id="pending-last",
            title="Pending last.pdf",
            status="uploaded",
            checksum_sha256=None,
            source_pdf_sha256=None,
            ocr_markdown_sha256=None,
            ocr_blocks_sha256=None,
        ),
    ]
    monkeypatch.setattr(project_documents_module, "MAX_PROJECT_DOCUMENT_ENTRIES", 2)

    context = project_documents_context_from_snapshots(
        documents=documents,
        current_document_id="current",
    )

    assert context == {
        "total_count": 4,
        "rendered_count": 2,
        "truncated": True,
        "items": [
            {
                "id": "current",
                "title": "Current.pdf",
                "status": "fully_indexed",
                "is_current": True,
            },
            {
                "id": "ocr-ready",
                "title": "OCR ready.pdf",
                "status": "ocr_markdown_no_rag_chunks",
                "is_current": False,
            },
        ],
    }


@pytest.mark.parametrize(
    "status",
    [
        "no_ocr_markdown",
        "ocr_markdown_no_rag_chunks",
        "fully_indexed",
    ],
)
def test_project_document_manifest_renders_typed_status_directly(
    status: ModelDocumentStatus,
) -> None:
    rendered = render_project_documents_context(
        {
            "total_count": 1,
            "rendered_count": 1,
            "truncated": False,
            "items": [
                {
                    "id": "doc-1",
                    "title": "Paper.pdf",
                    "status": status,
                    "is_current": False,
                }
            ],
        }
    )

    assert rendered is not None
    assert f'status="{status}"' in rendered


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


def test_project_document_manifest_uses_current_status_without_hash() -> None:
    document = ProjectDocumentSnapshot(
        id=str(uuid4()),
        title="OCR Ready.pdf",
        status=DocumentStatus.ocr_ready.value,
        checksum_sha256=uuid4().hex,
        source_pdf_sha256=None,
        ocr_markdown_sha256=None,
        ocr_blocks_sha256=None,
    )

    context = project_documents_context_from_snapshots(
        documents=[document],
        current_document_id=None,
    )
    rendered = render_project_documents_context(context)

    assert rendered is not None
    assert 'status="ocr_markdown_no_rag_chunks"' in rendered
    assert 'status="ocr_ready"' not in rendered
    assert "has_ocr" not in rendered


def test_mentioned_rendering_uses_enclosing_document_and_all_children() -> None:
    snapshot = MentionedStatementsContextSnapshot(
        document_id='doc-1&"',
        document_title="Historical & Paper.pdf",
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

    assert 'document_id="doc-1&amp;&quot;"' in rendered
    assert 'document_title="Historical &amp; Paper.pdf"' in rendered
    assert "- Theorem 2" in rendered
    assert "markdown_lines: 10-12" in rendered
    assert "proof_markdown_lines: 14-18" in rendered
    assert "references: Lemma 1" in rendered
    assert "- Corollary 3" in rendered
    assert "markdown_lines: 20" in rendered
    assert "used_by: Proposition 4" in rendered


def test_metadata_only_context_does_not_reconstruct_before_human_message() -> None:
    thread_id = uuid4()
    human_message_id = uuid4()
    context_message = ChatMessage(
        id=uuid4(),
        thread_id=thread_id,
        role=ChatMessageRole.context,
        content="<active_selections>\nText\n</active_selections>",
        metadata_json={
            "generated_context": True,
            "context_event": "active_selections",
            "human_message_id": str(human_message_id),
        },
    )
    human_message = ChatMessage(
        id=human_message_id,
        thread_id=thread_id,
        role=ChatMessageRole.human,
        content="Typed text",
        turn_context_json=_turn_context_snapshot(""),
    )
    ai_message = ChatMessage(
        id=uuid4(),
        thread_id=thread_id,
        role=ChatMessageRole.ai,
        content="Answer",
    )

    messages = persisted_chat_messages_to_langchain_messages(
        [human_message, ai_message, context_message]
    )

    assert [type(message) for message in messages] == [HumanMessage, AIMessage]
    assert messages[0].content == "Typed text"


def test_projected_generated_context_reconstructs_before_human_message() -> None:
    thread_id = uuid4()
    human_message_id = uuid4()
    context_message = ChatMessage(
        id=uuid4(),
        thread_id=thread_id,
        role=ChatMessageRole.context,
        content="<active_selections>\nText\n</active_selections>",
        metadata_json={
            "selections": [
                {
                    "document_id": str(uuid4()),
                    "pages": [
                        {
                            "page_index": 0,
                            "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}],
                        }
                    ],
                    "text": "Text",
                }
            ]
        },
        is_generated_context=True,
        context_event="active_selections",
        context_human_message_id=human_message_id,
    )
    human_message = ChatMessage(
        id=human_message_id,
        thread_id=thread_id,
        role=ChatMessageRole.human,
        content="Typed text",
        turn_context_json=_turn_context_snapshot(
            "<active_selections>\nText\n</active_selections>"
        ),
    )

    messages = persisted_chat_messages_to_langchain_messages(
        [human_message, context_message]
    )

    assert [type(message) for message in messages] == [SystemMessage, HumanMessage]
    assert messages[0].content == "<active_selections>\nText\n</active_selections>"
    assert messages[1].content == "Typed text"


def test_mentioned_statement_replay_preserves_exact_historical_content() -> None:
    thread_id = uuid4()
    human_message_id = uuid4()
    stored_content = (
        '<mentioned_statements document_id="doc-1" '
        'document_title="Historical.pdf">frozen</mentioned_statements>'
    )
    context_message = ChatMessage(
        id=uuid4(),
        thread_id=thread_id,
        role=ChatMessageRole.context,
        content=stored_content,
        metadata_json={
            "document_id": "doc-1",
            "document_title": "Historical.pdf",
            "mentioned_statements": [
                {
                    "statement_index": 1,
                    "name": "Historical Theorem 1",
                    "reference_names": [],
                    "used_by_names": [],
                    "markdown_start_line": 4,
                    "markdown_end_line": 6,
                    "proof_markdown_start_line": None,
                    "proof_markdown_end_line": None,
                }
            ],
        },
        is_generated_context=True,
        context_event="mentioned_statements",
        context_human_message_id=human_message_id,
    )
    human_message = ChatMessage(
        id=human_message_id,
        thread_id=thread_id,
        role=ChatMessageRole.human,
        content="Typed text",
        turn_context_json=_turn_context_snapshot(stored_content),
    )

    messages = persisted_chat_messages_to_langchain_messages(
        [human_message, context_message]
    )

    assert [type(message) for message in messages] == [SystemMessage, HumanMessage]
    assert messages[0].content == stored_content
    assert messages[1].content == "Typed text"


def test_projected_generated_context_reconstructs_as_one_system_message() -> None:
    thread_id = uuid4()
    human_message_id = uuid4()
    reading_position = ChatMessage(
        id=uuid4(),
        thread_id=thread_id,
        role=ChatMessageRole.context,
        content="<reading_position>\nPage 2\n</reading_position>",
        metadata_json={
            "current_pdf": {
                "name": "paper.pdf",
                "document_id": "doc-1",
                "page": None,
            }
        },
        is_generated_context=True,
        context_event="reading_position",
        context_human_message_id=human_message_id,
    )
    active_selections = ChatMessage(
        id=uuid4(),
        thread_id=thread_id,
        role=ChatMessageRole.context,
        content="<active_selections>\nText\n</active_selections>",
        metadata_json={
            "selections": [
                {
                    "document_id": str(uuid4()),
                    "pages": [
                        {
                            "page_index": 0,
                            "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}],
                        }
                    ],
                    "text": "Text",
                }
            ]
        },
        is_generated_context=True,
        context_event="active_selections",
        context_human_message_id=human_message_id,
    )
    human_message = ChatMessage(
        id=human_message_id,
        thread_id=thread_id,
        role=ChatMessageRole.human,
        content="Typed text",
        turn_context_json=_turn_context_snapshot(
            "\n\n".join(
                [
                    "<project_document_added>added</project_document_added>",
                    "<project_document_changed>changed</project_document_changed>",
                    "<reading_position>Page 2</reading_position>",
                    "<mentioned_statements>mentioned</mentioned_statements>",
                    "<active_selections>Text</active_selections>",
                ]
            )
        ),
    )

    messages = persisted_chat_messages_to_langchain_messages(
        [human_message, active_selections, reading_position]
    )

    assert [type(message) for message in messages] == [SystemMessage, HumanMessage]
    assert messages[0].content == "\n\n".join(
        [
            "<project_document_added>added</project_document_added>",
            "<project_document_changed>changed</project_document_changed>",
            "<reading_position>Page 2</reading_position>",
            "<mentioned_statements>mentioned</mentioned_statements>",
            "<active_selections>Text</active_selections>",
        ]
    )
    assert messages[1].content == "Typed text"
