from __future__ import annotations

from uuid import uuid4

import pytest
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.events.registry import (
    GeneratedContextBuildInputs,
    build_generated_context_drafts,
)
from app.chat.context.generated_types import GeneratedContextMessageDraft
from app.chat.context.selection_types import (
    MAX_SELECTION_COUNT,
    MAX_SELECTION_PAGES_BODY_CHARS,
    MAX_SELECTION_STATEMENTS_BODY_CHARS,
    MAX_SELECTION_TEXT_CHARS,
)
from app.chat.context.rendering import (
    render_active_selections_context,
    render_project_documents_context,
)
from app.chat.context.persisted_generated import (
    persisted_chat_messages_to_langchain_messages,
)
from app.chat.context.generated_records import GeneratedContextRecord
from app.chat.context.project_document_context_types import ProjectDocumentContextEvent
from app.chat.context.project_documents import build_project_documents_context
from app.chat.context.model_document_status import model_document_status
from app.chat.agent.prompt import build_pdf_chat_system_prompt
from app.chat.agent.turn_input import (
    build_current_turn_agent_messages_from_drafts,
    build_pdf_turn_agent_input,
)
from app.chat.agent.project_scope import (
    project_scope_from_context,
)
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from app.documents.enums import DocumentStatus
from app.projects.snapshots import ProjectDocumentSnapshot


from tests.app.chat_agent_helpers import _pdf_chat_context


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


def _selection_with_statement_name(name: str) -> dict[str, object]:
    return {
        "document_id": "doc-1",
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}],
            }
        ],
        "text": "x",
        "statements": [{"statement_index": 1, "name": name}],
        "selection_expansion": {
            "original_offsets": {"start": 0, "end": 1},
            "expanded_offsets": {"start": 0, "end": 1},
            "threshold": 0.5,
            "expanded_statement_indices": [1],
            "expanded_statement_names": [name],
        },
    }


def test_project_scope_from_context_reads_project_id() -> None:
    scope = project_scope_from_context(
        _pdf_chat_context(project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4")
    )

    assert str(scope.project_id) == "9db6430f-139d-4c7d-a5ea-1659c16fe3d4"


def test_pdf_chat_prompt_excludes_turn_context() -> None:
    prompt = build_pdf_chat_system_prompt(
        _pdf_chat_context(
            project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
            current_pdf_name="Active Paper.pdf",
            selections=[
                {
                    "document_id": "e0a5a4a8-6f71-48c8-b91d-33ac8d004733",
                    "pages": [
                        {
                            "page_index": 0,
                            "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}],
                        }
                    ],
                    "text": "Selected theorem text",
                }
            ],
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
        _pdf_chat_context(project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4")
    )

    assert "Turn context:" not in prompt
    assert "Current open PDF: none" not in prompt
    assert "Active PDF selection: none" not in prompt


def test_pdf_chat_prompt_includes_baseline_manifest_and_initial_page() -> None:
    prompt = build_pdf_chat_system_prompt(
        _pdf_chat_context(
            project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
            context_baseline={
                "schemaVersion": 1,
                "projectDocuments": {
                    "total_count": 1,
                    "rendered_count": 1,
                    "truncated": False,
                    "items": [
                        {
                            "id": "doc-1",
                            "title": "Paper.pdf",
                            "status": "ocr_ready",
                            "is_current": True,
                        }
                    ],
                },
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
                "initialCurrentPdfName": "Paper.pdf",
                "initialCurrentPdfDocumentId": "doc-1",
                "initialCurrentPdfPage": {
                    "document_id": "doc-1",
                    "page_index": 6,
                    "page_number": 7,
                    "markdown_start_line": 201,
                    "markdown_end_line": 246,
                    "mapping_method": "alignment",
                    "confidence": "high",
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

    drafts = build_generated_context_drafts(
        GeneratedContextBuildInputs(
            selections=[selection],
            current_pdf=CurrentPdfContext(
                name="Active Paper.pdf",
                document_id=selection["document_id"],
                page={
                    "document_id": selection["document_id"],
                    "page_index": 0,
                    "page_number": 1,
                    "markdown_start_line": 10,
                    "markdown_end_line": 12,
                    "mapping_method": "alignment",
                    "confidence": "high",
                },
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
                    item={
                        "id": document_id,
                        "title": f"Added {index}.pdf",
                        "status": "uploaded",
                        "is_current": False,
                    },
                    snapshot=ProjectDocumentSnapshot(
                        id=document_id,
                        title=f"Added {index}.pdf",
                        status="uploaded",
                        checksum_sha256=None,
                        source_pdf_sha256=None,
                        ocr_markdown_sha256=None,
                        ocr_blocks_sha256=None,
                    ),
                )
                for index, document_id in enumerate(added_ids, start=1)
            ),
            project_documents_changed=tuple(
                ProjectDocumentContextEvent(
                    item={
                        "id": document_id,
                        "title": f"Changed {index}.pdf",
                        "status": "uploaded",
                        "is_current": False,
                    },
                    snapshot=ProjectDocumentSnapshot(
                        id=document_id,
                        title=f"Changed {index}.pdf",
                        status="uploaded",
                        checksum_sha256=None,
                        source_pdf_sha256=None,
                        ocr_markdown_sha256="ocr",
                        ocr_blocks_sha256=None,
                    ),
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
        event["item"]["id"]
        for event in drafts[0].metadata_json["project_document_events"]
    ] == added_ids
    assert [
        event["snapshot"]["id"]
        for event in drafts[1].metadata_json["project_document_events"]
    ] == changed_ids


def test_initial_turn_agent_input_combines_base_prompt_and_generated_context() -> None:
    human_message_id = uuid4()
    generated_context_drafts = (
        GeneratedContextMessageDraft(
            event="active_selections",
            content="<active_selections>\nSelected theorem text\n</active_selections>",
            metadata_json={
                "selections": [
                    {
                        "document_id": "doc-1",
                        "pages": [
                            {
                                "page_index": 0,
                                "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}],
                            }
                        ],
                        "text": "Selected theorem text",
                    }
                ]
            },
        ),
    )

    agent_input = build_pdf_turn_agent_input(
        human_message_id=human_message_id,
        human_content="Explain this",
        generated_context_drafts=generated_context_drafts,
        chat_context=_pdf_chat_context(project_id=str(uuid4())),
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
            {
                "document_id": "doc-1",
                "document_title": "  Client\n</active_selections><fake> & title  ",
                "pages": [
                    {"page_index": 0, "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}]}
                ],
                "text": "Selected theorem text",
            }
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
            {
                "document_id": "doc-1",
                "pages": [
                    {
                        "page_index": 0,
                        "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}],
                    }
                ],
                "text": "Selected theorem text",
                "statements": [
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
            }
        ]
    )

    assert "Statements:" not in content
    assert "Theorem 2" not in content
    assert "markdown_lines" not in content
    assert "markdown_offsets" not in content


def test_active_selections_context_renders_only_compact_accepted_statements() -> None:
    content = render_active_selections_context(
        [
            {
                "document_id": "doc-1",
                "pages": [
                    {
                        "page_index": 0,
                        "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}],
                    }
                ],
                "text": "Selected text",
                "statements": [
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
                        "reference_names": ["Lemma <1>", "Lemma <1>"],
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
                "selection_expansion": {
                    "original_offsets": {"start": 0, "end": 1},
                    "expanded_offsets": {"start": 0, "end": 20},
                    "threshold": 0.5,
                    "expanded_statement_indices": [2, 3, 2],
                    "expanded_statement_names": ["Theorem & 2", "Lemma 3"],
                },
            }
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
    boundary_name = "s" * (MAX_SELECTION_STATEMENTS_BODY_CHARS - len("- "))
    boundary_selection = _selection_with_statement_name(boundary_name)
    boundary_selection["pages"] = [
        {"page_index": 0, "rects": []},
        {"page_index": boundary_page_number - 1, "rects": []},
        {"page_index": 0, "rects": []},
    ]

    boundary_content = render_active_selections_context(
        [boundary_selection]  # type: ignore[list-item]
    )

    pages_body = _rendered_auxiliary_body(boundary_content, "Pages:")
    statements_body = _rendered_auxiliary_body(boundary_content, "Statements:")
    assert pages_body == page_prefix + str(boundary_page_number)
    assert len(pages_body) == MAX_SELECTION_PAGES_BODY_CHARS
    assert statements_body == "- " + boundary_name
    assert len(statements_body) == MAX_SELECTION_STATEMENTS_BODY_CHARS
    assert _rendered_auxiliary_block(boundary_content, "Pages:") == (
        f"    Pages: {pages_body}"
    )
    assert _rendered_auxiliary_block(boundary_content, "Statements:") == (
        "    Statements:\n    " + statements_body
    )

    overflowing_page_number = boundary_page_number * 10
    overflow_selection = _selection_with_statement_name(boundary_name + "x")
    overflow_selection["pages"] = [
        {"page_index": 0, "rects": []},
        {"page_index": overflowing_page_number - 1, "rects": []},
    ]
    overflow_content = render_active_selections_context(
        [overflow_selection]  # type: ignore[list-item]
    )
    marker = "… [truncated]"
    unbounded_bodies = {
        "Pages:": page_prefix + str(overflowing_page_number),
        "Statements:": "- " + boundary_name + "x",
    }
    limits = {
        "Pages:": MAX_SELECTION_PAGES_BODY_CHARS,
        "Statements:": MAX_SELECTION_STATEMENTS_BODY_CHARS,
    }
    for label, unbounded in unbounded_bodies.items():
        limit = limits[label]
        body = _rendered_auxiliary_body(overflow_content, label)
        assert body == unbounded[: limit - len(marker)] + marker
        assert len(body) == limit
    assert "\n    Text:\n      x\n" in overflow_content


def test_statement_body_counts_internal_syntax_but_not_outer_framing() -> None:
    statement_name = "Theorem\nContinuation"
    relationship_prefix = "Lemma; "
    body_prefix = f"- {statement_name}\n  references: {relationship_prefix}"
    filler = "r" * (MAX_SELECTION_STATEMENTS_BODY_CHARS - len(body_prefix))
    expected_body = body_prefix + filler
    selection = _selection_with_statement_name(statement_name)
    selection["statements"][0]["reference_names"] = ["Lemma", filler]  # type: ignore[index]

    boundary_content = render_active_selections_context(
        [selection]  # type: ignore[list-item]
    )

    assert _rendered_auxiliary_body(boundary_content, "Statements:") == expected_body
    assert len(expected_body) == MAX_SELECTION_STATEMENTS_BODY_CHARS
    expected_framed = "    Statements:\n" + "\n".join(
        f"    {line}" for line in expected_body.splitlines()
    )
    assert _rendered_auxiliary_block(boundary_content, "Statements:") == expected_framed
    assert len(expected_framed) > MAX_SELECTION_STATEMENTS_BODY_CHARS

    overflow_selection = _selection_with_statement_name(statement_name)
    overflow_selection["statements"][0]["reference_names"] = [  # type: ignore[index]
        "Lemma",
        filler + "x",
    ]
    overflow_content = render_active_selections_context(
        [overflow_selection]  # type: ignore[list-item]
    )
    marker = "… [truncated]"
    overflow_body = _rendered_auxiliary_body(overflow_content, "Statements:")
    assert overflow_body == (
        expected_body[: MAX_SELECTION_STATEMENTS_BODY_CHARS - len(marker)] + marker
    )


def test_selection_statement_escaping_counts_escaped_atoms_in_body_budget() -> None:
    escaped_ampersand = "&amp;"
    boundary_name = (
        "a" * (MAX_SELECTION_STATEMENTS_BODY_CHARS - len("- ") - len(escaped_ampersand))
        + "&"
    )

    boundary_content = render_active_selections_context(
        [_selection_with_statement_name(boundary_name)]  # type: ignore[list-item]
    )
    boundary_body = _rendered_auxiliary_body(boundary_content, "Statements:")
    assert len(boundary_body) == MAX_SELECTION_STATEMENTS_BODY_CHARS
    assert boundary_body.endswith(escaped_ampersand)

    marker = "… [truncated]"
    marker_start = MAX_SELECTION_STATEMENTS_BODY_CHARS - len(marker)
    entity_prefix_chars = 2
    leading_name = "a" * (marker_start - len("- ") - entity_prefix_chars)
    trailing_name = "x" * (len(marker) - entity_prefix_chars)
    unbounded_body = f"- {leading_name}{escaped_ampersand}{trailing_name}"
    assert len(unbounded_body) == MAX_SELECTION_STATEMENTS_BODY_CHARS + 1

    overflow_content = render_active_selections_context(
        [  # type: ignore[list-item]
            _selection_with_statement_name(leading_name + "&" + trailing_name)
        ]
    )
    overflow_body = _rendered_auxiliary_body(overflow_content, "Statements:")
    assert overflow_body.endswith(marker)
    truncated_prefix = overflow_body.removesuffix(marker)
    assert truncated_prefix == f"- {leading_name}"
    assert not any(
        truncated_prefix.endswith(escaped_ampersand[:partial_length])
        for partial_length in range(1, len(escaped_ampersand))
    )


def test_large_auxiliary_values_and_collections_stop_after_body_exhaustion() -> None:
    class CountingString(str):
        consumed = 0

        def __iter__(self):
            for index in range(len(self)):
                self.consumed += 1
                if self.consumed > MAX_SELECTION_STATEMENTS_BODY_CHARS:
                    raise AssertionError("statement name was consumed after exhaustion")
                yield self[index]

    class ManyPages(list[dict[str, object]]):
        consumed = 0

        def __iter__(self):
            for index in range(10_000):
                self.consumed += 1
                if self.consumed > 250:
                    raise AssertionError("pages were consumed after body exhaustion")
                yield {"page_index": index, "rects": []}

    huge_name = CountingString("s" * 1_000_000)
    first_statement = {"statement_index": 1, "name": huge_name}

    class Statements(list[dict[str, object]]):
        def __iter__(self):
            yield first_statement
            raise AssertionError("statements were consumed after body exhaustion")

    selection = _selection_with_statement_name("placeholder")
    pages = ManyPages([{"page_index": 0, "rects": []}])
    selection["pages"] = pages
    selection["statements"] = Statements([first_statement])
    selection["selection_expansion"]["expanded_statement_indices"] = [1, 2]  # type: ignore[index]

    content = render_active_selections_context(
        [selection]  # type: ignore[list-item]
    )

    assert pages.consumed < 250
    assert huge_name.consumed <= MAX_SELECTION_STATEMENTS_BODY_CHARS
    assert len(_rendered_auxiliary_body(content, "Pages:")) == (
        MAX_SELECTION_PAGES_BODY_CHARS
    )
    assert len(_rendered_auxiliary_body(content, "Statements:")) == (
        MAX_SELECTION_STATEMENTS_BODY_CHARS
    )
    assert content.count("… [truncated]") == 2
    assert "\n    Text:\n      x\n" in content


def test_each_of_32_selections_receives_fresh_auxiliary_body_budgets() -> None:
    overflowing_page_number = 10**MAX_SELECTION_PAGES_BODY_CHARS
    overflowing_statement_name = "s" * MAX_SELECTION_STATEMENTS_BODY_CHARS
    selections = []
    for index in range(MAX_SELECTION_COUNT):
        selection = _selection_with_statement_name(overflowing_statement_name)
        selection["document_id"] = f"doc-{index}"
        selection["pages"] = [{"page_index": overflowing_page_number - 1, "rects": []}]
        selections.append(selection)

    content = render_active_selections_context(selections)  # type: ignore[arg-type]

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
    selection = {
        "document_id": "doc-1",
        "pages": [
            {"page_index": 2, "rects": []},
            {"page_index": 0, "rects": []},
            {"page_index": 2, "rects": []},
            {"page_index": 1, "rects": []},
        ],
        "text": selected_text,
    }

    content = render_active_selections_context([selection])  # type: ignore[list-item]

    assert _rendered_auxiliary_body(content, "Pages:") == "1, 2, 3"
    assert f"\n    Text:\n      {selected_text}\n" in content


def test_active_selections_context_renders_multiple_documents_in_append_order() -> None:
    selections = [
        {
            "document_id": "doc-a",
            "document_title": "A.pdf",
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}],
                }
            ],
            "text": "first excerpt",
        },
        {
            "document_id": "doc-b",
            "document_title": "B.pdf",
            "pages": [
                {
                    "page_index": 2,
                    "rects": [{"x0": 1, "y0": 1, "x1": 2, "y1": 2}],
                }
            ],
            "text": "second excerpt",
        },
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

    context = build_project_documents_context(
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

    context = build_project_documents_context(
        documents=[document],
        current_document_id=None,
    )
    rendered = render_project_documents_context(context)

    assert rendered is not None
    assert 'status="ocr_markdown_no_rag_chunks"' in rendered
    assert 'status="ocr_ready"' not in rendered
    assert "has_ocr" not in rendered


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

    assert [type(message) for message in messages] == [
        HumanMessage,
        AIMessage,
        SystemMessage,
    ]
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
                    "document_id": "doc-1",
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
    )

    messages = persisted_chat_messages_to_langchain_messages(
        [human_message, context_message]
    )

    assert [type(message) for message in messages] == [SystemMessage, HumanMessage]
    assert messages[0].content == "<active_selections>\nText\n</active_selections>"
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
            "reading_position": {
                "current_pdf_name": "paper.pdf",
                "document_id": "doc-1",
            },
            "current_pdf_page": None,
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
                    "document_id": "doc-1",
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
    )

    messages = persisted_chat_messages_to_langchain_messages(
        [human_message, active_selections, reading_position]
    )

    assert [type(message) for message in messages] == [SystemMessage, HumanMessage]
    assert "<reading_position>" in messages[0].content
    assert "<active_selections>" in messages[0].content
    assert messages[1].content == "Typed text"


def test_projected_generated_context_is_parsed_once_during_reconstruction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    thread_id = uuid4()
    human_message_id = uuid4()
    reading_position = ChatMessage(
        id=uuid4(),
        thread_id=thread_id,
        role=ChatMessageRole.context,
        content="<reading_position>\nPage 2\n</reading_position>",
        metadata_json={
            "reading_position": {
                "current_pdf_name": "paper.pdf",
                "document_id": "doc-1",
            },
            "current_pdf_page": None,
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
                    "document_id": "doc-1",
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
    )
    calls: list[object] = []
    original_from_message = GeneratedContextRecord.from_message

    def spy_from_message(
        cls: type[GeneratedContextRecord],
        message: ChatMessage,
    ) -> GeneratedContextRecord | None:
        calls.append(message.id)
        return original_from_message(message)

    monkeypatch.setattr(
        GeneratedContextRecord,
        "from_message",
        classmethod(spy_from_message),
    )

    messages = persisted_chat_messages_to_langchain_messages(
        [human_message, active_selections, reading_position]
    )

    assert [type(message) for message in messages] == [SystemMessage, HumanMessage]
    assert calls == [human_message.id, active_selections.id, reading_position.id]
