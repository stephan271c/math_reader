from __future__ import annotations

from uuid import UUID

import pytest
from langchain_core.messages import AIMessage
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateIndex

from app.chat.assistant_payloads import (
    AssistantProjectDocumentDisplay,
    AssistantProjectDocumentsDisplayData,
    AssistantStatementMentionAnnotationsData,
    AssistantStatementMentionOccurrence,
)
from app.chat.context.assistant_metadata import (
    AssistantProjectDocumentsResultPart,
    AssistantReasoningPart,
    AssistantStatementMentionAnnotationsPart,
    AssistantTextPart,
    AssistantToolErrorPart,
)
from app.chat.message_parts import (
    MessagePartsDecodeError,
    assistant_message_parts,
    human_message_parts,
    message_parts_to_storage,
)
from app.chat.models import ChatMessage
from app.chat.search_projection import (
    CHAT_MESSAGE_SEARCH_TEXT_FTS_GIN_INDEX_NAME,
    CHAT_SEARCH_NORMALIZATION_PROFILE,
    project_chat_message_search,
    project_stored_chat_message_search,
)
from app.chat.streaming.langchain_adapter import (
    content_parts_from_message_stream_part,
)
from doc_processing.retrieval.search_normalization import (
    SEARCH_NORMALIZATION_PROFILE,
    normalize_search_query,
)

MESSAGE_ID = UUID("00000000-0000-4000-8000-000000002031")


def test_human_markdown_latex_projection_preserves_excerpt_and_normalizes_search() -> (
    None
):
    original = "# Heading\nSee [$\\alpha$](https://example.test) in `solver.py`."

    projection = project_chat_message_search(
        human_message_parts(message_id=MESSAGE_ID, text=original)
    )

    assert projection.text_parts == (original,)
    assert projection.search_text == "heading see alpha in solver py"
    assert CHAT_SEARCH_NORMALIZATION_PROFILE == SEARCH_NORMALIZATION_PROFILE


def test_assistant_projection_admits_only_ordered_answer_text() -> None:
    first = "First answer with $\\alpha$."
    second = r"Second answer: \[A \cup B \subseteq C\]"
    document = assistant_message_parts(
        message_id=MESSAGE_ID,
        ui_parts=(
            AssistantTextPart(type="text", text=first, state="done"),
            AssistantReasoningPart(
                type="reasoning",
                text="PRIVATE reasoning zirconium",
                state="done",
                duration_ms=4,
            ),
            AssistantToolErrorPart.model_validate(
                {
                    "type": "tool-list_project_documents",
                    "toolCallId": "private-call",
                    "state": "output-error",
                    "title": "PRIVATE tool title cobalt",
                    "input": {"summary": "PRIVATE tool summary yttrium"},
                    "errorText": "PRIVATE tool failure tungsten",
                }
            ),
            AssistantProjectDocumentsResultPart(
                type="data-project-documents-result",
                id="source-card",
                data=AssistantProjectDocumentsDisplayData(
                    document_count=1,
                    documents=(
                        AssistantProjectDocumentDisplay(
                            title="PRIVATE source filename uranium.pdf",
                            status="fully_indexed",
                        ),
                    ),
                    omitted_count=0,
                    truncated=False,
                ),
            ),
            AssistantTextPart(type="text", text=second, state="done"),
            AssistantStatementMentionAnnotationsPart(
                type="data-statement-mention-annotations",
                data=AssistantStatementMentionAnnotationsData(
                    occurrences=(
                        AssistantStatementMentionOccurrence(
                            text_part_index=4,
                            start_utf16=0,
                            end_utf16=6,
                            overlap_group=None,
                            statement_index=0,
                            statement_name="PRIVATE citation theorem vanadium",
                            snippet="PRIVATE annotation snippet nickel",
                        ),
                    )
                ),
            ),
        ),
    )

    projection = project_chat_message_search(document)

    assert projection.text_parts == (first, second)
    assert projection.search_text == (
        "first answer with alpha second answer a cup b subseteq c"
    )
    for excluded in (
        "zirconium",
        "cobalt",
        "yttrium",
        "tungsten",
        "uranium",
        "vanadium",
        "nickel",
    ):
        assert excluded not in projection.search_text


@pytest.mark.parametrize("spelling", [r"\alpha", "α", "alpha"])
def test_chat_alpha_spellings_match_query_normalization(spelling: str) -> None:
    projection = project_chat_message_search(
        human_message_parts(message_id=MESSAGE_ID, text=spelling)
    )
    assert projection.search_text == normalize_search_query(spelling) == "alpha"


@pytest.mark.parametrize(
    "spelling",
    [r"A \cup B \subseteq C", "A ∪ B ⊆ C", "A cup B subseteq C"],
)
def test_chat_operator_spellings_match_query_normalization(spelling: str) -> None:
    projection = project_chat_message_search(
        human_message_parts(message_id=MESSAGE_ID, text=spelling)
    )
    assert projection.search_text == normalize_search_query(spelling)
    assert projection.search_text == "a cup b subseteq c"


def test_code_filename_link_and_display_math_normalization_contract() -> None:
    text = (
        "Use `tensor_map_v2` in solver.py and [the guide](https://example.test). "
        r"\[\sum_{i=1}^n x_i \leq \alpha\]"
    )

    projection = project_chat_message_search(
        human_message_parts(message_id=MESSAGE_ID, text=text)
    )

    assert projection.search_text == (
        "use tensor_map_v2 in solver py and the guide sum _ i 1 n x_i le alpha"
    )


def test_stored_projection_fails_fast_on_undecodable_parts() -> None:
    raw = message_parts_to_storage(
        human_message_parts(message_id=MESSAGE_ID, text="visible")
    )
    raw["parts"][0]["provider_secret"] = "must not be silently ignored"  # type: ignore[index]

    with pytest.raises(MessagePartsDecodeError):
        project_stored_chat_message_search(raw, message_id=MESSAGE_ID)


def test_chat_message_model_declares_named_simple_fts_gin_index() -> None:
    index = next(
        index
        for index in ChatMessage.__table__.indexes
        if index.name == CHAT_MESSAGE_SEARCH_TEXT_FTS_GIN_INDEX_NAME
    )

    ddl = str(CreateIndex(index).compile(dialect=postgresql.dialect()))

    assert ddl == (
        "CREATE INDEX ix_chat_messages_search_text_simple_fts_gin "
        "ON chat_messages USING gin "
        "(to_tsvector('simple'::regconfig, search_text))"
    )


def test_equivalent_adapter_payloads_produce_identical_search_projection() -> None:
    text = r"Adapter-independent answer $\alpha$."
    provider_payloads = (
        (AIMessage(content=text), {}),
        (AIMessage(content=[{"type": "text", "text": text}]), {}),
    )
    projections = []
    for payload in provider_payloads:
        app_parts = content_parts_from_message_stream_part(payload)
        ui_parts = tuple(
            AssistantTextPart(type="text", text=part["text"], state="done")
            for part in app_parts
        )
        projections.append(
            project_chat_message_search(
                assistant_message_parts(message_id=MESSAGE_ID, ui_parts=ui_parts)
            )
        )

    assert projections[0] == projections[1]
    assert projections[0].search_text == "adapter independent answer alpha"
