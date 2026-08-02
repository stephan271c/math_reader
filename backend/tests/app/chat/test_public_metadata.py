from __future__ import annotations

from uuid import uuid4

import pytest
from pydantic import StrictStr, TypeAdapter, ValidationError

from app.chat.context.assistant_metadata import (
    AssistantCheckpointRef,
    AssistantCitationContext,
    AssistantMessageMetadataV2,
    AssistantRagCitationSource,
    AssistantRagSourcesData,
    AssistantRagSourcesPart,
    AssistantStatementSearchInput,
    AssistantStatementSearchOutputPart,
    AssistantTextPart,
    assistant_metadata_to_storage,
)
from app.chat.context.message_metadata_types import (
    CHAT_MESSAGE_METADATA_SCHEMA_VERSION_KEY,
    CURRENT_CHAT_MESSAGE_METADATA_SCHEMA_VERSION,
)
from app.chat.enums import ChatMessageRole
from app.chat.public_metadata import (
    CurrentChatMessageMetadataInvalidError,
    PublicChatMessageMetadata,
    PublicUiPart,
    project_public_assistant_metadata,
    project_public_chat_message_metadata,
)


def _checkpoint() -> AssistantCheckpointRef:
    return AssistantCheckpointRef(
        checkpoint_id="private-checkpoint",
        turn_id=uuid4(),
        producer_assistant_run_id=uuid4(),
    )


def _public_dump(
    metadata: AssistantMessageMetadataV2,
) -> dict[str, object]:
    projected = project_public_chat_message_metadata(
        message_id=uuid4(),
        role=ChatMessageRole.ai,
        metadata=assistant_metadata_to_storage(metadata),
    )
    assert projected is not None
    return projected.model_dump(mode="json", by_alias=True)


def _rag_source() -> AssistantRagCitationSource:
    return AssistantRagCitationSource.model_validate(
        {
            "sourceId": "doc-1:chunk:chunk-1",
            "sourceRef": "chunk-1",
            "documentId": "doc-1",
            "documentRef": "D1",
            "documentTitle": "Notes",
            "chunkId": "chunk-1",
            "citationId": "doc-1:chunk:chunk-1",
            "title": "Notes",
            "pageIndices": [0],
            "markdownStartLine": None,
            "markdownEndLine": None,
            "line_regions": [
                {
                    "page_index": 0,
                    "bbox_2d": None,
                    "global_line_index": 0,
                }
            ],
            "pdf_regions": [{"page_index": 0, "bbox_2d": [1.0, 2.0, 3.0, 4.0]}],
            "snippet": None,
        }
    )


def test_public_human_selections_project_only_card_and_navigation_fields() -> None:
    document_id = str(uuid4())
    stored = {
        CHAT_MESSAGE_METADATA_SCHEMA_VERSION_KEY: (
            CURRENT_CHAT_MESSAGE_METADATA_SCHEMA_VERSION
        ),
        "selections": [
            {
                "document_id": document_id,
                "document_title": "Notes",
                "pages": [
                    {
                        "page_index": 1,
                        "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                    }
                ],
                "text": "Selected theorem",
                "raw_pdf_text": "private raw PDF text",
                "source_offsets": {"start": 4, "end": 20},
            }
        ],
        "project_document_events": [{"internal": True}],
    }

    projected = project_public_chat_message_metadata(
        message_id=uuid4(),
        role=ChatMessageRole.human,
        metadata=stored,
    )

    assert projected is not None
    assert projected.model_dump(mode="json") == {
        "selections": [
            {
                "document_id": document_id,
                "document_title": "Notes",
                "pages": [
                    {
                        "page_index": 1,
                        "rects": [{"x0": 1.0, "y0": 2.0, "x1": 3.0, "y1": 4.0}],
                    }
                ],
                "text": "Selected theorem",
            }
        ]
    }


def test_version_two_content_preserves_exact_whitespace() -> None:
    metadata = AssistantMessageMetadataV2(
        message_schema_version=2,
        ui_parts=(
            AssistantTextPart(type="text", text="  exact answer\n", state="done"),
        ),
        canonical_checkpoint=_checkpoint(),
    )

    assert _public_dump(metadata) == {
        "ui_parts": [{"type": "text", "text": "  exact answer\n", "state": "done"}]
    }


def test_null_statement_result_and_citation_null_remain_explicit() -> None:
    metadata = AssistantMessageMetadataV2(
        message_schema_version=2,
        ui_parts=(
            AssistantStatementSearchOutputPart(
                type="tool-statement_search",
                toolCallId="statement-null",
                state="output-available",
                input=AssistantStatementSearchInput(query="missing theorem"),
                output=None,
                title="Using statement search",
            ),
        ),
        citation_context=AssistantCitationContext(current_pdf_document_id=None),
        canonical_checkpoint=_checkpoint(),
    )

    assert _public_dump(metadata) == {
        "ui_parts": [
            {
                "type": "tool-statement_search",
                "toolCallId": "statement-null",
                "state": "output-available",
                "input": {"query": "missing theorem"},
                "output": None,
                "title": "Using statement search",
            }
        ],
        "citation_context": {"current_pdf_document_id": None},
    }


def test_historical_statement_resolution_omission_is_not_public() -> None:
    raw = {
        "message_schema_version": 2,
        "ui_parts": [
            {
                "type": "tool-statement_search",
                "toolCallId": "statement-legacy",
                "state": "output-available",
                "input": {"query": "Theorem 1"},
                "output": {
                    "document_id": "doc-1",
                    "document_title": "Notes",
                    "name": "Theorem 1",
                    "statement": "Exact visible statement",
                    "proof": None,
                    "markdown_location": {
                        "start_line": 1,
                        "end_line": 2,
                        "start_offset": None,
                        "end_offset": None,
                    },
                    "proof_markdown_location": {
                        "start_line": None,
                        "end_line": None,
                        "start_offset": None,
                        "end_offset": None,
                    },
                    "equations": ["x = y"],
                    "references": ["Lemma 2"],
                    "used_by": ["Corollary 3"],
                },
                "title": "Using statement search",
            }
        ],
        "private_assistant_data": {"retained": True},
    }

    projected = project_public_chat_message_metadata(
        message_id=uuid4(),
        role=ChatMessageRole.ai,
        metadata=raw,
    )

    assert projected is not None
    dumped = projected.model_dump(mode="json", by_alias=True)
    output = dumped["ui_parts"][0]["output"]  # type: ignore[index]
    assert output["statement"] == "Exact visible statement"
    assert output["equations"] == ["x = y"]
    assert "name_resolution" not in output
    assert "private_assistant_data" not in repr(dumped)


def test_source_geometry_aliases_and_optional_omission_are_preserved() -> None:
    part = AssistantRagSourcesPart(
        type="data-rag-sources",
        data=AssistantRagSourcesData(
            toolCallId="retrieve-1",
            sources=(_rag_source(),),
        ),
    )
    metadata = AssistantMessageMetadataV2(
        message_schema_version=2,
        ui_parts=(part,),
        canonical_checkpoint=_checkpoint(),
    )

    dumped = _public_dump(metadata)

    source = dumped["ui_parts"][0]["data"]["sources"][0]  # type: ignore[index]
    assert source["sourceId"] == "doc-1:chunk:chunk-1"
    assert source["pageIndices"] == [0]
    assert source["line_regions"] == [
        {"page_index": 0, "bbox_2d": None, "global_line_index": 0}
    ]
    assert source["pdf_regions"] == [{"page_index": 0, "bbox_2d": [1.0, 2.0, 3.0, 4.0]}]
    assert "block_index" not in source["line_regions"][0]


def test_statement_mention_annotations_project_as_closed_public_contract() -> None:
    metadata = AssistantMessageMetadataV2.model_validate(
        {
            "message_schema_version": 2,
            "ui_parts": [
                {"type": "text", "text": "😀 Theorem 4.5", "state": "done"},
                {
                    "type": "data-statement-mention-annotations",
                    "data": {
                        "occurrences": [
                            {
                                "text_part_index": 0,
                                "start_utf16": 3,
                                "end_utf16": 14,
                                "overlap_group": None,
                                "statement_index": 4,
                                "statement_name": "Theorem 4.5",
                                "resolution": {
                                    "method": "exact",
                                    "matched_label_kind": "author_label",
                                    "label_normalization_tier": "exact",
                                    "canonical_type": "theorem",
                                    "matched_alias": None,
                                    "type_edit_distance": None,
                                    "type_match_method": "exact",
                                    "candidate_count": 1,
                                    "tied_candidate_count": 1,
                                    "ambiguous": False,
                                    "tie_breaker": "none",
                                    "alternatives": [],
                                },
                            }
                        ]
                    },
                },
            ],
            "citation_context": {"current_pdf_document_id": "doc-1"},
        }
    )

    assert _public_dump(metadata)["ui_parts"][1] == {
        "type": "data-statement-mention-annotations",
        "data": {
            "occurrences": [
                {
                    "text_part_index": 0,
                    "start_utf16": 3,
                    "end_utf16": 14,
                    "overlap_group": None,
                    "statement_index": 4,
                    "statement_name": "Theorem 4.5",
                    "resolution": {
                        "method": "exact",
                        "matched_label_kind": "author_label",
                        "label_normalization_tier": "exact",
                        "canonical_type": "theorem",
                        "matched_alias": None,
                        "type_edit_distance": None,
                        "type_match_method": "exact",
                        "candidate_count": 1,
                        "tied_candidate_count": 1,
                        "ambiguous": False,
                        "tie_breaker": "none",
                        "alternatives": [],
                    },
                }
            ]
        },
    }


def test_typed_future_internal_fields_never_leak() -> None:
    class FutureRagSource(AssistantRagCitationSource):
        future_secret: StrictStr

    class FutureAssistantMetadata(AssistantMessageMetadataV2):
        future_checkpoint: StrictStr

    source = FutureRagSource.model_validate(
        {
            **_rag_source().model_dump(mode="json", by_alias=True, exclude_unset=True),
            "future_secret": "no",
        }
    )
    data = AssistantRagSourcesData.model_construct(
        tool_call_id="retrieve-future", sources=(source,)
    )
    part = AssistantRagSourcesPart.model_construct(
        _fields_set={"type", "data"},
        type="data-rag-sources",
        data=data,
    )
    metadata = FutureAssistantMetadata(
        message_schema_version=2,
        ui_parts=(part,),
        canonical_checkpoint=_checkpoint(),
        future_checkpoint="also no",
    )

    projected = project_public_assistant_metadata(metadata)

    assert projected is not None
    dumped = projected.model_dump(mode="json", by_alias=True)
    assert "future_secret" not in repr(dumped)
    assert "future_checkpoint" not in repr(dumped)
    assert "private-checkpoint" not in repr(dumped)


def test_checkpoint_only_metadata_has_no_public_payload() -> None:
    metadata = AssistantMessageMetadataV2(
        message_schema_version=2,
        canonical_checkpoint=_checkpoint(),
    )

    assert project_public_assistant_metadata(metadata) is None


def test_opaque_top_level_internal_metadata_is_preserved_but_not_public() -> None:
    raw = {
        "message_schema_version": 2,
        "ui_parts": [{"type": "step-start"}],
        "private_assistant_data": {
            "retained": True,
            "nested": ["never public"],
        },
    }

    projected = project_public_chat_message_metadata(
        message_id=uuid4(),
        role=ChatMessageRole.ai,
        metadata=raw,
    )

    assert projected is not None
    assert projected.model_dump(mode="json") == {"ui_parts": [{"type": "step-start"}]}
    assert "private_assistant_data" not in repr(projected)


def test_malformed_supported_version_has_contextual_failure() -> None:
    message_id = uuid4()
    with pytest.raises(
        CurrentChatMessageMetadataInvalidError,
        match=rf"Stored assistant message {message_id} metadata is undecodable",
    ):
        project_public_chat_message_metadata(
            message_id=message_id,
            role=ChatMessageRole.ai,
            metadata={"message_schema_version": 2, "ui_parts": "bad"},
        )


@pytest.mark.parametrize("version", [1, True, 3, [], {}])
def test_unsupported_version_fails_loudly(version: object) -> None:
    message_id = uuid4()
    with pytest.raises(
        CurrentChatMessageMetadataInvalidError,
        match=rf"Stored assistant message {message_id} metadata is undecodable",
    ):
        project_public_chat_message_metadata(
            message_id=message_id,
            role=ChatMessageRole.ai,
            metadata={"message_schema_version": version},
        )


def test_public_ui_part_schema_dispatches_by_type() -> None:
    schema = TypeAdapter(PublicUiPart).json_schema()

    assert schema["discriminator"]["propertyName"] == "type"


@pytest.mark.parametrize("field", ["selections", "ui_parts", "citation_context"])
def test_public_metadata_absent_fields_are_omitted_and_reject_null(field: str) -> None:
    assert PublicChatMessageMetadata().model_dump(mode="json") == {}
    with pytest.raises(ValidationError):
        PublicChatMessageMetadata.model_validate({field: None})


@pytest.mark.parametrize("metadata", [[], "metadata", 1])
def test_present_non_object_metadata_fails_loudly(metadata: object) -> None:
    with pytest.raises(
        CurrentChatMessageMetadataInvalidError,
        match="must be an object or null",
    ):
        project_public_chat_message_metadata(
            message_id=uuid4(), role=ChatMessageRole.ai, metadata=metadata
        )
