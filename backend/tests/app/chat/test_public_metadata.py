from __future__ import annotations

from uuid import uuid4

import pytest
from pydantic import StrictStr, TypeAdapter, ValidationError

from app.chat.assistant_payloads import (
    AssistantArxivReadInput,
    AssistantArxivSearchInput,
    AssistantNoToolInput,
    AssistantReadFileInput,
    AssistantExternalSourceFetchInput,
    AssistantExternalSourceSearchInput,
    AssistantRetrieveProjectContextInput,
    AssistantStatementSearchInput,
    AssistantToolInput,
    PDF_CHAT_TOOL_INPUT_TYPES,
    TOOL_ERROR_TEXT_MAX_CHARS,
    TOOL_INPUT_SUMMARY_MAX_CHARS,
)
from app.chat.context.assistant_metadata import (
    AssistantCheckpointRef,
    AssistantMessageMetadataV4,
    AssistantRagCitationSource,
    AssistantRagSourcesData,
    AssistantRagSourcesPart,
    AssistantTextPart,
    assistant_tool_input_part,
    assistant_tool_output_part,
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
    project_public_model_route_ref,
)
from app.llm_registry.provenance import ModelExecutionRef, model_route_summary
from app.llm_registry.adapter_compatibility import normalize_model_adapter_request
from app.llm_registry.schemas import LlmRouteRefSchema


def _checkpoint() -> AssistantCheckpointRef:
    return AssistantCheckpointRef(
        checkpoint_id="private-checkpoint",
        turn_id=uuid4(),
        producer_assistant_run_id=uuid4(),
    )


def _public_dump(
    metadata: AssistantMessageMetadataV4,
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
            "citationId": "doc-1:chunk:chunk-1",
            "sourceRef": "chunk-1",
            "documentId": "doc-1",
            "chunkId": "chunk-1",
            "title": "Notes",
            "target": {
                "kind": "lines",
                "regions": [
                    {
                        "page_index": 0,
                        "bbox_2d": None,
                        "global_line_index": 0,
                    }
                ],
            },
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


def test_version_four_content_preserves_exact_whitespace() -> None:
    metadata = AssistantMessageMetadataV4(
        message_schema_version=4,
        ui_parts=(
            AssistantTextPart(type="text", text="  exact answer\n", state="done"),
        ),
        canonical_checkpoint=_checkpoint(),
    )

    assert _public_dump(metadata) == {
        "ui_parts": [{"type": "text", "text": "  exact answer\n", "state": "done"}]
    }


def test_completed_run_duration_is_projected_without_private_metadata() -> None:
    metadata = AssistantMessageMetadataV4(
        message_schema_version=4,
        ui_parts=(AssistantTextPart(type="text", text="Answer", state="done"),),
        canonical_checkpoint=_checkpoint(),
        duration_seconds=83,
    )

    assert _public_dump(metadata) == {
        "ui_parts": [{"type": "text", "text": "Answer", "state": "done"}],
        "duration_seconds": 83,
    }


def test_current_completed_tool_part_missing_summary_fails_with_context() -> None:
    message_id = uuid4()
    with pytest.raises(
        CurrentChatMessageMetadataInvalidError,
        match=rf"Stored assistant message {message_id} metadata is undecodable",
    ):
        project_public_chat_message_metadata(
            message_id=message_id,
            role=ChatMessageRole.ai,
            metadata={
                "message_schema_version": 4,
                "ui_parts": [
                    {
                        "type": "tool-statement_search",
                        "toolCallId": "statement-missing-summary",
                        "state": "output-available",
                        "title": "Using statement search",
                    }
                ],
            },
        )


def test_new_completed_tool_part_retains_only_bounded_input_summary() -> None:
    pending = assistant_tool_input_part(
        tool_name="statement_search",
        tool_call_id="statement-current",
        tool_input=AssistantStatementSearchInput(query="Theorem 4.5"),
        title="Using statement search",
    )
    completed = assistant_tool_output_part(pending, error_text=None)
    metadata = AssistantMessageMetadataV4(
        message_schema_version=4,
        ui_parts=(completed,),
        canonical_checkpoint=_checkpoint(),
    )

    dumped = _public_dump(metadata)

    assert dumped == {
        "ui_parts": [
            {
                "type": "tool-statement_search",
                "toolCallId": "statement-current",
                "state": "output-available",
                "title": "Using statement search",
                "input": {"summary": "Query: Theorem 4.5"},
            }
        ]
    }
    assert all("output" not in part for part in dumped["ui_parts"])
    assert "document_id" not in str(dumped)


def test_new_failed_tool_part_retains_summary_and_safe_error_only() -> None:
    pending = assistant_tool_input_part(
        tool_name="statement_search",
        tool_call_id="statement-failed",
        tool_input=AssistantStatementSearchInput(query="Theorem 4.5"),
        title="Using statement search",
    )
    completed = assistant_tool_output_part(
        pending,
        error_text="Unable to complete this tool call.",
    )
    metadata = AssistantMessageMetadataV4(
        message_schema_version=4,
        ui_parts=(completed,),
        canonical_checkpoint=_checkpoint(),
    )

    dumped = _public_dump(metadata)

    assert dumped == {
        "ui_parts": [
            {
                "type": "tool-statement_search",
                "toolCallId": "statement-failed",
                "state": "output-error",
                "title": "Using statement search",
                "input": {"summary": "Query: Theorem 4.5"},
                "errorText": "Unable to complete this tool call.",
            }
        ]
    }
    assert "output" not in dumped["ui_parts"][0]


def test_every_canonical_tool_lifecycle_round_trips_to_public_projection() -> None:
    samples: dict[str, AssistantToolInput] = {
        "list_project_documents": AssistantNoToolInput(),
        "retrieve_project_context": AssistantRetrieveProjectContextInput(query="q"),
        "read_file": AssistantReadFileInput(),
        "statement_search": AssistantStatementSearchInput(query="Theorem 1"),
        "external_source_search": AssistantExternalSourceSearchInput(
            query="compactness"
        ),
        "external_source_fetch": AssistantExternalSourceFetchInput(
            source="nlab", article="compactness"
        ),
        "arxiv_search": AssistantArxivSearchInput(query="compactness"),
        "arxiv_read": AssistantArxivReadInput(versioned_arxiv_id="2012.40071v1"),
    }
    assert samples.keys() == PDF_CHAT_TOOL_INPUT_TYPES.keys()

    for tool_name, tool_input in samples.items():
        assert isinstance(tool_input, PDF_CHAT_TOOL_INPUT_TYPES[tool_name])
        pending = assistant_tool_input_part(
            tool_name=tool_name,
            tool_call_id=f"{tool_name}-call",
            tool_input=tool_input,
            title=f"Using {tool_name}",
        )
        states = (
            pending,
            assistant_tool_output_part(pending, error_text=None),
            assistant_tool_output_part(pending, error_text="Tool failed safely."),
        )

        for part in states:
            metadata = AssistantMessageMetadataV4(
                message_schema_version=4,
                ui_parts=(part,),
                canonical_checkpoint=_checkpoint(),
            )
            dumped = _public_dump(metadata)
            projected = dumped["ui_parts"][0]
            assert projected["type"] == f"tool-{tool_name}"
            assert projected["state"] == part.state
            assert projected["input"] == {"summary": part.input.summary}
            assert ("errorText" in projected) is (part.state == "output-error")


def test_completed_tool_part_rejects_raw_input_and_output() -> None:
    raw = {
        "message_schema_version": 4,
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

    with pytest.raises(CurrentChatMessageMetadataInvalidError):
        project_public_chat_message_metadata(
            message_id=uuid4(),
            role=ChatMessageRole.ai,
            metadata=raw,
        )


def test_failed_tool_part_rejects_raw_input_and_output() -> None:
    raw = {
        "message_schema_version": 4,
        "ui_parts": [
            {
                "type": "tool-read_file",
                "toolCallId": "read-legacy",
                "state": "output-error",
                "input": {"document_id": "doc-1"},
                "output": {"traceback": "private"},
                "errorText": "Unable to complete this tool call.",
                "title": "Reading PDF markdown",
            }
        ],
    }

    with pytest.raises(CurrentChatMessageMetadataInvalidError):
        project_public_chat_message_metadata(
            message_id=uuid4(),
            role=ChatMessageRole.ai,
            metadata=raw,
        )


def test_public_tool_display_text_has_explicit_size_bounds() -> None:
    adapter = TypeAdapter(PublicUiPart)
    pending = {
        "type": "tool-read_file",
        "toolCallId": "read-pending",
        "state": "input-available",
        "input": {"summary": "x" * TOOL_INPUT_SUMMARY_MAX_CHARS},
        "title": "Reading PDF markdown",
    }
    failed = {
        "type": "tool-read_file",
        "toolCallId": "read-failed",
        "state": "output-error",
        "input": {"summary": "Starting at line 1"},
        "errorText": "x" * TOOL_ERROR_TEXT_MAX_CHARS,
        "title": "Reading PDF markdown",
    }

    adapter.validate_python(pending)
    adapter.validate_python(failed)
    with pytest.raises(ValidationError):
        adapter.validate_python(
            {
                **pending,
                "input": {"summary": "x" * (TOOL_INPUT_SUMMARY_MAX_CHARS + 1)},
            }
        )
    with pytest.raises(ValidationError):
        adapter.validate_python(
            {**failed, "errorText": "x" * (TOOL_ERROR_TEXT_MAX_CHARS + 1)}
        )


def test_source_geometry_aliases_and_optional_omission_are_preserved() -> None:
    part = AssistantRagSourcesPart(
        type="data-rag-sources",
        id="retrieve-1",
        data=AssistantRagSourcesData(sources=(_rag_source(),)),
    )
    metadata = AssistantMessageMetadataV4(
        message_schema_version=4,
        ui_parts=(part,),
        canonical_checkpoint=_checkpoint(),
    )

    dumped = _public_dump(metadata)

    source = dumped["ui_parts"][0]["data"]["sources"][0]  # type: ignore[index]
    assert source["citationId"] == "doc-1:chunk:chunk-1"
    assert source["target"]["kind"] == "lines"
    assert source["target"]["regions"] == [
        {"page_index": 0, "bbox_2d": None, "global_line_index": 0}
    ]
    assert "block_index" not in source["target"]["regions"][0]


def test_rag_companions_project_as_separate_closed_public_targets() -> None:
    rag_source = AssistantRagCitationSource.model_validate(
        {
            **_rag_source().model_dump(mode="json", by_alias=True),
            "companions": [
                {
                    "statementIndex": 7,
                    "name": "Theorem 4.5",
                    "partKind": "proof",
                    "target": {
                        "kind": "pdf",
                        "pageIndices": [5],
                        "regions": [{"page_index": 5, "bbox_2d": [5, 6, 7, 8]}],
                    },
                },
                {
                    "statementIndex": 8,
                    "name": "Lemma 4.6",
                    "partKind": "statement",
                    "target": None,
                },
            ],
        }
    )
    metadata = AssistantMessageMetadataV4(
        message_schema_version=4,
        ui_parts=(
            AssistantRagSourcesPart(
                type="data-rag-sources",
                id="retrieve-companions",
                data=AssistantRagSourcesData(sources=(rag_source,)),
            ),
        ),
        canonical_checkpoint=_checkpoint(),
    )

    dumped = _public_dump(metadata)

    source = dumped["ui_parts"][0]["data"]["sources"][0]  # type: ignore[index]
    assert source["companions"] == [
        {
            "statementIndex": 7,
            "name": "Theorem 4.5",
            "partKind": "proof",
            "target": {
                "kind": "pdf",
                "pageIndices": [5],
                "regions": [{"page_index": 5, "bbox_2d": [5.0, 6.0, 7.0, 8.0]}],
            },
        },
        {
            "statementIndex": 8,
            "name": "Lemma 4.6",
            "partKind": "statement",
            "target": None,
        },
    ]


def test_historical_long_source_labels_hydrate_and_project_to_new_bounds() -> None:
    source = _rag_source().model_copy(
        update={
            "title": "t" * 200,
            "snippet": "s" * 400,
        }
    )
    metadata = AssistantMessageMetadataV4(
        message_schema_version=4,
        ui_parts=(
            AssistantRagSourcesPart(
                type="data-rag-sources",
                id="retrieve-long-history",
                data=AssistantRagSourcesData(sources=(source,)),
            ),
        ),
        canonical_checkpoint=_checkpoint(),
    )

    dumped = _public_dump(metadata)
    projected = dumped["ui_parts"][0]["data"]["sources"][0]  # type: ignore[index]

    assert len(projected["title"]) == 160
    assert projected["title"].endswith("…")
    assert len(projected["snippet"]) == 320
    assert projected["snippet"].endswith("…")


def test_statement_mention_annotations_project_as_closed_public_contract() -> None:
    metadata = AssistantMessageMetadataV4.model_validate(
        {
            "message_schema_version": 4,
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
                }
            ]
        },
    }


def test_registry_requested_route_projects_without_execution_details() -> None:
    provider_id = uuid4()
    model_id = uuid4()
    compatibility = normalize_model_adapter_request(
        adapter_family="openai_compatible",
        reasoning_effort="high",
        thinking_enabled=False,
    ).compatibility
    route = ModelExecutionRef(
        provider_id=provider_id,
        model_id=model_id,
        remote_model_id="private-remote-id",
        adapter_family="openai_compatible",
        compatibility=compatibility,
    )
    metadata = AssistantMessageMetadataV4(
        message_schema_version=4,
        canonical_checkpoint=_checkpoint(),
        model_route=model_route_summary(requested=route, actual=(route,)),
    )

    assert _public_dump(metadata) == {
        "model_route": {
            "providerId": str(provider_id),
            "modelId": str(model_id),
        }
    }


def test_environment_requested_route_projects_deterministic_identity() -> None:
    route = ModelExecutionRef(
        schema_version=1,
        provider_id=uuid4(),
        model_id=uuid4(),
        remote_model_id="environment-model",
        adapter_family="openai_compatible",
    )

    assert project_public_model_route_ref(route) == LlmRouteRefSchema(
        providerId=route.provider_id,
        modelId=route.model_id,
    )


def test_typed_future_internal_fields_never_leak() -> None:
    class FutureRagSource(AssistantRagCitationSource):
        future_secret: StrictStr

    class FutureAssistantMetadata(AssistantMessageMetadataV4):
        future_checkpoint: StrictStr

    source = FutureRagSource.model_validate(
        {
            **_rag_source().model_dump(mode="json", by_alias=True, exclude_unset=True),
            "future_secret": "no",
        }
    )
    data = AssistantRagSourcesData.model_construct(sources=(source,))
    part = AssistantRagSourcesPart.model_construct(
        _fields_set={"type", "id", "data"},
        type="data-rag-sources",
        id="retrieve-future",
        data=data,
    )
    metadata = FutureAssistantMetadata(
        message_schema_version=4,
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
    metadata = AssistantMessageMetadataV4(
        message_schema_version=4,
        canonical_checkpoint=_checkpoint(),
    )

    assert project_public_assistant_metadata(metadata) is None


def test_unknown_top_level_internal_metadata_is_rejected() -> None:
    message_id = uuid4()
    raw = {
        "message_schema_version": 4,
        "ui_parts": [{"type": "step-start"}],
        "private_assistant_data": {
            "retained": True,
            "nested": ["never public"],
        },
    }

    with pytest.raises(
        CurrentChatMessageMetadataInvalidError,
        match=rf"Stored assistant message {message_id} metadata is undecodable",
    ):
        project_public_chat_message_metadata(
            message_id=message_id,
            role=ChatMessageRole.ai,
            metadata=raw,
        )


def test_malformed_supported_version_has_contextual_failure() -> None:
    message_id = uuid4()
    with pytest.raises(
        CurrentChatMessageMetadataInvalidError,
        match=rf"Stored assistant message {message_id} metadata is undecodable",
    ):
        project_public_chat_message_metadata(
            message_id=message_id,
            role=ChatMessageRole.ai,
            metadata={"message_schema_version": 4, "ui_parts": "bad"},
        )


@pytest.mark.parametrize("version", [1, 2, 3, True, 5, [], {}])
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


def test_public_ui_part_schema_has_one_closed_tool_lifecycle() -> None:
    schema = TypeAdapter(PublicUiPart).json_schema()

    definitions = schema["$defs"]
    expected_discriminators = {
        f"tool-{tool_name}" for tool_name in PDF_CHAT_TOOL_INPUT_TYPES
    }
    assert set(definitions["AssistantToolPartType"]["enum"]) == expected_discriminators
    tool_state_refs = {
        candidate["$ref"].rsplit("/", 1)[-1]
        for candidate in definitions["PublicToolPart"]["oneOf"]
    }
    assert tool_state_refs == {
        "PublicToolInputPart",
        "PublicToolOutputPart",
        "PublicToolErrorPart",
    }


@pytest.mark.parametrize(
    "field", ["selections", "ui_parts", "citation_context", "model_route"]
)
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
