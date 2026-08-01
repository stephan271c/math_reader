from __future__ import annotations

from jsonschema import Draft202012Validator

from tests.app.openapi_contract_support import (
    get_operation,
    schema_properties,
)


def test_openapi_chat_stream_response(openapi_schema: dict) -> None:
    operation = get_operation(
        openapi_schema,
        "/api/v1/chat/threads/{thread_id}/stream",
        "post",
    )
    content = operation["responses"]["200"]["content"]
    assert set(content) == {"text/event-stream"}
    assert content["text/event-stream"] == {}
    assert operation["responses"]["200"]["headers"] == {
        "x-resumable-stream-id": {
            "description": "Opaque identifier for resuming this active stream.",
            "schema": {"type": "string", "format": "uuid"},
        }
    }

    resume_responses = get_operation(
        openapi_schema,
        "/api/v1/chat/threads/{thread_id}/streams/{stream_id}",
        "get",
    )["responses"]
    assert set(resume_responses["200"]["content"]) == {"text/event-stream"}
    assert "content" not in resume_responses["204"]

    stop_responses = get_operation(
        openapi_schema,
        "/api/v1/chat/threads/{thread_id}/active-stream",
        "delete",
    )["responses"]
    assert "content" not in stop_responses["204"]


def test_openapi_chat_observation_and_history_revision(openapi_schema: dict) -> None:
    history_response = get_operation(
        openapi_schema,
        "/api/v1/chat/threads/{thread_id}/messages",
        "get",
    )["responses"]["200"]
    assert history_response["headers"]["x-chat-canonical-revision"] == {
        "description": "Monotonic revision of the returned canonical history.",
        "schema": {"type": "integer", "minimum": 0},
    }

    observation_response = get_operation(
        openapi_schema,
        "/api/v1/chat/threads/{thread_id}/observation",
        "get",
    )["responses"]["200"]
    assert observation_response["content"]["text/event-stream"]["schema"] == {
        "$ref": "#/components/schemas/ChatThreadObservation"
    }
    observation = openapi_schema["components"]["schemas"]["ChatThreadObservation"]
    assert observation["additionalProperties"] is False
    assert set(observation["required"]) == {
        "thread_id",
        "canonical_revision",
        "activity",
    }
    assert observation["properties"]["activity"] == {
        "enum": ["idle", "running"],
        "title": "Activity",
        "type": "string",
    }


def test_openapi_chat_command_requests_are_strict_and_operation_specific(
    openapi_schema: dict,
) -> None:
    runtime_fields = {
        "agentModel",
        "agentApiKey",
        "agentProvider",
        "agentBaseUrl",
        "agentReasoningEffort",
    }
    expected = {"ChatForkRequest": ({"workspaceState"}, {"workspaceState"})}

    for schema_name, (properties, required) in expected.items():
        request_schema = openapi_schema["components"]["schemas"][schema_name]
        assert request_schema["additionalProperties"] is False
        assert set(request_schema["properties"]) == properties
        assert set(request_schema.get("required", [])) == required

    stream_union = openapi_schema["components"]["schemas"]["ChatStreamRequest"]
    assert stream_union["discriminator"] == {
        "propertyName": "trigger",
        "mapping": {
            "regenerate-message": "#/components/schemas/ChatStreamRegenerateRequest",
            "submit-message": "#/components/schemas/ChatStreamSubmitRequest",
        },
    }
    assert stream_union["oneOf"] == [
        {"$ref": "#/components/schemas/ChatStreamSubmitRequest"},
        {"$ref": "#/components/schemas/ChatStreamRegenerateRequest"},
    ]

    stream_members = {
        "ChatStreamSubmitRequest": (
            runtime_fields
            | {"action", "id", "message", "selections", "trigger", "workspaceState"},
            {"id", "message", "trigger", "workspaceState"},
        ),
        "ChatStreamRegenerateRequest": (
            runtime_fields | {"id", "messageId", "trigger"},
            {"id", "messageId", "trigger"},
        ),
    }
    for schema_name, (properties, required) in stream_members.items():
        request_schema = openapi_schema["components"]["schemas"][schema_name]
        assert request_schema["additionalProperties"] is False
        assert set(request_schema["properties"]) == properties
        assert set(request_schema["required"]) == required

    request_schemas_by_path = {
        "/api/v1/chat/threads/{thread_id}/stream": "ChatStreamRequest",
        (
            "/api/v1/chat/threads/{thread_id}/messages/{assistant_message_id}/fork"
        ): "ChatForkRequest",
    }
    for path, schema_name in request_schemas_by_path.items():
        request_schema = get_operation(openapi_schema, path, "post")["requestBody"][
            "content"
        ]["application/json"]["schema"]
        assert request_schema == {"$ref": f"#/components/schemas/{schema_name}"}


def test_openapi_omits_legacy_chat_lifecycle_contracts(openapi_schema: dict) -> None:
    legacy_paths = {
        "/api/v1/chat/threads/{thread_id}/runs",
        "/api/v1/chat/threads/{thread_id}/messages/{human_message_id}/regenerate",
        "/api/v1/chat/threads/{thread_id}/messages/{human_message_id}/edit",
        "/api/v1/chat/threads/{thread_id}/runs/current",
        "/api/v1/chat/threads/{thread_id}/events",
    }
    assert legacy_paths.isdisjoint(openapi_schema["paths"])

    legacy_schemas = {
        "ChatRunAdmissionRead",
        "ChatThreadRunStatusEventRead",
        "ChatThreadRunStartedEventRead",
        "ChatThreadRunChunkEventRead",
        "ChatThreadRunFailedEventRead",
        "ChatThreadRunCancelledEventRead",
        "ChatThreadRunIdleEventRead",
    }
    assert legacy_schemas.isdisjoint(openapi_schema["components"]["schemas"])


def test_openapi_chat_message_metadata_is_typed_and_allowlisted(
    openapi_schema: dict,
) -> None:
    message_schema = openapi_schema["components"]["schemas"]["ChatMessageRead"]
    metadata_json = schema_properties(openapi_schema, "ChatMessageRead")[
        "metadata_json"
    ]

    assert "metadata_json" in message_schema["required"]
    object_schema = metadata_json["anyOf"][0]
    assert object_schema == {"$ref": "#/components/schemas/PublicChatMessageMetadata"}
    public_metadata = openapi_schema["components"]["schemas"][
        "PublicChatMessageMetadata"
    ]
    assert public_metadata["additionalProperties"] is False
    assert set(public_metadata["properties"]) == {
        "citation_context",
        "selections",
        "ui_parts",
    }
    assert not public_metadata.get("required")
    for property_name in ("citation_context", "selections", "ui_parts"):
        property_schema = public_metadata["properties"][property_name]
        assert property_schema.get("type") != "null"
        assert all(
            candidate.get("type") != "null"
            for candidate in property_schema.get("anyOf", [])
        )
    assert "canonical_checkpoint" not in public_metadata["properties"]

    selection = openapi_schema["components"]["schemas"]["PublicChatSelection"]
    assert selection["additionalProperties"] is False
    assert set(selection["properties"]) == {
        "document_id",
        "document_title",
        "pages",
        "text",
    }
    assert {
        "raw_pdf_text",
        "source_offsets",
        "sentence_indices",
        "statements",
        "selection_expansion",
    }.isdisjoint(selection["properties"])

    ui_parts = public_metadata["properties"]["ui_parts"]["items"]
    expected_part_types = {
        "step-start",
        "text",
        "reasoning",
        "tool-list_project_documents",
        "tool-retrieve_project_context",
        "tool-read_file",
        "tool-statement_search",
        "data-statement-search-source",
        "data-rag-sources",
        "data-statement-mention-annotations",
    }
    assert ui_parts["discriminator"]["propertyName"] == "type"
    assert set(ui_parts["discriminator"]["mapping"]) == expected_part_types

    components = openapi_schema["components"]["schemas"]
    public_part_schema_names: set[str] = set()
    for variant in ui_parts["oneOf"]:
        schema_name = variant["$ref"].rsplit("/", 1)[-1]
        variant_schema = components[schema_name]
        if "discriminator" not in variant_schema:
            public_part_schema_names.add(schema_name)
            continue
        assert variant_schema["discriminator"]["propertyName"] == "state"
        assert set(variant_schema["discriminator"]["mapping"]) == {
            "input-available",
            "output-available",
            "output-error",
        }
        public_part_schema_names.update(
            member["$ref"].rsplit("/", 1)[-1] for member in variant_schema["oneOf"]
        )

    public_part_types = {
        components[schema_name]["properties"]["type"].get("const")
        for schema_name in public_part_schema_names
    }
    assert public_part_types == expected_part_types

    assert {
        "PersistedUiPart",
        "PersistedToolPart",
        "PersistedDataPart",
        "ChatSelectionMetadataV1",
    }.isdisjoint(components)
    for schema_name in public_part_schema_names:
        assert components[schema_name]["additionalProperties"] is False

    citation_context = components["PublicCitationContext"]
    assert citation_context["required"] == ["current_pdf_document_id"]
    assert {
        candidate.get("type")
        for candidate in citation_context["properties"]["current_pdf_document_id"][
            "anyOf"
        ]
    } == {"string", "null"}

    retrieval_result = components["PublicRetrievalResult"]
    statement_items = retrieval_result["properties"]["statements"]["items"]
    assert statement_items == {
        "$ref": "#/components/schemas/PublicRetrievalStatementResult"
    }
    retrieval_statement = components["PublicRetrievalStatementResult"]
    assert retrieval_statement["additionalProperties"] is False
    assert set(retrieval_statement["properties"]) == {
        "name",
        "references",
        "used_by",
    }
    assert set(retrieval_statement["required"]) == {
        "name",
        "references",
        "used_by",
    }

    statement_result = components["PublicStatementSearchResult"]
    assert statement_result["properties"]["equations"]["items"] == {"type": "string"}

    for content_part_name in ("PublicTextPart", "PublicReasoningPart"):
        assert "state" in components[content_part_name]["required"]
    assert "snippet" in components["PublicRagCitationSource"]["required"]

    mention = components["PublicStatementMentionOccurrence"]
    assert set(mention["required"]) == {
        "text_part_index",
        "start_utf16",
        "end_utf16",
        "overlap_group",
        "statement_index",
        "statement_name",
        "resolution",
    }
    resolution = components["PublicStatementMentionResolution"]
    assert resolution["properties"]["method"] == {
        "enum": [
            "exact",
            "exact_alias",
            "exact_plural",
            "type_typo",
            "unique_label_fallback",
            "parent_label_fallback",
            "duplicate_fallback",
            "exact_untyped_name",
        ],
        "title": "Method",
        "type": "string",
    }
    assert resolution["properties"]["matched_label_kind"] == {
        "anyOf": [
            {
                "enum": ["author_label", "system_number", "declared_alias"],
                "type": "string",
            },
            {"const": "name", "type": "string"},
        ],
        "title": "Matched Label Kind",
    }
    assert resolution["properties"]["label_normalization_tier"] == {
        "enum": ["exact", "terminal_punctuation", "parent_subitem"],
        "title": "Label Normalization Tier",
        "type": "string",
    }
    assert resolution["properties"]["type_match_method"] == {
        "anyOf": [
            {
                "enum": ["exact", "exact_alias", "exact_plural", "type_typo"],
                "type": "string",
            },
            {"type": "null"},
        ],
        "title": "Type Match Method",
    }
    assert resolution["properties"]["tie_breaker"] == {
        "enum": ["none", "statement_index"],
        "title": "Tie Breaker",
        "type": "string",
    }


def test_openapi_chat_history_exposes_only_visible_roles_and_no_private_snapshots(
    openapi_schema: dict,
) -> None:
    components = openapi_schema["components"]["schemas"]

    assert components["ChatMessageRole"] == {
        "description": "Visible conversation message roles.",
        "enum": ["human", "ai"],
        "title": "ChatMessageRole",
        "type": "string",
    }
    assert "turn_context_json" not in components["ChatMessageRead"]["properties"]
    assert not any("TurnContext" in schema_name for schema_name in components)


def test_representative_chat_history_validates_against_openapi_response_schema(
    openapi_schema: dict,
) -> None:
    response_schema = get_operation(
        openapi_schema,
        "/api/v1/chat/threads/{thread_id}/messages",
        "get",
    )["responses"]["200"]["content"]["application/json"]["schema"]
    validation_schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "components": openapi_schema["components"],
        **response_schema,
    }
    messages = [
        {
            "id": "00000000-0000-0000-0000-000000000001",
            "thread_id": "00000000-0000-0000-0000-000000000010",
            "role": "human",
            "content": "Question",
            "metadata_json": None,
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
        },
        {
            "id": "00000000-0000-0000-0000-000000000002",
            "thread_id": "00000000-0000-0000-0000-000000000010",
            "role": "ai",
            "content": "Answer",
            "metadata_json": {
                "ui_parts": [
                    {
                        "type": "tool-statement_search",
                        "toolCallId": "statement-null",
                        "state": "output-available",
                        "title": "Using statement search",
                        "input": {"query": "Missing theorem"},
                        "output": None,
                    }
                ],
                "citation_context": {"current_pdf_document_id": None},
            },
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
        },
    ]

    Draft202012Validator(validation_schema).validate(messages)


def test_openapi_chat_thread_workspace_state_uses_camel_case_aliases(
    openapi_schema: dict,
) -> None:
    thread_properties = schema_properties(openapi_schema, "ChatThreadRead")
    request_properties = schema_properties(
        openapi_schema,
        "ChatThreadWorkspaceStateUpdate",
    )
    request_schema = openapi_schema["components"]["schemas"][
        "ChatThreadWorkspaceStateUpdate"
    ]
    response_properties = schema_properties(
        openapi_schema,
        "ChatThreadWorkspaceStateRead",
    )
    response_schema = openapi_schema["components"]["schemas"][
        "ChatThreadWorkspaceStateRead"
    ]

    assert "workspaceState" in thread_properties
    assert "workspace_state" not in thread_properties
    assert set(request_properties) == {
        "openDocumentIds",
        "activeDocumentId",
        "pageByDocumentId",
    }
    assert set(request_schema["required"]) == {
        "openDocumentIds",
        "activeDocumentId",
        "pageByDocumentId",
    }
    assert request_schema["additionalProperties"] is False
    assert "schemaVersion" not in request_properties
    assert set(response_properties) == {
        "schemaVersion",
        "openDocumentIds",
        "activeDocumentId",
        "pageByDocumentId",
    }
    assert set(response_schema["required"]) == {
        "schemaVersion",
        "openDocumentIds",
        "activeDocumentId",
        "pageByDocumentId",
    }
    assert response_schema["additionalProperties"] is False
    assert not any("_" in field_name for field_name in response_properties)


def test_openapi_uses_thread_summaries_only_for_project_list(
    openapi_schema: dict,
) -> None:
    list_schema = get_operation(
        openapi_schema,
        "/api/v1/projects/{project_id}/chat/threads",
        "get",
    )["responses"]["200"]["content"]["application/json"]["schema"]
    assert list_schema == {
        "items": {"$ref": "#/components/schemas/ChatThreadSummaryRead"},
        "type": "array",
        "title": "Response Listprojectchatthreads",
    }
    summary_schema = openapi_schema["components"]["schemas"]["ChatThreadSummaryRead"]
    assert set(summary_schema["properties"]) == {
        "id",
        "project_id",
        "title",
        "created_at",
        "updated_at",
    }
    assert set(summary_schema["required"]) == set(summary_schema["properties"])

    full_threadoperations = (
        ("/api/v1/projects/{project_id}/chat/threads", "post", "200"),
        ("/api/v1/chat/threads/{thread_id}", "get", "200"),
        ("/api/v1/chat/threads/{thread_id}", "patch", "200"),
        (
            "/api/v1/chat/threads/{thread_id}/messages/{assistant_message_id}/fork",
            "post",
            "201",
        ),
    )
    for path, method, status_code in full_threadoperations:
        response_schema = get_operation(openapi_schema, path, method)["responses"][
            status_code
        ]["content"]["application/json"]["schema"]
        assert response_schema == {"$ref": "#/components/schemas/ChatThreadRead"}


def test_openapi_exposes_only_server_generated_thread_creation(
    openapi_schema: dict,
) -> None:
    collection_path = "/api/v1/projects/{project_id}/chat/threads"
    item_path = "/api/v1/projects/{project_id}/chat/threads/{thread_id}"
    assert set(openapi_schema["paths"][collection_path]) == {"get", "post"}
    assert set(openapi_schema["paths"][item_path]) == {"delete"}

    create = get_operation(openapi_schema, collection_path, "post")
    idempotency_header = next(
        parameter
        for parameter in create["parameters"]
        if parameter["in"] == "header" and parameter["name"] == "Idempotency-Key"
    )
    assert idempotency_header["required"] is True
    assert idempotency_header["schema"]["type"] == "string"
    assert idempotency_header["schema"]["minLength"] == 16
    assert idempotency_header["schema"]["maxLength"] == 128
    assert idempotency_header["schema"]["pattern"] == r"^[\x21-\x7e]+$"
    assert create["responses"]["409"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/ErrorResponse"
    }
