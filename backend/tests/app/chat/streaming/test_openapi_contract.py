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

    resume_operation = get_operation(
        openapi_schema,
        "/api/v1/chat/threads/{thread_id}/streams/{stream_id}",
        "get",
    )
    resume_responses = resume_operation["responses"]
    assert set(resume_responses["200"]["content"]) == {"text/event-stream"}
    assert "content" not in resume_responses["204"]
    cursor = next(
        parameter
        for parameter in resume_operation["parameters"]
        if parameter["name"] == "cursor"
    )
    assert cursor["in"] == "query"
    assert cursor["required"] is True
    assert cursor["schema"]["type"] == "integer"

    stop_responses = get_operation(
        openapi_schema,
        "/api/v1/chat/threads/{thread_id}/active-stream",
        "delete",
    )["responses"]
    assert "content" not in stop_responses["204"]


def test_openapi_chat_observation_and_history_revision(openapi_schema: dict) -> None:
    history_operation = get_operation(
        openapi_schema,
        "/api/v1/chat/threads/{thread_id}/messages",
        "get",
    )
    history_schema = history_operation["responses"]["200"]["content"][
        "application/json"
    ]["schema"]
    assert history_schema == {"$ref": "#/components/schemas/ChatHistoryPageRead"}
    history_page = openapi_schema["components"]["schemas"]["ChatHistoryPageRead"]
    assert "last_admitted_model_route" not in history_page["properties"]
    history_parameters = {
        parameter["name"]: parameter for parameter in history_operation["parameters"]
    }
    assert history_parameters["limit"]["schema"] == {
        "type": "integer",
        "maximum": 100,
        "minimum": 1,
        "default": 50,
        "title": "Limit",
    }
    assert history_parameters["before"]["required"] is False

    assert (
        "/api/v1/chat/threads/{thread_id}/messages/sync" not in openapi_schema["paths"]
    )
    assert "ChatHistorySyncRead" not in openapi_schema["components"]["schemas"]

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
    runtime_fields = {"modelRoute", "reasoningEffort"}
    expected = {"ChatForkRequest": ({"workspaceState"}, {"workspaceState"})}

    for schema_name, (properties, required) in expected.items():
        request_schema = openapi_schema["components"]["schemas"][schema_name]
        assert request_schema["additionalProperties"] is False
        assert set(request_schema["properties"]) == properties
        assert set(request_schema.get("required", [])) == required

    stream_union = openapi_schema["components"]["schemas"]["ChatStreamRequest"]
    assert stream_union["discriminator"] == {
        "propertyName": "command",
        "mapping": {
            "edit": "#/components/schemas/ChatStreamEditRequest",
            "regenerate": "#/components/schemas/ChatStreamRegenerateRequest",
            "submit": "#/components/schemas/ChatStreamSubmitRequest",
        },
    }
    assert stream_union["oneOf"] == [
        {"$ref": "#/components/schemas/ChatStreamSubmitRequest"},
        {"$ref": "#/components/schemas/ChatStreamEditRequest"},
        {"$ref": "#/components/schemas/ChatStreamRegenerateRequest"},
    ]

    stream_members = {
        "ChatStreamSubmitRequest": (
            runtime_fields | {"command", "text", "selections", "workspaceState"},
            {"command", "text", "workspaceState"},
        ),
        "ChatStreamEditRequest": (
            runtime_fields | {"command", "targetMessageId", "text", "workspaceState"},
            {"command", "targetMessageId", "text", "workspaceState"},
        ),
        "ChatStreamRegenerateRequest": (
            runtime_fields | {"command", "targetMessageId"},
            {"command", "targetMessageId"},
        ),
    }
    for schema_name, (properties, required) in stream_members.items():
        request_schema = openapi_schema["components"]["schemas"][schema_name]
        assert request_schema["additionalProperties"] is False
        assert set(request_schema["properties"]) == properties
        assert set(request_schema["required"]) == required
        assert request_schema["properties"]["modelRoute"]["anyOf"] == [
            {"$ref": "#/components/schemas/ProviderModelRefSchema"},
            {"type": "null"},
        ]
        assert request_schema["properties"]["reasoningEffort"]["anyOf"][0]["enum"] == [
            "default",
            "none",
            "minimal",
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        ]
    assert {
        "ChatStreamEditActionRequest",
        "PdfChatSubmittedMessageRequest",
        "PdfChatTextPartRequest",
    }.isdisjoint(openapi_schema["components"]["schemas"])
    assert (
        openapi_schema["components"]["schemas"]["ChatStreamSubmitRequest"][
            "properties"
        ]["text"]["maxLength"]
        == 20_000
    )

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


def test_openapi_chat_history_rows_are_role_discriminated_and_allowlisted(
    openapi_schema: dict,
) -> None:
    components = openapi_schema["components"]["schemas"]
    human = components["ChatHumanHistoryMessageRead"]
    assistant = components["ChatAssistantHistoryMessageRead"]
    assert human["additionalProperties"] is False
    assert assistant["additionalProperties"] is False
    assert set(human["properties"]) == {"id", "role", "text", "selections"}
    assert set(human["required"]) == {"id", "role", "text"}
    assert set(assistant["properties"]) == {
        "id",
        "role",
        "parts",
        "citation_context",
    }
    assert set(assistant["required"]) == {"id", "role", "parts"}
    assert human["properties"]["role"]["const"] == "human"
    assert assistant["properties"]["role"]["const"] == "ai"
    assert {
        "thread_id",
        "content",
        "metadata_json",
        "created_at",
        "updated_at",
    }.isdisjoint(human["properties"] | assistant["properties"])
    assert {
        "ChatMessageRead",
        "PublicChatMessageMetadata",
        "ChatThreadRead",
    }.isdisjoint(components)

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

    ui_parts = assistant["properties"]["parts"]["items"]
    expected_part_types = {
        "text",
        "reasoning",
        "tool-list_project_documents",
        "tool-retrieve_project_context",
        "tool-read_file",
        "tool-statement_search",
        "tool-external_source_search",
        "tool-external_source_fetch",
        "tool-arxiv_search",
        "tool-arxiv_read",
        "data-statement-search-source",
        "data-rag-sources",
        "data-read-file-result",
        "data-project-documents-result",
        "data-external-source-tool-result",
        "data-statement-mention-annotations",
    }
    top_level_schema_names = {
        variant["$ref"].rsplit("/", 1)[-1] for variant in ui_parts["anyOf"]
    }
    tool_lifecycle = components["PublicToolPart"]
    assert tool_lifecycle["discriminator"]["propertyName"] == "state"
    assert set(tool_lifecycle["discriminator"]["mapping"]) == {
        "input-available",
        "output-available",
        "output-error",
    }
    tool_schema_names = {
        member["$ref"].rsplit("/", 1)[-1] for member in tool_lifecycle["oneOf"]
    }
    assert tool_schema_names == {
        "PublicToolInputPart",
        "PublicToolOutputPart",
        "PublicToolErrorPart",
    }
    public_part_schema_names = (top_level_schema_names - {"PublicToolPart"}) | (
        tool_schema_names
    )
    public_part_types = {
        components[schema_name]["properties"]["type"].get("const")
        for schema_name in top_level_schema_names - {"PublicToolPart"}
    }
    assert public_part_types | set(components["AssistantToolPartType"]["enum"]) == (
        expected_part_types
    )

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

    for content_part_name in ("PublicTextPart", "PublicReasoningPart"):
        assert "state" in components[content_part_name]["required"]
    pending_tool = components["PublicToolInputPart"]
    completed_tool = components["PublicToolOutputPart"]
    failed_tool = components["PublicToolErrorPart"]
    assert set(pending_tool["properties"]) == {
        "type",
        "toolCallId",
        "title",
        "state",
        "input",
    }
    assert set(completed_tool["properties"]) == {
        "type",
        "toolCallId",
        "title",
        "state",
        "input",
    }
    assert set(failed_tool["properties"]) == {
        "type",
        "toolCallId",
        "title",
        "state",
        "errorText",
        "input",
    }
    assert completed_tool["additionalProperties"] is False
    assert failed_tool["additionalProperties"] is False
    assert "input" in completed_tool["required"]
    assert "input" in failed_tool["required"]
    assert components["PublicToolInputSummary"]["properties"]["summary"] == {
        "maxLength": 200,
        "minLength": 1,
        "title": "Summary",
        "type": "string",
    }
    assert failed_tool["properties"]["errorText"]["maxLength"] == 200

    rag_source = components["PublicRagCitationSource"]
    assert set(rag_source["properties"]) == {
        "citationId",
        "sourceRef",
        "documentId",
        "title",
        "chunkId",
        "regions",
        "companions",
        "snippet",
    }
    assert "snippet" in components["PublicRagCitationSource"]["required"]
    assert "companions" in components["PublicRagCitationSource"]["required"]
    assert rag_source["properties"]["title"]["maxLength"] == 160
    assert rag_source["properties"]["snippet"]["anyOf"][0]["maxLength"] == 320
    companion = components["PublicRagCompanionTarget"]
    assert companion["additionalProperties"] is False
    assert set(companion["properties"]) == {
        "statementIndex",
        "name",
        "partKind",
        "regions",
    }
    assert set(companion["required"]) == {
        "statementIndex",
        "name",
        "partKind",
        "regions",
    }
    assert companion["properties"]["partKind"]["enum"] == ["statement", "proof"]
    statement_source = components["PublicStatementSearchSourceData"]
    assert set(statement_source["properties"]) == {
        "citationId",
        "documentId",
        "title",
        "statementIndex",
        "name",
        "regions",
        "snippet",
    }
    assert statement_source["properties"]["snippet"]["anyOf"][0]["maxLength"] == 800
    assert statement_source["properties"]["title"]["maxLength"] == 160
    assert statement_source["properties"]["name"]["maxLength"] == 160
    citation_region = components["CitationRegionRead"]
    assert citation_region["additionalProperties"] is False
    assert set(citation_region["properties"]) == {"page_index", "rect"}
    assert set(citation_region["required"]) == {"page_index", "rect"}
    assert citation_region["properties"]["rect"]["$ref"].endswith(
        "/StrictSelectionRect"
    )
    assert components["StrictSelectionRect"]["additionalProperties"] is False
    assert {
        "PublicCitationLineTarget",
        "PublicCitationPdfTarget",
        "AppLineRegionPayload",
        "AppPdfRegionPayload",
    }.isdisjoint(components)

    external_entry = components["PublicExternalSourceArtifactEntry"]
    assert external_entry["additionalProperties"] is False
    assert set(external_entry["properties"]) == {
        "source",
        "source_key",
        "title",
        "canonical_url",
        "section",
        "content",
    }
    assert {
        "article_id",
        "upstream_source_key",
        "canonical_text",
        "exact_model_visible_text",
        "result_kind",
        "renderer",
    }.isdisjoint(external_entry["properties"])
    external_display = components["PublicExternalSourceToolDisplayData"]
    assert external_display["additionalProperties"] is False
    assert set(external_display["properties"]) == {"entries", "source_statuses"}
    read_display = components["PublicReadFileDisplayData"]
    assert read_display["properties"]["preview"]["maxLength"] == 800
    project_documents_display = components["PublicProjectDocumentsDisplayData"]
    assert project_documents_display["properties"]["documents"]["maxItems"] == 5
    assert {
        "PublicRetrievalResult",
        "PublicRetrievalStatementResult",
        "PublicDocumentMarkdownRead",
        "PublicStatementSearchResult",
        "PublicStatementMentionResolution",
    }.isdisjoint(components)

    mention = components["PublicStatementMentionOccurrence"]
    assert set(mention["required"]) == {
        "text_part_index",
        "start_utf16",
        "end_utf16",
        "overlap_group",
        "statement_index",
        "statement_name",
    }


def test_openapi_chat_history_exposes_only_visible_roles_and_no_private_snapshots(
    openapi_schema: dict,
) -> None:
    components = openapi_schema["components"]["schemas"]

    for schema_name in (
        "ChatHumanHistoryMessageRead",
        "ChatAssistantHistoryMessageRead",
    ):
        assert "turn_context_json" not in components[schema_name]["properties"]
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
    page = {
        "canonical_revision": 8,
        "has_more": False,
        "next_cursor": None,
        "messages": [
            {
                "id": "00000000-0000-0000-0000-000000000001",
                "role": "human",
                "text": "Question",
            },
            {
                "id": "00000000-0000-0000-0000-000000000002",
                "role": "ai",
                "parts": [
                    {
                        "type": "tool-statement_search",
                        "toolCallId": "statement-null",
                        "state": "output-available",
                        "input": {"summary": "Query: Theorem 4.5"},
                        "title": "Using statement search",
                    }
                ],
                "citation_context": {"current_pdf_document_id": None},
            },
        ],
    }

    Draft202012Validator(validation_schema).validate(page)


def test_openapi_chat_thread_workspace_state_uses_camel_case_aliases(
    openapi_schema: dict,
) -> None:
    thread_properties = schema_properties(openapi_schema, "ChatThreadDetailRead")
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
        "openDocumentIds",
        "activeDocumentId",
        "pageByDocumentId",
    }
    assert set(response_schema["required"]) == {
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
        "updated_at",
    }
    assert set(summary_schema["required"]) == set(summary_schema["properties"])

    detail_operations = (
        ("/api/v1/projects/{project_id}/chat/threads", "post", "200"),
        ("/api/v1/chat/threads/{thread_id}", "get", "200"),
        (
            "/api/v1/chat/threads/{thread_id}/messages/{assistant_message_id}/fork",
            "post",
            "201",
        ),
    )
    for path, method, status_code in detail_operations:
        response_schema = get_operation(openapi_schema, path, method)["responses"][
            status_code
        ]["content"]["application/json"]["schema"]
        assert response_schema == {"$ref": "#/components/schemas/ChatThreadDetailRead"}

    rename_schema = get_operation(
        openapi_schema,
        "/api/v1/chat/threads/{thread_id}",
        "patch",
    )["responses"]["200"]["content"]["application/json"]["schema"]
    assert rename_schema == {"$ref": "#/components/schemas/ChatThreadRenameRead"}
    assert set(
        openapi_schema["components"]["schemas"]["ChatThreadRenameRead"]["properties"]
    ) == {"id", "title", "updated_at"}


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
