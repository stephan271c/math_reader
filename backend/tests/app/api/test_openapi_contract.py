from __future__ import annotations

from collections.abc import Iterator

import pytest

from app.core.config import Settings
from app.main import create_app

HTTP_METHODS = {"delete", "get", "patch", "post", "put"}
ERROR_RESPONSE_REF = {"$ref": "#/components/schemas/ErrorResponse"}
SHARED_ERROR_STATUS_CODES = {"400", "404", "409", "415", "422", "500", "503"}
ERROR_RESPONSE_OMISSION_EXCEPTIONS: dict[tuple[str, str], dict[str, str]] = {}


@pytest.fixture(scope="module")
def openapi_schema() -> dict:
    app = create_app(
        Settings(
            _env_file=None,
            ocr_enabled=False,
            ocr_manage_container=False,
            pdf_chat_test_mode="echo",
        )
    )
    return app.openapi()


def _operation(schema: dict, path: str, method: str) -> dict:
    return schema["paths"][path][method]


def _schema_properties(schema: dict, schema_name: str) -> dict:
    return schema["components"]["schemas"][schema_name]["properties"]


def _schema_candidates(schema_fragment: dict) -> list[dict]:
    candidates = schema_fragment.get("anyOf", [schema_fragment])
    return [candidate for candidate in candidates if isinstance(candidate, dict)]


def _assert_selection_offset_range(schema_fragment: dict) -> None:
    candidates = _schema_candidates(schema_fragment)
    assert any(
        "SelectionOffsetRange" in str(candidate.get("$ref", ""))
        for candidate in candidates
    )
    assert not any(
        candidate.get("additionalProperties") is True for candidate in candidates
    )


def _assert_non_negative_sentence_indices(schema_fragment: dict) -> None:
    array_candidates = [
        candidate
        for candidate in _schema_candidates(schema_fragment)
        if candidate.get("type") == "array"
    ]
    assert len(array_candidates) == 1
    sentence_indices = array_candidates[0]
    assert sentence_indices["items"]["type"] == "integer"
    assert sentence_indices["items"]["minimum"] == 0


def _operations(schema: dict) -> Iterator[tuple[str, str, dict]]:
    for path, path_item in schema["paths"].items():
        for method, operation in path_item.items():
            if method in HTTP_METHODS:
                yield method, path, operation


def test_openapi_uses_stable_operation_ids(openapi_schema: dict) -> None:
    expected = {
        ("post", "/api/v1/projects"): "createProject",
        ("get", "/api/v1/projects"): "listProjects",
        ("get", "/api/v1/projects/{project_id}"): "getProject",
        ("patch", "/api/v1/projects/{project_id}"): "updateProject",
        ("delete", "/api/v1/projects/{project_id}"): "deleteProject",
        ("get", "/api/v1/projects/{project_id}/documents"): "listProjectDocuments",
        (
            "post",
            "/api/v1/projects/{project_id}/documents/upload",
        ): "uploadProjectDocument",
        (
            "post",
            "/api/v1/projects/{project_id}/documents/arxiv",
        ): "importArxivProjectDocument",
        (
            "post",
            "/api/v1/projects/{project_id}/documents/link-existing",
        ): "linkExistingDocuments",
        (
            "delete",
            "/api/v1/projects/{project_id}/documents/{document_id}",
        ): "removeProjectDocument",
        ("get", "/api/v1/documents"): "listDocuments",
        ("get", "/api/v1/documents/{document_id}"): "getDocument",
        ("get", "/api/v1/documents/{document_id}/pdf"): "getDocumentPdf",
        (
            "get",
            "/api/v1/documents/{document_id}/pdf/original",
        ): "getOriginalDocumentPdf",
        (
            "put",
            "/api/v1/documents/{document_id}/pdf/annotated",
        ): "saveAnnotatedDocumentPdf",
        (
            "delete",
            "/api/v1/documents/{document_id}/pdf/annotated",
        ): "resetAnnotatedDocumentPdf",
        ("post", "/api/v1/documents/{document_id}/ocr/retry"): "retryDocumentOcr",
        (
            "post",
            "/api/v1/documents/{document_id}/selection/resolve",
        ): "resolveDocumentSelection",
        (
            "get",
            "/api/v1/documents/{document_id}/chat-anchors",
        ): "listDocumentChatAnchors",
        (
            "post",
            "/api/v1/documents/{document_id}/chat-anchors",
        ): "createDocumentChatAnchor",
        (
            "delete",
            "/api/v1/documents/{document_id}/chat-anchors/{anchor_id}",
        ): "deleteDocumentChatAnchor",
        (
            "post",
            "/api/v1/documents/{document_id}/statements/resume",
        ): "resumeDocumentStatements",
        (
            "get",
            "/api/v1/documents/{document_id}/statement-catalog",
        ): "listDocumentStatementCatalog",
        (
            "get",
            "/api/v1/documents/{document_id}/statements/{statement_index}",
        ): "getDocumentStatementDetail",
        ("post", "/api/v1/documents/{document_id}/rag/retry"): "retryDocumentRag",
        ("get", "/api/v1/projects/{project_id}/chat/threads"): "listProjectChatThreads",
        (
            "put",
            "/api/v1/projects/{project_id}/chat/threads/{thread_id}",
        ): "ensureProjectChatThread",
        (
            "delete",
            "/api/v1/projects/{project_id}/chat/threads/{thread_id}",
        ): "deleteProjectChatThread",
        ("get", "/api/v1/chat/threads/{thread_id}"): "getChatThread",
        ("patch", "/api/v1/chat/threads/{thread_id}"): "updateChatThread",
        ("get", "/api/v1/chat/threads/{thread_id}/messages"): "listChatThreadMessages",
        ("post", "/api/v1/chat/threads/{thread_id}/runs"): "startChatRun",
        (
            "post",
            "/api/v1/chat/threads/{thread_id}/messages/{human_message_id}/regenerate",
        ): "regenerateChatResponse",
        (
            "post",
            "/api/v1/chat/threads/{thread_id}/messages/{assistant_message_id}/fork",
        ): "forkChatThreadAtMessage",
        (
            "post",
            "/api/v1/chat/threads/{thread_id}/messages/{human_message_id}/edit",
        ): "editChatMessage",
        (
            "delete",
            "/api/v1/chat/threads/{thread_id}/runs/current",
        ): "stopCurrentChatRun",
        (
            "get",
            "/api/v1/chat/threads/{thread_id}/events",
        ): "observeChatThreadEvents",
        ("get", "/api/v1/observability/events"): "listObservabilityEvents",
        (
            "get",
            "/api/v1/observability/usage-summary",
        ): "getObservabilityUsageSummary",
        ("get", "/api/v1/settings/ocr"): "getOcrSettings",
        ("put", "/api/v1/settings/ocr"): "updateOcrSettings",
    }

    actual = {
        (method, path): operation["operationId"]
        for method, path, operation in _operations(openapi_schema)
    }

    assert actual == expected
    assert len(actual) == 41


def test_openapi_arxiv_import_uses_strict_shared_extraction_contract(
    openapi_schema: dict,
) -> None:
    operation = _operation(
        openapi_schema,
        "/api/v1/projects/{project_id}/documents/arxiv",
        "post",
    )
    request_schema = operation["requestBody"]["content"]["application/json"]["schema"]
    assert request_schema == {"$ref": "#/components/schemas/ArxivDocumentImportRequest"}
    assert (
        operation["responses"]["413"]["content"]["application/json"]["schema"]
        == ERROR_RESPONSE_REF
    )

    schemas = openapi_schema["components"]["schemas"]
    arxiv_request = schemas["ArxivDocumentImportRequest"]
    assert arxiv_request["additionalProperties"] is False
    assert arxiv_request["required"] == ["arxiv_reference"]
    assert set(arxiv_request["properties"]) == {
        "arxiv_reference",
        "title",
        "extraction_config",
    }
    assert arxiv_request["properties"]["arxiv_reference"] == {
        "maxLength": 2048,
        "minLength": 1,
        "title": "Arxiv Reference",
        "type": "string",
    }
    assert any(
        candidate.get("$ref") == "#/components/schemas/ExtractionPipelineConfig"
        for candidate in arxiv_request["properties"]["extraction_config"]["anyOf"]
    )
    assert schemas["ExtractionPipelineConfig"]["additionalProperties"] is False


def test_openapi_ocr_settings_uses_preference_only_request_union(
    openapi_schema: dict,
) -> None:
    operation = _operation(openapi_schema, "/api/v1/settings/ocr", "put")
    request_schema = operation["requestBody"]["content"]["application/json"]["schema"]

    assert request_schema["discriminator"] == {
        "propertyName": "provider",
        "mapping": {
            "glmocr": "#/components/schemas/GlmOcrPreference",
            "mineru": "#/components/schemas/MineruOcrPreference",
        },
    }
    assert {
        candidate["$ref"].rsplit("/", 1)[-1] for candidate in request_schema["oneOf"]
    } == {"GlmOcrPreference", "MineruOcrPreference"}

    schemas = openapi_schema["components"]["schemas"]
    assert "OcrConfigFile" not in schemas
    assert schemas["GlmOcrPreference"]["additionalProperties"] is False
    assert set(schemas["GlmOcrPreference"]["properties"]) == {"provider"}
    assert schemas["MineruOcrPreference"]["additionalProperties"] is False
    assert set(schemas["MineruOcrPreference"]["properties"]) == {
        "provider",
        "mineru_executable",
    }
    assert set(schemas["MineruOcrPreference"]["required"]) == {
        "provider",
        "mineru_executable",
    }

    for method in ("get", "put"):
        response_schema = _operation(
            openapi_schema,
            "/api/v1/settings/ocr",
            method,
        )["responses"]["200"]["content"]["application/json"]["schema"]
        assert response_schema == {"$ref": "#/components/schemas/OcrSettingsStatus"}

    status_schema = schemas["OcrSettingsStatus"]
    assert set(status_schema["properties"]) == {
        "active",
        "configured",
        "restart_required",
    }
    assert set(status_schema["required"]) == {
        "active",
        "configured",
        "restart_required",
    }
    assert "MineruRuntimeStatus" not in schemas


def test_openapi_documents_binary_pdf_response(openapi_schema: dict) -> None:
    content = _operation(
        openapi_schema,
        "/api/v1/documents/{document_id}/pdf",
        "get",
    )["responses"]["200"]["content"]

    assert set(content) == {"application/pdf"}
    assert content["application/pdf"]["schema"] == {
        "type": "string",
        "format": "binary",
    }

    original_content = _operation(
        openapi_schema,
        "/api/v1/documents/{document_id}/pdf/original",
        "get",
    )["responses"]["200"]["content"]
    assert original_content == content


def test_openapi_chat_event_stream_response(openapi_schema: dict) -> None:
    content = _operation(
        openapi_schema,
        "/api/v1/chat/threads/{thread_id}/events",
        "get",
    )["responses"]["200"]["content"]
    assert set(content) == {"text/event-stream"}
    event_schema = content["text/event-stream"]["schema"]
    assert event_schema["discriminator"]["propertyName"] == "type"
    assert {
        candidate["$ref"].rsplit("/", 1)[-1] for candidate in event_schema["oneOf"]
    } == {
        "ChatThreadRunStatusEventRead",
        "ChatThreadRunStartedEventRead",
        "ChatThreadRunChunkEventRead",
        "ChatThreadMessagesChangedEventRead",
        "ChatThreadRunFailedEventRead",
        "ChatThreadRunCancelledEventRead",
        "ChatThreadRunIdleEventRead",
    }

    schemas = openapi_schema["components"]["schemas"]
    chunk = schemas["ChatThreadRunChunkEventRead"]["properties"]["chunk"]
    assert len(chunk["oneOf"]) >= 10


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
    mutable_context_fields = {"selections"}
    expected = {
        "ChatRunRequest": (
            runtime_fields
            | mutable_context_fields
            | {"message", "message_id", "workspaceState"},
            {"message", "message_id", "selections", "workspaceState"},
        ),
        "ChatRegenerateRequest": (
            runtime_fields | {"expected_assistant_message_id"},
            set(),
        ),
        "ChatEditRequest": (
            runtime_fields | mutable_context_fields | {"message", "workspaceState"},
            {"message", "workspaceState"},
        ),
        "ChatForkRequest": ({"workspaceState"}, {"workspaceState"}),
    }

    for schema_name, (properties, required) in expected.items():
        request_schema = openapi_schema["components"]["schemas"][schema_name]
        assert request_schema["additionalProperties"] is False
        assert set(request_schema["properties"]) == properties
        assert set(request_schema.get("required", [])) == required

    request_schemas_by_path = {
        "/api/v1/chat/threads/{thread_id}/runs": "ChatRunRequest",
        (
            "/api/v1/chat/threads/{thread_id}/messages/{human_message_id}/regenerate"
        ): "ChatRegenerateRequest",
        (
            "/api/v1/chat/threads/{thread_id}/messages/{human_message_id}/edit"
        ): "ChatEditRequest",
        (
            "/api/v1/chat/threads/{thread_id}/messages/{assistant_message_id}/fork"
        ): "ChatForkRequest",
    }
    for path, schema_name in request_schemas_by_path.items():
        request_schema = _operation(openapi_schema, path, "post")["requestBody"][
            "content"
        ]["application/json"]["schema"]
        assert request_schema == {"$ref": f"#/components/schemas/{schema_name}"}


def test_openapi_regeneration_target_has_optional_assistant_guard(
    openapi_schema: dict,
) -> None:
    target = openapi_schema["components"]["schemas"]["ChatRegenerateResponseTargetRead"]

    assert set(target["properties"]) == {
        "humanMessageId",
        "expectedAssistantMessageId",
    }
    assert target["required"] == ["humanMessageId"]

    status_schema = openapi_schema["components"]["schemas"][
        "ChatThreadRunStatusEventRead"
    ]
    regeneration = status_schema["properties"]["regeneration"]
    assert regeneration["discriminator"]["propertyName"] == "availability"
    assert {
        candidate["$ref"].rsplit("/", 1)[-1] for candidate in regeneration["oneOf"]
    } == {
        "ChatRegenerationEligibleRead",
        "ChatRegenerationIneligibleRead",
        "ChatRegenerationUnavailableRead",
    }


def test_openapi_chat_admission_contains_only_stable_identity(
    openapi_schema: dict,
) -> None:
    admission = openapi_schema["components"]["schemas"]["ChatRunAdmissionRead"]

    assert set(admission["properties"]) == {"threadId", "humanMessageId"}
    assert set(admission["required"]) == {"threadId", "humanMessageId"}


@pytest.mark.parametrize(
    ("schema_name", "field_name"),
    [
        ("DocumentChatAnchorCreate", "source_offsets"),
        ("DocumentChatAnchorRead", "source_offsets"),
        ("ActiveSelectionRequest", "source_offsets"),
    ],
)
def test_openapi_selection_source_offsets_use_typed_schema(
    openapi_schema: dict,
    schema_name: str,
    field_name: str,
) -> None:
    _assert_selection_offset_range(
        _schema_properties(openapi_schema, schema_name)[field_name]
    )


def test_openapi_chat_selection_nested_models_remain_transport_owned(
    openapi_schema: dict,
) -> None:
    components = openapi_schema["components"]["schemas"]
    selection_schema = components["ActiveSelectionRequest"]
    selection = _schema_properties(openapi_schema, "ActiveSelectionRequest")

    assert selection_schema["additionalProperties"] is False
    assert "document_title" not in selection

    selection_expansion = _schema_candidates(selection["selection_expansion"])
    assert {
        candidate.get("$ref", "").rsplit("/", 1)[-1]
        for candidate in selection_expansion
        if "$ref" in candidate
    } == {"ActiveSelectionExpansionRequest"}

    statement_arrays = [
        candidate
        for candidate in _schema_candidates(selection["statements"])
        if candidate.get("type") == "array"
    ]
    assert len(statement_arrays) == 1
    assert statement_arrays[0]["items"] == {
        "$ref": "#/components/schemas/SelectionStatementInput"
    }

    pages = _schema_properties(openapi_schema, "ActiveSelectionPageRequest")
    assert pages["rects"]["items"] == {
        "$ref": "#/components/schemas/ActiveSelectionRectRequest"
    }

    expansion = _schema_properties(
        openapi_schema,
        "ActiveSelectionExpansionRequest",
    )
    assert expansion["original_offsets"] == {
        "$ref": "#/components/schemas/SelectionOffsetRange"
    }
    assert expansion["expanded_offsets"] == {
        "$ref": "#/components/schemas/SelectionOffsetRange"
    }

    assert "ChatSelectionExpansionSnapshot" not in components
    assert "ChatSelectionOffsetSnapshot" not in components
    assert "ChatSelectionStatementSnapshot" not in components


def test_openapi_statement_labels_use_exact_typed_transport_schema(
    openapi_schema: dict,
) -> None:
    components = openapi_schema["components"]["schemas"]
    expected_label_ref = {"$ref": "#/components/schemas/SelectionStatementLabelInput"}

    for statement_schema_name in (
        "SelectionStatementContext",
        "SelectionStatementInput",
    ):
        statement = components[statement_schema_name]
        assert statement["properties"]["labels"]["items"] == expected_label_ref

    label = components["SelectionStatementLabelInput"]
    assert label["type"] == "object"
    assert label["additionalProperties"] is False
    assert set(label["required"]) == {"kind", "type", "label"}
    assert label["properties"] == {
        "kind": {"type": "string", "title": "Kind"},
        "type": {"type": "string", "title": "Type"},
        "label": {"type": "string", "title": "Label"},
    }


@pytest.mark.parametrize(
    "field_name",
    [
        "labels",
        "references",
        "used_by",
        "reference_names",
        "used_by_names",
        "matched_parts",
        "markdown_location",
        "proof_markdown_location",
    ],
)
def test_openapi_statement_collections_and_locations_are_optional_but_not_nullable(
    openapi_schema: dict,
    field_name: str,
) -> None:
    statement_schema = openapi_schema["components"]["schemas"][
        "SelectionStatementInput"
    ]
    field_schema = statement_schema["properties"][field_name]

    assert field_name not in statement_schema["required"]
    assert not any(
        candidate.get("type") == "null"
        for candidate in _schema_candidates(field_schema)
    )


def test_openapi_preserves_nullable_statement_and_location_scalars(
    openapi_schema: dict,
) -> None:
    statement = openapi_schema["components"]["schemas"]["SelectionStatementInput"]
    for field_name in ("statement_type", "author_label", "system_number", "coverage"):
        assert any(
            candidate.get("type") == "null"
            for candidate in _schema_candidates(statement["properties"][field_name])
        )

    location = openapi_schema["components"]["schemas"]["SelectionMarkdownLocationInput"]
    assert set(location["required"]) == {
        "start_line",
        "end_line",
        "start_offset",
        "end_offset",
    }
    for field_schema in location["properties"].values():
        assert any(
            candidate.get("type") == "null"
            for candidate in _schema_candidates(field_schema)
        )


@pytest.mark.parametrize(
    "schema_name",
    [
        "SelectionStatementContext",
        "DocumentStatementCatalogItem",
        "DocumentStatementDetailRead",
    ],
)
def test_openapi_statement_outputs_require_non_nullable_system_identity(
    openapi_schema: dict,
    schema_name: str,
) -> None:
    statement = openapi_schema["components"]["schemas"][schema_name]

    for field_name in ("statement_type", "system_number"):
        assert field_name in statement["required"]
        assert not any(
            candidate.get("type") == "null"
            for candidate in _schema_candidates(statement["properties"][field_name])
        )

    assert "author_label" not in statement["required"]
    assert any(
        candidate.get("type") == "null"
        for candidate in _schema_candidates(statement["properties"]["author_label"])
    )


@pytest.mark.parametrize(
    ("schema_name", "field_name"),
    [
        ("DocumentChatAnchorCreate", "sentence_indices"),
        ("DocumentChatAnchorRead", "sentence_indices"),
        ("ActiveSelectionRequest", "sentence_indices"),
    ],
)
def test_openapi_selection_sentence_indices_are_non_negative_integers(
    openapi_schema: dict,
    schema_name: str,
    field_name: str,
) -> None:
    _assert_non_negative_sentence_indices(
        _schema_properties(openapi_schema, schema_name)[field_name]
    )


def test_openapi_chat_anchor_exposes_nullable_selection_index(
    openapi_schema: dict,
) -> None:
    anchor_schema = openapi_schema["components"]["schemas"]["DocumentChatAnchorRead"]
    selection_index = anchor_schema["properties"]["selection_index"]

    assert selection_index["anyOf"] == [
        {"minimum": 0.0, "type": "integer"},
        {"type": "null"},
    ]
    assert "selection_index" in anchor_schema["required"]


def test_openapi_chat_message_metadata_remains_extensible(openapi_schema: dict) -> None:
    metadata_json = _schema_properties(openapi_schema, "ChatMessageRead")[
        "metadata_json"
    ]

    object_schema = metadata_json["anyOf"][0]
    assert object_schema == {"additionalProperties": True, "type": "object"}


def test_openapi_chat_thread_workspace_state_uses_camel_case_aliases(
    openapi_schema: dict,
) -> None:
    thread_properties = _schema_properties(openapi_schema, "ChatThreadRead")
    request_properties = _schema_properties(
        openapi_schema,
        "ChatThreadWorkspaceStateUpdate",
    )
    request_schema = openapi_schema["components"]["schemas"][
        "ChatThreadWorkspaceStateUpdate"
    ]
    response_properties = _schema_properties(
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


def test_openapi_declares_shared_error_response_schema(openapi_schema: dict) -> None:
    assert "ErrorResponse" in openapi_schema["components"]["schemas"]

    for method, path, operation in _operations(openapi_schema):
        responses = operation["responses"]
        allowed_omissions = set(
            ERROR_RESPONSE_OMISSION_EXCEPTIONS.get((method, path), {})
        )
        missing = SHARED_ERROR_STATUS_CODES - responses.keys() - allowed_omissions
        assert missing == set(), (method, path, missing)

        for status_code in sorted(SHARED_ERROR_STATUS_CODES & responses.keys()):
            content = responses[status_code]["content"]["application/json"]
            assert content["schema"] == ERROR_RESPONSE_REF, (method, path, status_code)
