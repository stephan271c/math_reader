from __future__ import annotations


def _operation(schema: dict, path: str, method: str) -> dict:
    return schema["paths"][path][method]


def test_openapi_uses_stable_operation_ids(app) -> None:
    schema = app.openapi()

    expected = {
        ("post", "/api/v1/projects"): "createProject",
        ("get", "/api/v1/projects"): "listProjects",
        ("get", "/api/v1/projects/{project_id}"): "getProject",
        ("patch", "/api/v1/projects/{project_id}"): "updateProject",
        ("get", "/api/v1/projects/{project_id}/documents"): "listProjectDocuments",
        (
            "post",
            "/api/v1/projects/{project_id}/documents/upload",
        ): "uploadProjectDocument",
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
        ("get", "/api/v1/projects/{project_id}/chat/threads"): "listProjectChatThreads",
        (
            "post",
            "/api/v1/projects/{project_id}/chat/threads",
        ): "createProjectChatThread",
        (
            "delete",
            "/api/v1/projects/{project_id}/chat/threads/{thread_id}",
        ): "deleteProjectChatThread",
        ("get", "/api/v1/chat/threads/{thread_id}"): "getChatThread",
        ("patch", "/api/v1/chat/threads/{thread_id}"): "updateChatThread",
        ("get", "/api/v1/chat/threads/{thread_id}/messages"): "listChatThreadMessages",
        ("post", "/api/v1/chat/threads/{thread_id}/runs/stream"): "streamChatRun",
        (
            "post",
            "/api/v1/chat/threads/{thread_id}/messages/{assistant_message_id}/rerun/stream",
        ): "rerunChatMessageStream",
        (
            "post",
            "/api/v1/chat/threads/{thread_id}/messages/{human_message_id}/edit/stream",
        ): "editChatMessageStream",
        ("get", "/api/v1/observability/events"): "listObservabilityEvents",
        (
            "get",
            "/api/v1/observability/usage-summary",
        ): "getObservabilityUsageSummary",
    }

    for (method, path), operation_id in expected.items():
        assert _operation(schema, path, method)["operationId"] == operation_id


def test_openapi_documents_binary_pdf_response(app) -> None:
    schema = app.openapi()
    content = _operation(
        schema,
        "/api/v1/documents/{document_id}/pdf",
        "get",
    )["responses"]["200"]["content"]

    assert set(content) == {"application/pdf"}
    assert content["application/pdf"]["schema"] == {
        "type": "string",
        "format": "binary",
    }

    original_content = _operation(
        schema,
        "/api/v1/documents/{document_id}/pdf/original",
        "get",
    )["responses"]["200"]["content"]
    assert original_content == content


def test_openapi_documents_chat_stream_responses(app) -> None:
    schema = app.openapi()
    paths = [
        "/api/v1/chat/threads/{thread_id}/runs/stream",
        "/api/v1/chat/threads/{thread_id}/messages/{assistant_message_id}/rerun/stream",
        "/api/v1/chat/threads/{thread_id}/messages/{human_message_id}/edit/stream",
    ]

    for path in paths:
        content = _operation(schema, path, "post")["responses"]["200"]["content"]
        assert set(content) == {"text/event-stream"}
        assert content["text/event-stream"]["schema"] == {"type": "string"}


def _references_selection_offset_range(schema_fragment: dict) -> bool:
    candidates = schema_fragment.get("anyOf", [schema_fragment])
    return any(
        isinstance(candidate, dict)
        and "SelectionOffsetRange" in str(candidate.get("$ref", ""))
        for candidate in candidates
    )


def test_openapi_chat_anchor_source_offsets_use_typed_schema(app) -> None:
    schema = app.openapi()

    for schema_name in ("DocumentChatAnchorCreate", "DocumentChatAnchorRead"):
        source_offsets = schema["components"]["schemas"][schema_name]["properties"][
            "source_offsets"
        ]
        assert _references_selection_offset_range(source_offsets)
        assert not any(
            candidate.get("additionalProperties") is True
            for candidate in source_offsets.get("anyOf", [source_offsets])
            if isinstance(candidate, dict)
        )


def test_openapi_active_selection_exposes_resolved_selection_fields(app) -> None:
    schema = app.openapi()
    properties = schema["components"]["schemas"]["ActiveSelectionRequest"]["properties"]

    assert _references_selection_offset_range(properties["source_offsets"])
    sentence_indices = properties["sentence_indices"]["anyOf"][0]
    assert sentence_indices["type"] == "array"
    assert sentence_indices["items"]["type"] == "integer"
    assert sentence_indices["items"]["minimum"] == 0


def test_openapi_document_chat_anchor_sentence_indices_are_non_negative_integers(
    app,
) -> None:
    schema = app.openapi()

    for schema_name in ("DocumentChatAnchorCreate", "DocumentChatAnchorRead"):
        properties = schema["components"]["schemas"][schema_name]["properties"]
        sentence_indices = properties["sentence_indices"]["anyOf"][0]
        assert sentence_indices["type"] == "array"
        assert sentence_indices["items"]["type"] == "integer"
        assert sentence_indices["items"]["minimum"] == 0


def test_openapi_chat_message_metadata_remains_extensible(app) -> None:
    schema = app.openapi()
    metadata_json = schema["components"]["schemas"]["ChatMessageRead"]["properties"][
        "metadata_json"
    ]

    object_schema = metadata_json["anyOf"][0]
    assert object_schema == {"additionalProperties": True, "type": "object"}


def test_openapi_declares_shared_error_response_schema(app) -> None:
    schema = app.openapi()

    assert "ErrorResponse" in schema["components"]["schemas"]
    responses = _operation(schema, "/api/v1/projects/{project_id}", "get")["responses"]
    for status_code in ("404", "409", "415", "422", "500", "503"):
        content = responses[status_code]["content"]["application/json"]
        assert content["schema"] == {"$ref": "#/components/schemas/ErrorResponse"}

    annotated_pdf_responses = _operation(
        schema,
        "/api/v1/documents/{document_id}/pdf/annotated",
        "put",
    )["responses"]
    content = annotated_pdf_responses["415"]["content"]["application/json"]
    assert content["schema"] == {"$ref": "#/components/schemas/ErrorResponse"}
