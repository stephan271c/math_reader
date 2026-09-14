from __future__ import annotations

from tests.app.openapi_contract_support import (
    ERROR_RESPONSE_OMISSION_EXCEPTIONS,
    ERROR_RESPONSE_REF,
    SHARED_ERROR_STATUS_CODES,
    iter_operations,
)


def test_openapi_uses_stable_operation_ids(openapi_schema: dict) -> None:
    expected = {
        ("get", "/health"): "health",
        ("post", "/api/v1/projects"): "createProject",
        ("get", "/api/v1/projects"): "listProjects",
        ("patch", "/api/v1/projects/{project_id}"): "updateProject",
        ("delete", "/api/v1/projects/{project_id}"): "deleteProject",
        ("get", "/api/v1/projects/{project_id}/documents"): "listProjectDocuments",
        ("get", "/api/v1/projects/{project_id}/artifacts"): "listProjectArtifacts",
        (
            "get",
            "/api/v1/projects/{project_id}/artifacts/{artifact_id}",
        ): "getProjectArtifact",
        (
            "patch",
            "/api/v1/projects/{project_id}/artifacts/{artifact_id}",
        ): "updateProjectArtifact",
        (
            "delete",
            "/api/v1/projects/{project_id}/artifacts/{artifact_id}",
        ): "deleteProjectArtifact",
        (
            "get",
            "/api/v1/projects/{project_id}/documents/search",
        ): "searchProjectDocuments",
        (
            "delete",
            "/api/v1/projects/{project_id}/documents/{document_id}",
        ): "removeProjectDocument",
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
            "/api/v1/projects/{project_id}/documents/status",
        ): "getProjectDocumentStatuses",
        (
            "post",
            "/api/v1/projects/{project_id}/documents/summaries",
        ): "getProjectDocumentSummaries",
        ("get", "/api/v1/documents/{document_id}/pdf"): "getDocumentPdf",
        (
            "get",
            "/api/v1/documents/{document_id}/annotations",
        ): "getDocumentAnnotations",
        (
            "put",
            "/api/v1/documents/{document_id}/annotations",
        ): "saveDocumentAnnotations",
        ("post", "/api/v1/documents/{document_id}/ocr/retry"): "retryDocumentOcr",
        (
            "post",
            "/api/v1/documents/{document_id}/metadata/retry",
        ): "retryDocumentMetadataExtraction",
        (
            "post",
            "/api/v1/documents/{document_id}/selection/resolve",
        ): "resolveDocumentSelection",
        (
            "get",
            "/api/v1/documents/{document_id}/chat-anchors",
        ): "listDocumentChatAnchors",
        (
            "get",
            "/api/v1/documents/{document_id}/chat-threads/{thread_id}/selection-highlights",
        ): "listDocumentChatThreadSelectionHighlights",
        (
            "post",
            "/api/v1/documents/{document_id}/statements/resume",
        ): "resumeDocumentStatements",
        (
            "get",
            "/api/v1/documents/{document_id}/statements/{statement_index}/citation-target",
        ): "getDocumentStatementCitationTarget",
        ("post", "/api/v1/documents/{document_id}/rag/retry"): "retryDocumentRag",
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
        ("post", "/api/v1/chat/threads/{thread_id}/stream"): "streamChatResponse",
        (
            "get",
            "/api/v1/chat/threads/{thread_id}/streams/{stream_id}",
        ): "resumeChatResponseStream",
        (
            "delete",
            "/api/v1/chat/threads/{thread_id}/active-stream",
        ): "stopActiveChatResponseStream",
        (
            "post",
            "/api/v1/chat/threads/{thread_id}/messages/{assistant_message_id}/fork",
        ): "forkChatThreadAtMessage",
        (
            "get",
            "/api/v1/chat/threads/{thread_id}/observation",
        ): "observeChatThread",
        ("get", "/api/v1/chat/search/threads"): "searchChatThreads",
        (
            "get",
            "/api/v1/chat/threads/{thread_id}/context",
        ): "getChatThreadContext",
        ("get", "/api/v1/settings/extraction"): "getExtractionSettings",
        ("get", "/api/v1/settings/ocr"): "getOcrSettings",
        ("put", "/api/v1/settings/ocr"): "updateOcrSettings",
        (
            "get",
            "/api/v1/settings/vector-embeddings",
        ): "getVectorEmbeddingSettings",
        (
            "put",
            "/api/v1/settings/vector-embeddings",
        ): "updateVectorEmbeddingSettings",
        (
            "get",
            "/api/v1/settings/external-sources",
        ): "listExternalSourceSettings",
        (
            "put",
            "/api/v1/settings/external-sources/{source}",
        ): "updateExternalSourceSetting",
        ("get", "/api/v1/llm/providers"): "listLlmProviders",
        (
            "get",
            "/api/v1/llm/providers/{provider_slug}/connection",
        ): "getLlmProviderConnection",
        (
            "put",
            "/api/v1/llm/providers/{provider_slug}/connection",
        ): "putLlmProviderConnection",
        (
            "patch",
            "/api/v1/llm/providers/{provider_slug}/connection",
        ): "updateLlmProviderConnection",
        (
            "delete",
            "/api/v1/llm/providers/{provider_slug}/connection",
        ): "deleteLlmProviderConnection",
        (
            "get",
            "/api/v1/llm/providers/{provider_slug}/models",
        ): "listLlmModels",
        (
            "post",
            "/api/v1/llm/providers/{provider_slug}/models",
        ): "createManualLlmModel",
        (
            "patch",
            "/api/v1/llm/providers/{provider_slug}/models/{remote_model_id}",
        ): "updateManualLlmModel",
        (
            "delete",
            "/api/v1/llm/providers/{provider_slug}/models/{remote_model_id}",
        ): "deleteManualLlmModel",
        (
            "put",
            "/api/v1/llm/providers/{provider_slug}/models/{remote_model_id}/enable",
        ): "enableLlmModel",
        (
            "delete",
            "/api/v1/llm/providers/{provider_slug}/models/{remote_model_id}/enable",
        ): "disableLlmModel",
        (
            "get",
            "/api/v1/llm/providers/{provider_slug}/model-context/{remote_model_id}",
        ): "getLlmModelContext",
        (
            "patch",
            "/api/v1/llm/providers/{provider_slug}/model-context/{remote_model_id}",
        ): "updateLlmModelContext",
        (
            "post",
            "/api/v1/llm/providers/{provider_slug}/models/refresh",
        ): "refreshLlmModels",
        ("get", "/api/v1/llm/route-options"): "listLlmRouteOptions",
        ("get", "/api/v1/llm/task-selections"): "listLlmTaskSelections",
        (
            "put",
            "/api/v1/llm/task-selections/{task_kind}",
        ): "updateLlmTaskSelection",
        (
            "delete",
            "/api/v1/llm/task-selections/{task_kind}",
        ): "deleteLlmTaskSelection",
    }

    actual = {
        (method, path): operation["operationId"]
        for method, path, operation in iter_operations(openapi_schema)
    }

    assert actual == expected
    assert len(actual) == 65


def test_openapi_discriminators_reference_their_declared_union_members(
    openapi_schema: dict,
) -> None:
    discriminated_unions: list[dict] = []

    def visit(value: object) -> None:
        if isinstance(value, dict):
            if "discriminator" in value:
                discriminated_unions.append(value)
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(openapi_schema)

    assert discriminated_unions
    for union in discriminated_unions:
        discriminator = union["discriminator"]
        assert isinstance(discriminator.get("propertyName"), str)
        mapping = discriminator.get("mapping")
        assert isinstance(mapping, dict) and mapping
        member_refs = {
            member["$ref"]
            for member in union.get("oneOf", [])
            if isinstance(member, dict) and "$ref" in member
        }
        assert set(mapping.values()) == member_refs


def test_openapi_declares_shared_error_response_schema(openapi_schema: dict) -> None:
    assert "ErrorResponse" in openapi_schema["components"]["schemas"]

    for method, path, operation in iter_operations(openapi_schema):
        responses = operation["responses"]
        allowed_omissions = set(
            ERROR_RESPONSE_OMISSION_EXCEPTIONS.get((method, path), {})
        )
        missing = SHARED_ERROR_STATUS_CODES - responses.keys() - allowed_omissions
        assert missing == set(), (method, path, missing)

        for status_code in sorted(SHARED_ERROR_STATUS_CODES & responses.keys()):
            content = responses[status_code]["content"]["application/json"]
            assert content["schema"] == ERROR_RESPONSE_REF, (method, path, status_code)
