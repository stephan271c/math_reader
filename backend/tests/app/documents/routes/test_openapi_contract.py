from __future__ import annotations

import pytest

from app.documents.schemas import CHAT_ANCHOR_OVERLAY_PAGE_INDEX_MAX
from tests.app.openapi_contract_support import (
    assert_non_negative_sentence_indices,
    assert_selection_offset_range,
    get_operation,
    schema_properties,
)


def test_openapi_documents_binary_pdf_response(openapi_schema: dict) -> None:
    content = get_operation(
        openapi_schema,
        "/api/v1/documents/{document_id}/pdf",
        "get",
    )["responses"]["200"]["content"]

    assert set(content) == {"application/pdf"}
    assert content["application/pdf"]["schema"] == {
        "type": "string",
        "format": "binary",
    }

    assert "/api/v1/documents/{document_id}/pdf/original" not in openapi_schema["paths"]
    assert (
        "/api/v1/documents/{document_id}/pdf/annotated" not in openapi_schema["paths"]
    )


def test_openapi_annotation_save_advertises_etag_and_payload_limit_error(
    openapi_schema: dict,
) -> None:
    responses = get_operation(
        openapi_schema,
        "/api/v1/documents/{document_id}/annotations",
        "put",
    )["responses"]

    assert responses["204"]["headers"]["ETag"]["schema"] == {"type": "string"}
    assert responses["413"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/ErrorResponse"
    }

    transfer_item = openapi_schema["components"]["schemas"][
        "DocumentAnnotationTransferItem"
    ]
    assert transfer_item["properties"]["annotation"] == {
        "additionalProperties": True,
        "title": "Annotation",
        "type": "object",
    }
    assert transfer_item["properties"]["appearance"]["anyOf"] == [
        {"$ref": "#/components/schemas/DocumentAnnotationAppearance"},
        {"type": "null"},
    ]


def test_openapi_statement_resume_has_no_force_query(openapi_schema: dict) -> None:
    operation = get_operation(
        openapi_schema,
        "/api/v1/documents/{document_id}/statements/resume",
        "post",
    )

    assert [parameter["name"] for parameter in operation["parameters"]] == [
        "document_id"
    ]


def test_openapi_project_document_contracts_are_bounded_and_compact(
    openapi_schema: dict,
) -> None:
    components = openapi_schema["components"]["schemas"]
    summary = components["ProjectDocumentSummaryRead"]
    status = components["ProjectDocumentStatusRead"]
    progress = components["ProjectDocumentProcessingProgress"]
    page = components["ProjectDocumentSummaryPageRead"]

    assert set(summary["properties"]) == {
        "id",
        "title",
        "status",
        "processing_progress",
        "rag_indexing_state",
        "statement_extraction_active",
    }
    assert set(status["properties"]) == {
        "id",
        "status",
        "processing_progress",
        "rag_indexing_state",
        "statement_extraction_active",
    }
    assert set(progress["properties"]) == {
        "phase",
        "completed",
        "total",
        "unit",
    }
    assert set(page["properties"]) == {"items", "next_cursor"}
    assert page["properties"]["items"]["maxItems"] == 100

    list_operation = get_operation(
        openapi_schema,
        "/api/v1/projects/{project_id}/documents",
        "get",
    )
    parameters = {
        parameter["name"]: parameter for parameter in list_operation["parameters"]
    }
    assert parameters["limit"]["schema"] == {
        "type": "integer",
        "maximum": 100,
        "minimum": 1,
        "default": 50,
        "title": "Limit",
    }
    for request_name in (
        "ProjectDocumentStatusRequest",
        "ProjectDocumentSummaryRequest",
    ):
        request = components[request_name]
        assert request["additionalProperties"] is False
        assert request["properties"]["document_ids"]["maxItems"] == 100


def test_openapi_upload_uses_closed_file_only_title_contract(
    openapi_schema: dict,
) -> None:
    operation = get_operation(
        openapi_schema,
        "/api/v1/projects/{project_id}/documents/upload",
        "post",
    )
    request_schema = operation["requestBody"]["content"]["multipart/form-data"][
        "schema"
    ]

    assert request_schema == {
        "$ref": "#/components/schemas/ProjectDocumentUploadRequest"
    }
    upload = openapi_schema["components"]["schemas"]["ProjectDocumentUploadRequest"]
    assert upload["additionalProperties"] is False
    assert upload["required"] == ["file"]
    assert "title" not in upload["properties"]


@pytest.mark.parametrize(
    "path",
    [
        "/api/v1/documents/{document_id}/ocr/retry",
        "/api/v1/documents/{document_id}/statements/resume",
        "/api/v1/documents/{document_id}/rag/retry",
    ],
)
def test_openapi_processing_commands_are_empty_202(
    openapi_schema: dict,
    path: str,
) -> None:
    responses = get_operation(openapi_schema, path, "post")["responses"]
    assert "200" not in responses
    assert "content" not in responses["202"]


@pytest.mark.parametrize(
    ("schema_name", "field_name"),
    [
        ("ActiveSelectionRequest", "source_offsets"),
    ],
)
def test_openapi_selection_source_offsets_use_typed_schema(
    openapi_schema: dict,
    schema_name: str,
    field_name: str,
) -> None:
    assert_selection_offset_range(
        schema_properties(openapi_schema, schema_name)[field_name]
    )


def test_openapi_selection_contracts_expose_only_compact_resolved_fields(
    openapi_schema: dict,
) -> None:
    components = openapi_schema["components"]["schemas"]
    expected_fields = {
        "document_id",
        "pages",
        "text",
        "source_offsets",
        "sentence_indices",
    }
    chat_selection = components["ActiveSelectionRequest"]
    resolved_selection = components["ResolvedSelectionResponse"]

    assert chat_selection["additionalProperties"] is False
    assert set(chat_selection["properties"]) == expected_fields
    assert set(resolved_selection["properties"]) == expected_fields
    assert set(resolved_selection["required"]) == expected_fields

    pages = schema_properties(openapi_schema, "ActiveSelectionPageRequest")
    assert pages["rects"]["items"] == {
        "$ref": "#/components/schemas/ActiveSelectionRectRequest"
    }

    resolved_pages = schema_properties(openapi_schema, "ResolvedSelectionPageRead")
    assert resolved_pages["rects"]["minItems"] == 1
    assert resolved_pages["rects"]["items"] == {
        "$ref": "#/components/schemas/StrictSelectionRect"
    }


def test_openapi_statement_citation_target_is_compact_and_discriminated(
    openapi_schema: dict,
) -> None:
    components = openapi_schema["components"]["schemas"]
    statement = components["DocumentStatementCitationTargetRead"]

    assert set(statement["properties"]) == {
        "document_id",
        "statement_index",
        "name",
        "target",
    }
    assert set(statement["required"]) == set(statement["properties"])
    assert {
        "DocumentStatementCatalogItem",
        "DocumentStatementDetailRead",
        "DocumentStatementNameIdentifier",
    }.isdisjoint(components)

    target_union = next(
        candidate
        for candidate in statement["properties"]["target"]["anyOf"]
        if "oneOf" in candidate
    )
    assert target_union["discriminator"] == {
        "propertyName": "kind",
        "mapping": {
            "lines": "#/components/schemas/DocumentStatementLinesCitationTarget",
            "pdf": "#/components/schemas/DocumentStatementPdfCitationTarget",
        },
    }
    assert target_union["oneOf"] == [
        {"$ref": "#/components/schemas/DocumentStatementLinesCitationTarget"},
        {"$ref": "#/components/schemas/DocumentStatementPdfCitationTarget"},
    ]

    lines = components["DocumentStatementLinesCitationTarget"]
    pdf = components["DocumentStatementPdfCitationTarget"]
    assert set(lines["properties"]) == {"kind", "regions"}
    assert lines["properties"]["regions"]["minItems"] == 1
    assert lines["properties"]["regions"]["maxItems"] == 64
    assert set(pdf["properties"]) == {"kind", "pageIndices", "regions"}
    assert pdf["properties"]["pageIndices"]["maxItems"] == 64
    assert pdf["properties"]["regions"]["maxItems"] == 64


@pytest.mark.parametrize(
    ("schema_name", "field_name"),
    [
        ("ActiveSelectionRequest", "sentence_indices"),
    ],
)
def test_openapi_selection_sentence_indices_are_non_negative_integers(
    openapi_schema: dict,
    schema_name: str,
    field_name: str,
) -> None:
    assert_non_negative_sentence_indices(
        schema_properties(openapi_schema, schema_name)[field_name]
    )


def test_openapi_chat_anchor_overlay_is_bounded_compact_and_read_only(
    openapi_schema: dict,
) -> None:
    components = openapi_schema["components"]["schemas"]
    anchor = components["ChatAnchorOverlayRead"]
    target = components["ChatAnchorOverlayTargetRead"]
    page = components["ChatAnchorOverlayPageRead"]
    assert anchor["additionalProperties"] is False
    assert target["additionalProperties"] is False
    assert page["additionalProperties"] is False
    assert set(anchor["properties"]) == {"id", "thread_id", "preview", "pages"}
    assert set(target["properties"]) == {"page_index", "rect"}
    assert anchor["properties"]["preview"]["maxLength"] == 80
    assert anchor["properties"]["pages"]["minItems"] == 1
    assert anchor["properties"]["pages"]["maxItems"] == 1
    assert page["properties"]["items"]["maxItems"] == 100
    assert {
        "DocumentChatAnchorCreate",
        "DocumentChatAnchorPageCreate",
        "DocumentChatAnchorRead",
        "SelectionPageRead",
    }.isdisjoint(components)

    path = openapi_schema["paths"]["/api/v1/documents/{document_id}/chat-anchors"]
    assert set(path) == {"get"}
    parameters = {
        parameter["name"]: parameter for parameter in path["get"]["parameters"]
    }
    assert {"document_id", "page_start", "page_end", "cursor"} == set(parameters)
    for name in ("page_start", "page_end"):
        assert parameters[name]["required"] is True
        assert parameters[name]["schema"]["minimum"] == 0
        assert (
            parameters[name]["schema"]["maximum"] == CHAT_ANCHOR_OVERLAY_PAGE_INDEX_MAX
        )
    assert (
        "/api/v1/documents/{document_id}/chat-anchors/{anchor_id}"
        not in openapi_schema["paths"]
    )

    highlight = components["ThreadSelectionHighlightRead"]
    highlight_page = components["ThreadSelectionHighlightPageRead"]
    assert highlight["additionalProperties"] is False
    assert highlight_page["additionalProperties"] is False
    assert set(highlight["properties"]) == {"page_index", "rect"}
    assert highlight_page["properties"]["items"]["maxItems"] == 100
    highlight_path = openapi_schema["paths"][
        "/api/v1/documents/{document_id}/chat-threads/{thread_id}/selection-highlights"
    ]
    assert set(highlight_path) == {"get"}
    assert {parameter["name"] for parameter in highlight_path["get"]["parameters"]} == {
        "document_id",
        "thread_id",
        "page_start",
        "page_end",
        "cursor",
    }
