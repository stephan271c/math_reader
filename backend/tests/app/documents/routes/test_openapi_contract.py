from __future__ import annotations

import pytest

from tests.app.openapi_contract_support import (
    assert_non_negative_sentence_indices,
    assert_selection_offset_range,
    get_operation,
    schema_candidates,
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

    original_content = get_operation(
        openapi_schema,
        "/api/v1/documents/{document_id}/pdf/original",
        "get",
    )["responses"]["200"]["content"]
    assert original_content == content


def test_openapi_statement_resume_has_no_force_query(openapi_schema: dict) -> None:
    operation = get_operation(
        openapi_schema,
        "/api/v1/documents/{document_id}/statements/resume",
        "post",
    )

    assert [parameter["name"] for parameter in operation["parameters"]] == [
        "document_id"
    ]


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


@pytest.mark.parametrize(
    "schema_name",
    [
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
            for candidate in schema_candidates(statement["properties"][field_name])
        )

    assert "author_label" not in statement["required"]
    assert any(
        candidate.get("type") == "null"
        for candidate in schema_candidates(statement["properties"]["author_label"])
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
    assert_non_negative_sentence_indices(
        schema_properties(openapi_schema, schema_name)[field_name]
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
