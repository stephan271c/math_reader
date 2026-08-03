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


def test_openapi_chat_selection_nested_models_remain_transport_owned(
    openapi_schema: dict,
) -> None:
    components = openapi_schema["components"]["schemas"]
    selection_schema = components["ActiveSelectionRequest"]
    selection = schema_properties(openapi_schema, "ActiveSelectionRequest")

    assert selection_schema["additionalProperties"] is False
    assert "document_title" not in selection

    selection_expansion = schema_candidates(selection["selection_expansion"])
    assert {
        candidate.get("$ref", "").rsplit("/", 1)[-1]
        for candidate in selection_expansion
        if "$ref" in candidate
    } == {"ActiveSelectionExpansionRequest"}

    statement_arrays = [
        candidate
        for candidate in schema_candidates(selection["statements"])
        if candidate.get("type") == "array"
    ]
    assert len(statement_arrays) == 1
    assert statement_arrays[0]["items"] == {
        "$ref": "#/components/schemas/SelectionStatementInput"
    }

    pages = schema_properties(openapi_schema, "ActiveSelectionPageRequest")
    assert pages["rects"]["items"] == {
        "$ref": "#/components/schemas/ActiveSelectionRectRequest"
    }

    expansion = schema_properties(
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
        candidate.get("type") == "null" for candidate in schema_candidates(field_schema)
    )


def test_openapi_preserves_nullable_statement_and_location_scalars(
    openapi_schema: dict,
) -> None:
    statement = openapi_schema["components"]["schemas"]["SelectionStatementInput"]
    for field_name in ("statement_type", "author_label", "system_number", "coverage"):
        assert any(
            candidate.get("type") == "null"
            for candidate in schema_candidates(statement["properties"][field_name])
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
            for candidate in schema_candidates(field_schema)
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
