from __future__ import annotations

from tests.app.openapi_contract_support import (
    ERROR_RESPONSE_REF,
    get_operation,
)


def test_openapi_arxiv_import_uses_strict_shared_extraction_contract(
    openapi_schema: dict,
) -> None:
    operation = get_operation(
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
    assert arxiv_request["required"] == ["arxiv_identifier"]
    assert set(arxiv_request["properties"]) == {
        "arxiv_identifier",
        "extraction_config",
    }
    assert arxiv_request["properties"]["arxiv_identifier"] == {
        "maxLength": 2048,
        "minLength": 1,
        "description": (
            "A bare arXiv ID, an arXiv:-prefixed ID, or a recognized arXiv URL; "
            "serialized as the normalized ID."
        ),
        "title": "Arxiv Identifier",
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
    operation = get_operation(openapi_schema, "/api/v1/settings/ocr", "put")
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
    assert "ApplicationPreferencesFile" not in schemas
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
        response_schema = get_operation(
            openapi_schema,
            "/api/v1/settings/ocr",
            method,
        )["responses"]["200"]["content"]["application/json"]["schema"]
        assert response_schema == {"$ref": "#/components/schemas/OcrSettingsStatus"}

    status_schema = schemas["OcrSettingsStatus"]
    assert set(status_schema["properties"]) == {
        "active",
        "configured",
    }
    assert set(status_schema["required"]) == {
        "active",
        "configured",
    }
    assert "MineruRuntimeStatus" not in schemas
