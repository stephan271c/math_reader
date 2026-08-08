from __future__ import annotations

from collections.abc import Iterator

HTTP_METHODS = {"delete", "get", "patch", "post", "put"}
ERROR_RESPONSE_REF = {"$ref": "#/components/schemas/ErrorResponse"}
SHARED_ERROR_STATUS_CODES = {"400", "404", "409", "415", "422", "500", "503"}
ERROR_RESPONSE_OMISSION_EXCEPTIONS: dict[tuple[str, str], dict[str, str]] = {
    (
        "get",
        "/health",
    ): {
        status_code: "The shallow infrastructure liveness probe has no API error envelope."
        for status_code in SHARED_ERROR_STATUS_CODES
    },
}


def get_operation(schema: dict, path: str, method: str) -> dict:
    return schema["paths"][path][method]


def schema_properties(schema: dict, schema_name: str) -> dict:
    return schema["components"]["schemas"][schema_name]["properties"]


def schema_candidates(schema_fragment: dict) -> list[dict]:
    candidates = schema_fragment.get("anyOf", [schema_fragment])
    return [candidate for candidate in candidates if isinstance(candidate, dict)]


def assert_selection_offset_range(schema_fragment: dict) -> None:
    candidates = schema_candidates(schema_fragment)
    assert any(
        "SelectionOffsetRange" in str(candidate.get("$ref", ""))
        for candidate in candidates
    )
    assert not any(
        candidate.get("additionalProperties") is True for candidate in candidates
    )


def assert_non_negative_sentence_indices(schema_fragment: dict) -> None:
    array_candidates = [
        candidate
        for candidate in schema_candidates(schema_fragment)
        if candidate.get("type") == "array"
    ]
    assert len(array_candidates) == 1
    sentence_indices = array_candidates[0]
    assert sentence_indices["items"]["type"] == "integer"
    assert sentence_indices["items"]["minimum"] == 0


def iter_operations(schema: dict) -> Iterator[tuple[str, str, dict]]:
    for path, path_item in schema["paths"].items():
        for method, endpoint in path_item.items():
            if method in HTTP_METHODS:
                yield method, path, endpoint
