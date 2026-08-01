from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.chat.streaming.protocol import (
    DataRagSourcesChunk,
    DataStatementMentionAnnotationsChunk,
    DataStatementSearchSourceChunk,
    RagCitationSource,
    StatementSearchSourceTarget,
    encode_ui_sse_chunk,
)


def _statement_mention_resolution() -> dict[str, object]:
    return {
        "method": "exact",
        "matched_label_kind": "author_label",
        "label_normalization_tier": "exact",
        "canonical_type": "theorem",
        "matched_alias": None,
        "type_edit_distance": None,
        "type_match_method": "exact",
        "candidate_count": 1,
        "tied_candidate_count": 1,
        "ambiguous": False,
        "tie_breaker": "none",
        "alternatives": [],
    }


def _rag_source_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "sourceId": "doc-1:chunk:chunk_001",
        "sourceRef": "chunk_001",
        "documentId": "doc-1",
        "documentRef": "D1",
        "documentTitle": "Paper",
        "chunkId": "chunk_001",
        "citationId": "doc-1:chunk:chunk_001",
        "title": "Paper",
        "pageIndices": [3, -1],
        "markdownStartLine": 20,
        "markdownEndLine": 30,
        "line_regions": [
            {"page_index": 3, "bbox_2d": (1, 2, 3, 4)},
            {"page_index": 4, "bbox_2d": None, "global_line_index": 7},
        ],
        "pdf_regions": [{"page_index": 3, "bbox_2d": (5, 6, 7, 8)}],
        "snippet": "Sanitized excerpt",
    }
    payload.update(overrides)
    return payload


def _statement_target_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "kind": "statement",
        "label": "Highlight statement",
        "page_indices": [3, -1],
        "line_regions": [
            {"page_index": 3, "bbox_2d": (1, 2, 3, 4)},
            {"page_index": 4, "bbox_2d": None, "global_line_index": 7},
        ],
        "pdf_regions": [{"page_index": 3, "bbox_2d": (5, 6, 7, 8)}],
    }
    payload.update(overrides)
    return payload


def test_rag_sources_chunk_serializes_application_schema() -> None:
    chunk = DataRagSourcesChunk(
        id="call-rag",
        data={"toolCallId": "call-rag", "sources": [_rag_source_payload()]},
    )

    assert chunk.model_dump(mode="json", by_alias=True, exclude_none=True) == {
        "type": "data-rag-sources",
        "id": "call-rag",
        "data": {
            "toolCallId": "call-rag",
            "sources": [
                {
                    "sourceId": "doc-1:chunk:chunk_001",
                    "sourceRef": "chunk_001",
                    "documentId": "doc-1",
                    "documentRef": "D1",
                    "documentTitle": "Paper",
                    "chunkId": "chunk_001",
                    "citationId": "doc-1:chunk:chunk_001",
                    "title": "Paper",
                    "pageIndices": [3, -1],
                    "markdownStartLine": 20,
                    "markdownEndLine": 30,
                    "line_regions": [
                        {"page_index": 3, "bbox_2d": [1.0, 2.0, 3.0, 4.0]},
                        {
                            "page_index": 4,
                            "global_line_index": 7,
                        },
                    ],
                    "pdf_regions": [{"page_index": 3, "bbox_2d": [5.0, 6.0, 7.0, 8.0]}],
                    "snippet": "Sanitized excerpt",
                }
            ],
        },
    }


def test_statement_search_source_chunk_serializes_application_schema() -> None:
    chunk = DataStatementSearchSourceChunk(
        id="call-statement",
        data={
            "toolCallId": "call-statement",
            "document_id": "doc-1",
            "document_title": "Paper",
            "statement_index": 4,
            "name": "Lemma 4.4",
            "targets": [_statement_target_payload(page_indices=[2])],
        },
    )

    dumped = chunk.model_dump(mode="json", by_alias=True, exclude_none=True)
    assert dumped["type"] == "data-statement-search-source"
    assert dumped["data"]["toolCallId"] == "call-statement"
    assert dumped["data"]["targets"][0]["page_indices"] == [2]


def test_statement_mention_chunk_serializes_durable_application_part() -> None:
    chunk = DataStatementMentionAnnotationsChunk(
        data={
            "occurrences": [
                {
                    "text_part_index": 3,
                    "start_utf16": 2,
                    "end_utf16": 13,
                    "overlap_group": "2:13",
                    "statement_index": 4,
                    "statement_name": "Theorem 4.5",
                    "resolution": _statement_mention_resolution(),
                }
            ]
        }
    )

    assert chunk.model_dump(mode="json", by_alias=True) == {
        "type": "data-statement-mention-annotations",
        "data": {
            "occurrences": [
                {
                    "text_part_index": 3,
                    "start_utf16": 2,
                    "end_utf16": 13,
                    "overlap_group": "2:13",
                    "statement_index": 4,
                    "statement_name": "Theorem 4.5",
                    "resolution": _statement_mention_resolution(),
                }
            ]
        },
    }


def test_rag_sources_sse_omits_nested_nulls_at_transport_boundary() -> None:
    chunk = DataRagSourcesChunk(
        id="call-rag",
        data={
            "toolCallId": "call-rag",
            "sources": [
                _rag_source_payload(
                    markdownStartLine=None,
                    markdownEndLine=None,
                    line_regions=[
                        {
                            "page_index": 4,
                            "bbox_2d": None,
                            "global_line_index": 7,
                        }
                    ],
                    pdf_regions=[],
                    snippet=None,
                )
            ],
        },
    )

    assert encode_ui_sse_chunk(chunk) == (
        'data: {"type":"data-rag-sources","id":"call-rag","data":'
        '{"toolCallId":"call-rag","sources":[{"sourceId":'
        '"doc-1:chunk:chunk_001","sourceRef":"chunk_001","documentId":"doc-1",'
        '"documentRef":"D1","documentTitle":"Paper","chunkId":"chunk_001",'
        '"citationId":"doc-1:chunk:chunk_001","title":"Paper",'
        '"pageIndices":[3,-1],"line_regions":[{"page_index":4,'
        '"global_line_index":7}],"pdf_regions":[]}]}}\n\n'
    )


def test_statement_source_sse_omits_nullable_optionals_but_keeps_lists() -> None:
    chunk = DataStatementSearchSourceChunk(
        id="call-statement",
        data={
            "toolCallId": "call-statement",
            "document_id": "doc-1",
            "document_title": "Paper",
            "statement_index": 4,
            "name": "Lemma 4.4",
            "statement_type": None,
            "author_label": None,
            "system_number": None,
            "identifiers": [],
            "aliases": [],
            "targets": [],
        },
    )

    assert encode_ui_sse_chunk(chunk) == (
        'data: {"type":"data-statement-search-source","id":"call-statement",'
        '"data":{"toolCallId":"call-statement","document_id":"doc-1",'
        '"document_title":"Paper","statement_index":4,"name":"Lemma 4.4",'
        '"identifiers":[],"aliases":[],"targets":[]}}\n\n'
    )


@pytest.mark.parametrize(
    ("model_cls", "payload", "page_key"),
    [
        (RagCitationSource, _rag_source_payload(), "pageIndices"),
        (StatementSearchSourceTarget, _statement_target_payload(), "page_indices"),
    ],
)
def test_source_models_share_canonical_geometry_serialization(
    model_cls: type[RagCitationSource] | type[StatementSearchSourceTarget],
    payload: dict[str, object],
    page_key: str,
) -> None:
    dumped = model_cls.model_validate(payload).model_dump(
        mode="json", by_alias=True, exclude_unset=True
    )

    assert dumped[page_key] == [3, -1]
    assert dumped["line_regions"] == [
        {"page_index": 3, "bbox_2d": [1.0, 2.0, 3.0, 4.0]},
        {"page_index": 4, "bbox_2d": None, "global_line_index": 7},
    ]
    assert dumped["pdf_regions"] == [{"page_index": 3, "bbox_2d": [5.0, 6.0, 7.0, 8.0]}]


@pytest.mark.parametrize(
    ("python_name", "wire_alias"),
    [
        ("page_indices", "pageIndices"),
        ("source_id", "sourceId"),
        ("source_ref", "sourceRef"),
        ("document_id", "documentId"),
        ("document_ref", "documentRef"),
        ("document_title", "documentTitle"),
        ("chunk_id", "chunkId"),
        ("citation_id", "citationId"),
        ("markdown_start_line", "markdownStartLine"),
        ("markdown_end_line", "markdownEndLine"),
    ],
)
def test_rag_source_rejects_python_names_for_aliased_fields(
    python_name: str,
    wire_alias: str,
) -> None:
    payload = _rag_source_payload()
    payload[python_name] = payload.pop(wire_alias)

    with pytest.raises(ValidationError):
        RagCitationSource.model_validate(payload)


@pytest.mark.parametrize(
    ("model_cls", "payload"),
    [
        (RagCitationSource, _rag_source_payload(pageIndices=[True])),
        (RagCitationSource, _rag_source_payload(pageIndices=["3"])),
        (StatementSearchSourceTarget, _statement_target_payload(page_indices=[True])),
        (StatementSearchSourceTarget, _statement_target_payload(page_indices=["3"])),
    ],
)
def test_source_models_reject_non_strict_page_indices(
    model_cls: type[RagCitationSource] | type[StatementSearchSourceTarget],
    payload: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        model_cls.model_validate(payload)


@pytest.mark.parametrize(
    ("model_cls", "payload"),
    [
        (
            RagCitationSource,
            _rag_source_payload(
                line_regions=[{"page_index": 3, "bbox_2d": [1, 2, 3]}],
            ),
        ),
        (
            RagCitationSource,
            _rag_source_payload(
                pdf_regions=[{"page_index": 3, "bbox_2d": [1, 2, 3]}],
            ),
        ),
        (
            StatementSearchSourceTarget,
            _statement_target_payload(
                line_regions=[{"page_index": 3, "bbox_2d": [1, 2, 3]}],
            ),
        ),
        (
            StatementSearchSourceTarget,
            _statement_target_payload(
                pdf_regions=[{"page_index": 3, "bbox_2d": [1, 2, 3]}],
            ),
        ),
    ],
)
def test_source_models_reject_malformed_region_geometry(
    model_cls: type[RagCitationSource] | type[StatementSearchSourceTarget],
    payload: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        model_cls.model_validate(payload)


@pytest.mark.parametrize(
    ("model_cls", "payload"),
    [
        (
            RagCitationSource,
            _rag_source_payload(
                pdf_regions=[
                    {
                        "page_index": 3,
                        "bbox_2d": [1, 2, 3, 4],
                        "private_extra": True,
                    }
                ]
            ),
        ),
        (
            StatementSearchSourceTarget,
            _statement_target_payload(
                line_regions=[
                    {
                        "page_index": 3,
                        "bbox_2d": [1, 2, 3, 4],
                        "private_extra": True,
                    }
                ]
            ),
        ),
    ],
)
def test_source_models_reject_unknown_region_members(
    model_cls: type[RagCitationSource] | type[StatementSearchSourceTarget],
    payload: dict[str, object],
) -> None:
    with pytest.raises(ValidationError, match="private_extra"):
        model_cls.model_validate(payload)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("markdownStartLine", False),
        ("markdownEndLine", "30"),
    ],
)
def test_rag_source_rejects_numeric_coercion(field: str, value: object) -> None:
    payload = _rag_source_payload()
    payload[field] = value

    with pytest.raises(ValidationError):
        RagCitationSource.model_validate(payload)


def test_statement_search_source_rejects_statement_index_coercion() -> None:
    with pytest.raises(ValidationError):
        DataStatementSearchSourceChunk.model_validate(
            {
                "id": "call-statement",
                "data": {
                    "toolCallId": "call-statement",
                    "document_id": "doc-1",
                    "document_title": "Paper",
                    "statement_index": True,
                    "name": "Lemma 4.4",
                    "targets": [_statement_target_payload()],
                },
            }
        )


@pytest.mark.parametrize(
    ("model_cls", "data"),
    [
        (
            DataRagSourcesChunk,
            {"tool_call_id": "call-rag", "sources": []},
        ),
        (
            DataStatementSearchSourceChunk,
            {
                "tool_call_id": "call-statement",
                "document_id": "doc-1",
                "document_title": "Paper",
                "statement_index": 4,
                "name": "Lemma 4.4",
                "targets": [],
            },
        ),
    ],
)
def test_source_chunks_reject_python_name_for_tool_call_id(
    model_cls: type[DataRagSourcesChunk] | type[DataStatementSearchSourceChunk],
    data: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        model_cls.model_validate({"id": "call", "data": data})
