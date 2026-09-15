from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from app.chat.streaming.protocol import (
    CitationLineTarget,
    CitationPdfTarget,
    DataRagSourcesChunk,
    DataReadFileResultChunk,
    DataStatementMentionAnnotationsChunk,
    DataStatementSearchSourceChunk,
    RagCitationSource,
    MessageMetadataChunk,
    ReasoningEndChunk,
    encode_ui_sse_chunk,
)
from app.chat.assistant_payloads import AssistantReadFileDisplayData
from app.chat.context.assistant_metadata import MAX_ASSISTANT_ACTIVITY_DURATION_MS


def _line_target(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "kind": "lines",
        "regions": [
            {"page_index": 3, "bbox_2d": (1, 2, 3, 4)},
            {
                "page_index": 4,
                "bbox_2d": None,
                "global_line_index": 7,
            },
        ],
    }
    payload.update(overrides)
    return payload


def _pdf_target(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "kind": "pdf",
        "pageIndices": [3, 4],
        "regions": [{"page_index": 3, "bbox_2d": (5, 6, 7, 8)}],
    }
    payload.update(overrides)
    return payload


def _rag_source_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "citationId": "doc-1:chunk:chunk_001",
        "sourceRef": "chunk_001",
        "documentId": "doc-1",
        "title": "Paper",
        "chunkId": "chunk_001",
        "rank": 1,
        "score": 0.9,
        "markdownLocation": {
            "start_line": None,
            "end_line": None,
            "start_offset": None,
            "end_offset": None,
        },
        "target": _line_target(),
        "snippet": "Sanitized excerpt",
    }
    payload.update(overrides)
    return payload


def _statement_source_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "citationId": "doc-1:statement:4",
        "documentId": "doc-1",
        "title": "Paper",
        "statementIndex": 4,
        "name": "Lemma 4.4",
        "target": _pdf_target(pageIndices=[2]),
    }
    payload.update(overrides)
    return payload


def test_read_file_stream_projects_one_public_exact_range_source() -> None:
    chunk = DataReadFileResultChunk(
        id="call-read",
        data=AssistantReadFileDisplayData.model_validate(
            {
                "document_title": "Paper",
                "show_document_label": False,
                "requested_start_line": 20,
                "effective_limit": 10,
                "start_line": 20,
                "end_line": 29,
                "total_lines": 40,
                "preview": "00020 | Exact text",
                "source": {
                    "citationId": "doc-1:read:20-29",
                    "documentId": "doc-1",
                    "title": "Paper",
                    "startLine": 20,
                    "endLine": 29,
                    "target": _line_target(),
                },
            }
        ),
    )

    payload = json.loads(encode_ui_sse_chunk(chunk).removeprefix("data: "))

    assert payload["data"]["source"] == {
        "citationId": "doc-1:read:20-29",
        "documentId": "doc-1",
        "title": "Paper",
        "startLine": 20,
        "endLine": 29,
        "snippet": None,
        "regions": [
            {"page_index": 3, "rect": {"x0": 1.0, "y0": 2.0, "x1": 3.0, "y1": 4.0}}
        ],
    }
    assert "target" not in payload["data"]["source"]


@pytest.mark.parametrize(
    "invalid_duration",
    [True, 1.5, -1, MAX_ASSISTANT_ACTIVITY_DURATION_MS + 1],
)
def test_timing_stream_chunks_reject_noncanonical_durations(
    invalid_duration: object,
) -> None:
    with pytest.raises(ValidationError):
        ReasoningEndChunk.model_validate(
            {
                "id": "reasoning-1",
                "providerMetadata": {"mathReader": {"durationMs": invalid_duration}},
            }
        )
    with pytest.raises(ValidationError):
        MessageMetadataChunk.model_validate(
            {
                "messageMetadata": {
                    "activity_segment_durations_ms": [invalid_duration]
                },
            }
        )


def test_timing_stream_chunks_reject_empty_activity_segments() -> None:
    with pytest.raises(ValidationError):
        MessageMetadataChunk.model_validate(
            {"messageMetadata": {"activity_segment_durations_ms": []}}
        )


def test_timing_stream_chunks_use_stable_reasoning_id_and_message_metadata() -> None:
    reasoning_end = ReasoningEndChunk(
        id="reasoning-stable",
        providerMetadata={"mathReader": {"durationMs": 23}},
    )
    activity_end = MessageMetadataChunk(
        messageMetadata={
            "activity_segment_durations_ms": [23, 31],
        }
    )

    assert reasoning_end.model_dump(mode="json", by_alias=True, exclude_none=True) == {
        "type": "reasoning-end",
        "id": "reasoning-stable",
        "providerMetadata": {"mathReader": {"durationMs": 23}},
    }
    assert activity_end.model_dump(mode="json", by_alias=True) == {
        "type": "message-metadata",
        "messageMetadata": {
            "activity_segment_durations_ms": [23, 31],
        },
    }


def test_rag_sources_chunk_serializes_compact_application_schema() -> None:
    chunk = DataRagSourcesChunk(
        id="call-rag",
        data={"sources": [_rag_source_payload()]},
    )

    assert chunk.model_dump(mode="json", by_alias=True, exclude_none=True) == {
        "type": "data-rag-sources",
        "id": "call-rag",
        "data": {
            "sources": [
                {
                    "citationId": "doc-1:chunk:chunk_001",
                    "sourceRef": "chunk_001",
                    "documentId": "doc-1",
                    "title": "Paper",
                    "chunkId": "chunk_001",
                    "regions": [
                        {
                            "page_index": 3,
                            "rect": {
                                "x0": 1.0,
                                "y0": 2.0,
                                "x1": 3.0,
                                "y1": 4.0,
                            },
                        }
                    ],
                    "companions": [],
                    "snippet": "Sanitized excerpt",
                }
            ],
        },
    }


def test_search_statements_source_chunk_serializes_compact_schema() -> None:
    chunk = DataStatementSearchSourceChunk(
        id="call-statement",
        data=_statement_source_payload(),
    )

    assert chunk.model_dump(mode="json", by_alias=True, exclude_none=True) == {
        "type": "data-statement-search-source",
        "id": "call-statement",
        "data": {
            "citationId": "doc-1:statement:4",
            "documentId": "doc-1",
            "title": "Paper",
            "statementIndex": 4,
            "name": "Lemma 4.4",
            "regions": [
                {
                    "page_index": 3,
                    "rect": {"x0": 5.0, "y0": 6.0, "x1": 7.0, "y1": 8.0},
                }
            ],
        },
    }


def test_statement_mention_chunk_omits_resolution_diagnostics() -> None:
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
                    "snippet": None,
                }
            ]
        }
    )

    assert chunk.model_dump(mode="json", by_alias=True, exclude_none=True) == {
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
                    "snippet": None,
                }
            ]
        },
    }


def test_rag_sources_sse_uses_outer_id_and_retains_required_nullable_snippet() -> None:
    chunk = DataRagSourcesChunk(
        id="call-rag",
        data={
            "sources": [
                _rag_source_payload(
                    target={
                        "kind": "lines",
                        "regions": [
                            {
                                "page_index": 4,
                                "bbox_2d": None,
                                "global_line_index": 7,
                            }
                        ],
                    },
                    snippet=None,
                )
            ],
        },
    )

    assert encode_ui_sse_chunk(chunk) == (
        'data: {"type":"data-rag-sources","id":"call-rag","data":'
        '{"sources":[{"citationId":"doc-1:chunk:chunk_001",'
        '"sourceRef":"chunk_001","documentId":"doc-1",'
        '"chunkId":"chunk_001","title":"Paper","regions":[],'
        '"companions":[],"snippet":null}]}}\n\n'
    )


def test_rag_sources_sse_omits_zero_area_internal_geometry() -> None:
    chunk = DataRagSourcesChunk(
        id="call-rag",
        data={
            "sources": [
                _rag_source_payload(
                    target=_line_target(
                        regions=[{"page_index": 3, "bbox_2d": [1, 2, 1, 4]}]
                    )
                )
            ]
        },
    )

    payload = json.loads(encode_ui_sse_chunk(chunk).removeprefix("data: "))

    assert payload["data"]["sources"][0]["regions"] == []


def test_statement_source_sse_projects_missing_target_to_empty_regions() -> None:
    chunk = DataStatementSearchSourceChunk(
        id="call-statement",
        data=_statement_source_payload(target=None),
    )

    assert encode_ui_sse_chunk(chunk) == (
        'data: {"type":"data-statement-search-source","id":"call-statement",'
        '"data":{"citationId":"doc-1:statement:4","documentId":"doc-1",'
        '"title":"Paper","statementIndex":4,"name":"Lemma 4.4",'
        '"regions":[]}}\n\n'
    )


@pytest.mark.parametrize(
    ("model_cls", "payload"),
    [
        (CitationLineTarget, _line_target()),
        (CitationPdfTarget, _pdf_target()),
    ],
)
def test_preferred_target_models_serialize_canonical_geometry(
    model_cls: type[CitationLineTarget] | type[CitationPdfTarget],
    payload: dict[str, object],
) -> None:
    dumped = model_cls.model_validate(payload).model_dump(
        mode="json", by_alias=True, exclude_unset=True
    )

    if model_cls is CitationLineTarget:
        assert dumped == {
            "kind": "lines",
            "regions": [
                {"page_index": 3, "bbox_2d": [1.0, 2.0, 3.0, 4.0]},
                {
                    "page_index": 4,
                    "bbox_2d": None,
                    "global_line_index": 7,
                },
            ],
        }
    else:
        assert dumped == {
            "kind": "pdf",
            "pageIndices": [3, 4],
            "regions": [{"page_index": 3, "bbox_2d": [5.0, 6.0, 7.0, 8.0]}],
        }


@pytest.mark.parametrize(
    ("python_name", "wire_alias"),
    [
        ("citation_id", "citationId"),
        ("source_ref", "sourceRef"),
        ("document_id", "documentId"),
        ("chunk_id", "chunkId"),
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
    "payload",
    [
        _rag_source_payload(target=_pdf_target(pageIndices=[True])),
        _rag_source_payload(target=_pdf_target(pageIndices=["3"])),
        _rag_source_payload(
            target=_line_target(regions=[{"page_index": 3, "bbox_2d": [1, 2, 3]}])
        ),
        _rag_source_payload(
            target=_pdf_target(regions=[{"page_index": 3, "bbox_2d": [1, 2, 3]}])
        ),
        _rag_source_payload(
            target=_line_target(
                regions=[
                    {
                        "page_index": 3,
                        "bbox_2d": [1, 2, 3, 4],
                        "private_extra": True,
                    }
                ]
            )
        ),
    ],
)
def test_rag_source_rejects_invalid_preferred_target(
    payload: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        RagCitationSource.model_validate(payload)


def test_search_statements_source_rejects_statement_index_coercion() -> None:
    with pytest.raises(ValidationError):
        DataStatementSearchSourceChunk.model_validate(
            {
                "id": "call-statement",
                "data": _statement_source_payload(statementIndex=True),
            }
        )


@pytest.mark.parametrize(
    ("model_cls", "payload"),
    [
        (DataRagSourcesChunk, {"data": {"sources": []}}),
        (
            DataStatementSearchSourceChunk,
            {"data": _statement_source_payload()},
        ),
    ],
)
def test_source_chunks_require_canonical_outer_id(
    model_cls: type[DataRagSourcesChunk] | type[DataStatementSearchSourceChunk],
    payload: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        model_cls.model_validate(payload)


@pytest.mark.parametrize(
    ("model_cls", "payload"),
    [
        (
            DataRagSourcesChunk,
            {
                "id": "call-rag",
                "data": {"toolCallId": "call-rag", "sources": []},
            },
        ),
        (
            DataStatementSearchSourceChunk,
            {
                "id": "call-statement",
                "data": {
                    **_statement_source_payload(),
                    "toolCallId": "call-statement",
                },
            },
        ),
    ],
)
def test_source_chunks_preserve_nested_tool_call_id(
    model_cls: type[DataRagSourcesChunk] | type[DataStatementSearchSourceChunk],
    payload: dict[str, object],
) -> None:
    admitted = model_cls.model_validate(payload)

    assert admitted.data.tool_call_id == payload["data"]["toolCallId"]  # type: ignore[index]
