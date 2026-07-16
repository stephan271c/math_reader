from __future__ import annotations

from uuid import uuid4

import pytest

from app.chat.context.events.registry import (
    parse_generated_context_record,
)
from app.chat.context.metadata_coercion import coerce_current_pdf_page_context
from app.chat.context.events.active_selections import (
    active_selections_draft,
    parse_active_selections_context_metadata,
)
from app.chat.context.events.mentioned_statements import (
    parse_mentioned_statements_context_metadata,
)
from app.chat.context.events.project_documents import (
    parse_project_document_events_context_metadata,
    parse_project_document_events_context_payload_strict,
)
from app.chat.context.events.reading_position import (
    parse_reading_position_context_metadata,
)
from app.chat.context.parse_errors import GeneratedContextMetadataParseError
from app.chat.context.generated_records import (
    ActiveSelectionsGeneratedContext,
    GeneratedContextRecord,
    MentionedStatementsGeneratedContext,
    ProjectDocumentGeneratedContext,
    ReadingPositionGeneratedContext,
)
from app.chat.context.selection_types import (
    MAX_SELECTION_COUNT,
    MAX_SELECTION_TEXT_CHARS,
)
from app.statement_index.types import (
    mentioned_statement_context_from_metadata,
)


def _valid_selection(document_id: str = "doc-1") -> dict[str, object]:
    return {
        "document_id": document_id,
        "document_title": "Paper.pdf",
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 1, "y0": 2.5, "x1": 3, "y1": 4}],
            }
        ],
        "text": "selected text",
    }


def _valid_mentioned_statement(document_id: str = "doc-1") -> dict[str, object]:
    return {
        "document_id": document_id,
        "document_title": "Paper.pdf",
        "statement_index": 1,
        "name": "Theorem 1",
        "reference_names": ["Lemma 1"],
        "used_by_names": [],
        "markdown_start_line": 1,
        "markdown_end_line": 2,
        "proof_markdown_start_line": None,
        "proof_markdown_end_line": None,
    }


def _project_document_event_metadata(document_id: str) -> dict[str, object]:
    return {
        "item": {
            "id": document_id,
            "title": "Paper.pdf",
            "status": "no_ocr_markdown",
            "is_current": False,
        },
        "snapshot": {
            "id": document_id,
            "title": "Paper.pdf",
            "status": "uploaded",
            "checksum_sha256": None,
            "source_pdf_sha256": None,
            "ocr_markdown_sha256": None,
            "ocr_blocks_sha256": None,
        },
    }


@pytest.mark.parametrize(
    ("event", "metadata", "expected_type"),
    [
        (
            "project_document_added",
            lambda document_id: {
                "project_document_events": [
                    _project_document_event_metadata(document_id)
                ]
            },
            ProjectDocumentGeneratedContext,
        ),
        (
            "project_document_changed",
            lambda document_id: {
                "project_document_events": [
                    _project_document_event_metadata(document_id)
                ]
            },
            ProjectDocumentGeneratedContext,
        ),
        (
            "reading_position",
            lambda document_id: {
                "reading_position": {
                    "current_pdf_name": "Paper.pdf",
                    "document_id": document_id,
                },
                "current_pdf_page": {
                    "document_id": document_id,
                    "page_index": 0,
                    "page_number": 1,
                },
            },
            ReadingPositionGeneratedContext,
        ),
        (
            "mentioned_statements",
            lambda document_id: {
                "mentioned_statements": [_valid_mentioned_statement(document_id)]
            },
            MentionedStatementsGeneratedContext,
        ),
        (
            "active_selections",
            lambda document_id: {"selections": [_valid_selection(document_id)]},
            ActiveSelectionsGeneratedContext,
        ),
    ],
)
def test_parse_generated_context_record_parses_typed_record(
    event: str,
    metadata,
    expected_type: type[GeneratedContextRecord],
) -> None:
    document_id = str(uuid4())
    human_id = uuid4()

    record = parse_generated_context_record(
        event,
        human_id,
        metadata(document_id),
    )

    assert isinstance(record, expected_type)
    assert record.event == event
    assert record.human_message_id == human_id


def test_parse_generated_context_record_rejects_unknown_events() -> None:
    with pytest.raises(GeneratedContextMetadataParseError, match="unknown"):
        parse_generated_context_record("unknown", uuid4(), {})


def test_parse_generated_context_record_rejects_removed_singular_event() -> None:
    with pytest.raises(GeneratedContextMetadataParseError, match="unknown"):
        parse_generated_context_record(
            "active_selection",
            uuid4(),
            {"selection": _valid_selection()},
        )


def test_active_selections_metadata_rejects_empty_collection() -> None:
    with pytest.raises(GeneratedContextMetadataParseError, match="malformed"):
        parse_active_selections_context_metadata({"selections": []})


def test_active_selections_metadata_accepts_exact_collection_limits() -> None:
    selections = [
        _valid_selection(f"doc-{index}") for index in range(MAX_SELECTION_COUNT)
    ]
    for selection in selections:
        selection["text"] = "x"
    selections[0]["text"] = "x" * (MAX_SELECTION_TEXT_CHARS - MAX_SELECTION_COUNT + 1)

    parsed = parse_active_selections_context_metadata({"selections": selections})

    assert len(parsed["selections"]) == MAX_SELECTION_COUNT
    assert sum(len(item["text"]) for item in parsed["selections"]) == (
        MAX_SELECTION_TEXT_CHARS
    )


@pytest.mark.parametrize(
    "selections",
    [
        [_valid_selection(f"doc-{index}") for index in range(MAX_SELECTION_COUNT + 1)],
        [{**_valid_selection(), "text": "x" * (MAX_SELECTION_TEXT_CHARS + 1)}],
    ],
    ids=["count-over-limit", "aggregate-text-over-limit"],
)
def test_active_selections_metadata_rejects_collection_limit_violations(
    selections: list[dict[str, object]],
) -> None:
    with pytest.raises(GeneratedContextMetadataParseError, match="malformed"):
        parse_active_selections_context_metadata({"selections": selections})


@pytest.mark.parametrize(
    ("parser", "metadata"),
    [
        pytest.param(
            parse_project_document_events_context_metadata,
            lambda document_id: {
                "project_document_events": [
                    _project_document_event_metadata(document_id)
                ]
            },
            id="project_document_added",
        ),
        pytest.param(
            parse_project_document_events_context_metadata,
            lambda document_id: {
                "project_document_events": [
                    _project_document_event_metadata(document_id)
                ]
            },
            id="project_document_changed",
        ),
        pytest.param(
            parse_reading_position_context_metadata,
            lambda document_id: {
                "reading_position": {
                    "current_pdf_name": "Paper.pdf",
                    "document_id": document_id,
                },
                "current_pdf_page": {
                    "document_id": document_id,
                    "page_index": 0,
                    "page_number": 1,
                },
            },
            id="reading_position",
        ),
        pytest.param(
            parse_mentioned_statements_context_metadata,
            lambda document_id: {
                "mentioned_statements": [_valid_mentioned_statement(document_id)]
            },
            id="mentioned_statements",
        ),
        pytest.param(
            parse_active_selections_context_metadata,
            lambda document_id: {"selections": [_valid_selection(document_id)]},
            id="active_selections",
        ),
    ],
)
def test_event_specific_strict_parser_rejects_extra_top_level_keys(
    parser,
    metadata,
) -> None:
    document_id = str(uuid4())

    with pytest.raises(
        GeneratedContextMetadataParseError,
        match="invalid keys",
    ):
        parser({**metadata(document_id), "extra": "value"})


def test_current_pdf_page_coercion_rejects_boolean_integers() -> None:
    assert (
        coerce_current_pdf_page_context(
            {
                "document_id": "doc-1",
                "page_index": True,
                "page_number": 2,
            }
        )
        is None
    )

    assert (
        coerce_current_pdf_page_context(
            {
                "document_id": "doc-1",
                "page_index": 1,
                "page_number": 2,
                "markdown_start_line": False,
                "markdown_end_line": 12,
            }
        )
        is None
    )


@pytest.mark.parametrize(
    "invalid_optional",
    [
        {"markdown_start_line": False},
        {"markdown_end_line": True},
        {"mapping_method": 1},
        {"confidence": 0.5},
    ],
)
def test_current_pdf_page_coercion_rejects_invalid_optional_fields(
    invalid_optional: dict[str, object],
) -> None:
    assert (
        coerce_current_pdf_page_context(
            {
                "document_id": "doc-1",
                "page_index": 1,
                "page_number": 2,
                **invalid_optional,
            }
        )
        is None
    )


def test_current_pdf_page_coercion_ignores_extra_keys() -> None:
    assert coerce_current_pdf_page_context(
        {
            "document_id": "doc-1",
            "page_index": 1,
            "page_number": 2,
            "legacy": "ignored",
        }
    ) == {
        "document_id": "doc-1",
        "page_index": 1,
        "page_number": 2,
    }


def test_strict_reading_position_parser_accepts_null_page() -> None:
    metadata = {
        "reading_position": {
            "current_pdf_name": "paper.pdf",
            "document_id": "doc-1",
        },
        "current_pdf_page": None,
    }

    assert parse_reading_position_context_metadata(metadata) == metadata


@pytest.mark.parametrize(
    ("metadata", "match"),
    [
        ({"reading_position": "bad", "current_pdf_page": None}, "reading_position"),
        (
            {
                "reading_position": {
                    "current_pdf_name": "paper.pdf",
                    "document_id": "doc-1",
                },
            },
            "current_pdf_page",
        ),
        (
            {
                "reading_position": {
                    "current_pdf_name": "paper.pdf",
                    "document_id": "doc-1",
                },
                "current_pdf_page": {
                    "document_id": "doc-1",
                    "page_index": True,
                    "page_number": 3,
                },
            },
            "current_pdf_page",
        ),
        (
            {
                "reading_position": {"document_id": "doc-1"},
                "current_pdf_page": None,
            },
            "reading_position",
        ),
        (
            {
                "reading_position": {"current_pdf_name": "paper.pdf"},
                "current_pdf_page": None,
            },
            "reading_position",
        ),
        (
            {
                "reading_position": {"current_pdf_name": 7, "document_id": "doc-1"},
                "current_pdf_page": None,
            },
            "reading_position",
        ),
        (
            {
                "reading_position": {
                    "current_pdf_name": "Paper.pdf",
                    "document_id": False,
                },
                "current_pdf_page": None,
            },
            "reading_position",
        ),
    ],
)
def test_strict_reading_position_parser_rejects_malformed_payloads(
    metadata: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(GeneratedContextMetadataParseError, match=match):
        parse_reading_position_context_metadata(metadata)


def test_generated_context_metadata_parses_active_selections() -> None:
    metadata = {
        "selections": [
            {
                **_valid_selection(),
                "statements": [
                    {
                        "statement_index": 1,
                        "name": "Theorem 1",
                        "references": [2],
                        "reference_names": ["Lemma 1"],
                        "coverage": 0.75,
                    }
                ],
                "selection_expansion": {
                    "original_offsets": {"start": 1, "end": 5},
                    "expanded_offsets": {"start": 1, "end": 8},
                    "threshold": 0.5,
                    "expanded_statement_indices": [1, 2],
                    "expanded_statement_names": ["Theorem 1"],
                },
                "debug_metrics": {"selected_line_count": 2},
            }
        ],
    }

    parsed = parse_active_selections_context_metadata(metadata)

    assert parsed == {
        "selections": [
            {
                "document_id": "doc-1",
                "document_title": "Paper.pdf",
                "pages": [
                    {
                        "page_index": 0,
                        "rects": [{"x0": 1.0, "y0": 2.5, "x1": 3.0, "y1": 4.0}],
                    }
                ],
                "text": "selected text",
                "statements": [
                    {
                        "statement_index": 1,
                        "name": "Theorem 1",
                        "references": [2],
                        "reference_names": ["Lemma 1"],
                        "coverage": 0.75,
                    }
                ],
                "selection_expansion": {
                    "original_offsets": {"start": 1, "end": 5},
                    "expanded_offsets": {"start": 1, "end": 8},
                    "threshold": 0.5,
                    "expanded_statement_indices": [1, 2],
                    "expanded_statement_names": ["Theorem 1"],
                },
            }
        ]
    }
    assert parsed is not metadata
    assert parsed["selections"] is not metadata["selections"]
    assert parsed["selections"][0] is not metadata["selections"][0]
    assert "debug_metrics" in metadata["selections"][0]


def test_active_selections_draft_strips_debug_metrics_from_every_member() -> None:
    selections = [
        {
            **_valid_selection(f"doc-{index}"),
            "debug_metrics": {"selected_line_count": index + 1},
        }
        for index in range(2)
    ]

    draft = active_selections_draft(selections)  # type: ignore[arg-type]

    assert draft is not None
    assert all(
        "debug_metrics" not in selection
        for selection in draft.metadata_json["selections"]
    )
    assert "debug_metrics" not in draft.content
    assert all("debug_metrics" in selection for selection in selections)


@pytest.mark.parametrize(
    "metadata",
    [
        {
            "selections": [
                {
                    "document_id": "doc-1",
                    "pages": [{"page_index": True, "rects": []}],
                    "text": "selected text",
                }
            ]
        },
    ],
    ids=["boolean-page-index"],
)
def test_generated_context_metadata_rejects_malformed_selection_page_indices(
    metadata: dict[str, object],
) -> None:
    with pytest.raises(GeneratedContextMetadataParseError, match="malformed selection"):
        parse_active_selections_context_metadata(metadata)


@pytest.mark.parametrize(
    "metadata",
    [
        {
            "selections": [
                {
                    "document_id": "doc-1",
                    "pages": [
                        {
                            "page_index": 0,
                            "rects": [{"x0": False, "y0": 0, "x1": 1, "y1": 1}],
                        }
                    ],
                    "text": "selected text",
                }
            ]
        },
    ],
    ids=["boolean-rect-coordinate"],
)
def test_generated_context_metadata_rejects_malformed_selection_rect_coordinates(
    metadata: dict[str, object],
) -> None:
    with pytest.raises(GeneratedContextMetadataParseError, match="malformed selection"):
        parse_active_selections_context_metadata(metadata)


@pytest.mark.parametrize(
    "metadata",
    [
        {
            "selections": [
                {
                    **_valid_selection(),
                    "statements": [{"statement_index": True, "name": "Bad"}],
                }
            ]
        },
    ],
    ids=["boolean-statement-index"],
)
def test_generated_context_metadata_rejects_malformed_selection_statement_indices(
    metadata: dict[str, object],
) -> None:
    with pytest.raises(GeneratedContextMetadataParseError, match="malformed selection"):
        parse_active_selections_context_metadata(metadata)


@pytest.mark.parametrize(
    "location_key",
    ["markdown_location", "proof_markdown_location"],
)
def test_generated_context_metadata_rejects_later_selection_with_incomplete_markdown_location(
    location_key: str,
) -> None:
    incomplete_location = {
        "start_line": 1,
        "end_line": 2,
        "start_offset": 0,
    }
    malformed_selection = {
        **_valid_selection("doc-2"),
        "statements": [
            {
                "statement_index": 1,
                "name": "Theorem 1",
                location_key: incomplete_location,
            }
        ],
    }

    with pytest.raises(GeneratedContextMetadataParseError, match="malformed selection"):
        parse_active_selections_context_metadata(
            {"selections": [_valid_selection("doc-1"), malformed_selection]}
        )


@pytest.mark.parametrize(
    "metadata",
    [
        {
            "selections": [
                {
                    **_valid_selection(),
                    "selection_expansion": {
                        "original_offsets": {"start": None, "end": 1},
                        "expanded_offsets": {"start": 0, "end": 2},
                        "threshold": 0.5,
                        "expanded_statement_indices": [1],
                    },
                }
            ]
        },
    ],
    ids=["null-original-offset"],
)
def test_generated_context_metadata_rejects_malformed_selection_expansion_offsets(
    metadata: dict[str, object],
) -> None:
    with pytest.raises(GeneratedContextMetadataParseError, match="malformed selection"):
        parse_active_selections_context_metadata(metadata)


@pytest.mark.parametrize(
    "metadata",
    [
        {
            "selections": [
                {
                    **_valid_selection(),
                    "selection_expansion": {
                        "original_offsets": {"start": 0, "end": 1},
                        "expanded_offsets": {"start": 0, "end": 2},
                        "threshold": 0.5,
                        "expanded_statement_indices": [False],
                    },
                }
            ]
        },
    ],
    ids=["boolean-expanded-statement-index"],
)
def test_generated_context_metadata_rejects_malformed_selection_expansion_indices(
    metadata: dict[str, object],
) -> None:
    with pytest.raises(GeneratedContextMetadataParseError, match="malformed selection"):
        parse_active_selections_context_metadata(metadata)


@pytest.mark.parametrize(
    "metadata",
    [
        {
            "selections": [
                {
                    **_valid_selection(),
                    "selection_expansion": {
                        "original_offsets": {"start": 0, "end": 1},
                        "expanded_offsets": {"start": 0, "end": 2},
                        "threshold": 0.5,
                        "expanded_statement_indices": [1],
                        "unexpected": "field",
                    },
                }
            ]
        },
    ],
    ids=["unexpected-expansion-key"],
)
def test_generated_context_metadata_rejects_malformed_selection_expansion_keys(
    metadata: dict[str, object],
) -> None:
    with pytest.raises(GeneratedContextMetadataParseError, match="malformed selection"):
        parse_active_selections_context_metadata(metadata)


def test_project_document_strict_payload_parser_parses_raw_payload_once() -> None:
    document_id = str(uuid4())
    event_metadata = _project_document_event_metadata(document_id)

    parsed = parse_project_document_events_context_payload_strict(
        {"project_document_events": [event_metadata]}
    )

    assert [event.item["id"] for event in parsed.events] == [document_id]
    assert parsed.events[0].to_metadata() == event_metadata
    assert parsed.metadata == {"project_document_events": [event_metadata]}


@pytest.mark.parametrize(
    "event_metadata",
    [
        {**_project_document_event_metadata("doc-1"), "extra": "legacy"},
        {
            **_project_document_event_metadata("doc-1"),
            "item": {
                **_project_document_event_metadata("doc-1")["item"],
                "extra": "legacy",
            },
        },
        {
            **_project_document_event_metadata("doc-1"),
            "snapshot": {
                **_project_document_event_metadata("doc-1")["snapshot"],
                "extra": "legacy",
            },
        },
    ],
)
def test_project_document_strict_payload_parser_normalizes_legacy_nested_keys(
    event_metadata: dict[str, object],
) -> None:
    parsed = parse_project_document_events_context_payload_strict(
        {"project_document_events": [event_metadata]}
    )

    assert parsed.metadata == {
        "project_document_events": [_project_document_event_metadata("doc-1")]
    }


def test_project_document_strict_payload_parser_rejects_non_object_payload() -> None:
    with pytest.raises(GeneratedContextMetadataParseError, match="must be an object"):
        parse_project_document_events_context_payload_strict("bad")


def test_project_document_strict_payload_parser_rejects_missing_events_key() -> None:
    with pytest.raises(
        GeneratedContextMetadataParseError,
        match="missing project_document_events",
    ):
        parse_project_document_events_context_payload_strict({})


def test_project_document_strict_payload_parser_rejects_extra_top_level_keys() -> None:
    metadata = {
        "project_document_events": [_project_document_event_metadata("doc-1")],
        "extra": True,
    }

    with pytest.raises(GeneratedContextMetadataParseError, match="invalid keys"):
        parse_project_document_events_context_payload_strict(metadata)


@pytest.mark.parametrize("events", ["bad"], ids=["non-list-events"])
def test_project_document_strict_payload_parser_rejects_bad_event_containers(
    events: object,
) -> None:
    with pytest.raises(
        GeneratedContextMetadataParseError,
        match="malformed project_document_events",
    ):
        parse_project_document_events_context_payload_strict(
            {"project_document_events": events}
        )


def test_project_document_strict_payload_parser_rejects_empty_events() -> None:
    with pytest.raises(
        GeneratedContextMetadataParseError,
        match="malformed project_document_events",
    ):
        parse_project_document_events_context_payload_strict(
            {"project_document_events": []}
        )


@pytest.mark.parametrize(
    "event_metadata",
    [
        {"item": {"id": "doc-1", "title": "Paper.pdf"}},
    ],
    ids=["missing-snapshot"],
)
def test_project_document_strict_payload_parser_rejects_malformed_event_shapes(
    event_metadata: object,
) -> None:
    with pytest.raises(
        GeneratedContextMetadataParseError,
        match="malformed project_document_events",
    ):
        parse_project_document_events_context_payload_strict(
            {"project_document_events": [event_metadata]}
        )


@pytest.mark.parametrize(
    ("line_field", "invalid_value"),
    [
        ("markdown_start_line", False),
        ("markdown_end_line", True),
        ("proof_markdown_start_line", False),
        ("proof_markdown_end_line", "12"),
    ],
)
def test_generated_metadata_rejects_mentioned_statement_items_with_invalid_lines(
    line_field: str,
    invalid_value: object,
) -> None:
    document_id = str(uuid4())
    statement = {
        "document_id": document_id,
        "document_title": "Paper.pdf",
        "statement_index": 1,
        "name": "Theorem 1",
        "reference_names": ["Lemma 1"],
        "used_by_names": [],
        "markdown_start_line": 1,
        "markdown_end_line": 2,
        "proof_markdown_start_line": None,
        "proof_markdown_end_line": None,
    }
    malformed_statement = {
        **statement,
        "statement_index": 2,
        "name": "Theorem 2",
        line_field: invalid_value,
    }
    metadata = {"mentioned_statements": [statement, malformed_statement]}

    with pytest.raises(
        GeneratedContextMetadataParseError,
        match="mentioned_statements",
    ):
        parse_mentioned_statements_context_metadata(metadata)


def test_mentioned_statement_parser_rejects_bool_statement_index() -> None:
    statement = _valid_mentioned_statement(str(uuid4()))
    statement["statement_index"] = True

    assert mentioned_statement_context_from_metadata(statement) is None

    with pytest.raises(
        GeneratedContextMetadataParseError,
        match="mentioned_statements",
    ):
        parse_mentioned_statements_context_metadata(
            {"mentioned_statements": [statement]}
        )


@pytest.mark.parametrize(
    "line_field",
    [
        "markdown_start_line",
        "markdown_end_line",
        "proof_markdown_start_line",
        "proof_markdown_end_line",
    ],
)
def test_generated_metadata_rejects_mentioned_statement_items_with_missing_lines(
    line_field: str,
) -> None:
    document_id = str(uuid4())
    statement = _valid_mentioned_statement(document_id)
    malformed_statement = {
        **statement,
        "statement_index": 2,
        "name": "Theorem 2",
    }
    malformed_statement.pop(line_field)
    metadata = {"mentioned_statements": [statement, malformed_statement]}

    with pytest.raises(
        GeneratedContextMetadataParseError,
        match="mentioned_statements",
    ):
        parse_mentioned_statements_context_metadata(metadata)


@pytest.mark.parametrize(
    ("relationship_field", "invalid_value"),
    [
        ("reference_names", "Lemma 1"),
        ("reference_names", ["Lemma 1", 3]),
        ("used_by_names", "Theorem 2"),
        ("used_by_names", ["Theorem 2", 3]),
    ],
)
def test_generated_metadata_rejects_mentioned_statement_relationship_lists(
    relationship_field: str,
    invalid_value: object,
) -> None:
    document_id = str(uuid4())
    statement = _valid_mentioned_statement(document_id)
    malformed_statement = {
        **statement,
        "statement_index": 2,
        "name": "Theorem 2",
        relationship_field: invalid_value,
    }
    metadata = {"mentioned_statements": [statement, malformed_statement]}

    with pytest.raises(
        GeneratedContextMetadataParseError,
        match="mentioned_statements",
    ):
        parse_mentioned_statements_context_metadata(metadata)


@pytest.mark.parametrize("relationship_field", ["reference_names", "used_by_names"])
def test_generated_metadata_rejects_absent_mentioned_statement_relationship_lists(
    relationship_field: str,
) -> None:
    statement = _valid_mentioned_statement(str(uuid4()))
    statement.pop(relationship_field)
    metadata = {"mentioned_statements": [statement]}

    with pytest.raises(
        GeneratedContextMetadataParseError,
        match="mentioned_statements",
    ):
        parse_mentioned_statements_context_metadata(metadata)


def test_generated_metadata_rejects_empty_mentioned_statements() -> None:
    metadata = {"mentioned_statements": []}

    with pytest.raises(
        GeneratedContextMetadataParseError,
        match="mentioned_statements",
    ):
        parse_mentioned_statements_context_metadata(metadata)


@pytest.mark.parametrize(
    "event_metadata",
    [
        {"item": {"id": "doc-1", "title": "Paper.pdf"}, "snapshot": {}},
        {
            "item": {
                "id": "doc-1",
                "title": "Paper.pdf",
                "status": "uploaded",
                "is_current": False,
            },
            "snapshot": {
                "id": "doc-1",
                "title": "Paper.pdf",
                "status": "uploaded",
            },
        },
    ],
)
def test_generated_context_metadata_rejects_malformed_project_document_event(
    event_metadata: object,
) -> None:
    with pytest.raises(GeneratedContextMetadataParseError, match="project-document"):
        parse_project_document_events_context_metadata(
            {"project_document_events": [event_metadata]},
        )
