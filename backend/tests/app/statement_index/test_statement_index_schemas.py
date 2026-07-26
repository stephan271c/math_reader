from __future__ import annotations

from dataclasses import replace
from uuid import uuid4

import pytest

from app.statement_index.context import statement_context
from app.statement_index.schemas import (
    CanonicalStatementSpan,
    StatementIndexRecord,
    StatementLineSpan,
    StatementPageCoverage,
    statement_page_coverage,
    statement_source_span,
)


def _record(**overrides: object) -> StatementIndexRecord:
    values: dict[str, object] = {
        "id": uuid4(),
        "document_id": uuid4(),
        "statement_index": 0,
        "statement_type": "Lemma",
        "author_label": None,
        "system_number": "1",
        "statement_text": "Lemma. A statement.",
        "proof_text": None,
        "labels": [],
        "source_span": CanonicalStatementSpan(
            start_offset=0,
            end_offset=19,
            start_line=1,
            end_line=1,
        ),
        "page_coverage": StatementPageCoverage(indices=(1, 3)),
        "pdf_regions": [],
        "line_regions": [],
        "proof_source_span": None,
        "proof_page_coverage": None,
        "proof_pdf_regions": [],
        "proof_line_regions": [],
        "equations": [],
        "references": [],
        "used_by": [],
    }
    values.update(overrides)
    return StatementIndexRecord(**values)  # type: ignore[arg-type]


def test_statement_index_record_owns_typed_location_values() -> None:
    record = _record()

    assert record.source_span == CanonicalStatementSpan(
        start_offset=0,
        end_offset=19,
        start_line=1,
        end_line=1,
    )
    assert record.page_coverage == StatementPageCoverage(indices=(1, 3))
    assert record.page_coverage.start_index == 1
    assert record.page_coverage.end_index == 3
    assert record.proof_source_span is None
    assert record.proof_page_coverage is None
    assert not hasattr(record, "markdown_start_offset")
    assert not hasattr(record, "page_indices")


def test_statement_index_record_supports_line_only_and_unlocated_states() -> None:
    line_only = _record(
        source_span=StatementLineSpan(start_line=7, end_line=8),
        page_coverage=None,
    )
    unlocated = replace(
        line_only,
        source_span=None,
    )

    assert line_only.source_span == StatementLineSpan(start_line=7, end_line=8)
    assert unlocated.source_span is None


def test_statement_context_flattens_only_typed_location_state() -> None:
    record = _record(
        source_span=StatementLineSpan(start_line=7, end_line=8),
        page_coverage=None,
        proof_source_span=CanonicalStatementSpan(
            start_offset=20,
            end_offset=30,
            start_line=9,
            end_line=10,
        ),
        proof_page_coverage=StatementPageCoverage(indices=(2, 4)),
    )

    payload = statement_context(record)

    assert payload["markdown_start_offset"] is None
    assert payload["markdown_end_offset"] is None
    assert payload["markdown_start_line"] == 7
    assert payload["markdown_end_line"] == 8
    assert payload["page_indices"] == []
    assert payload["proof_markdown_start_offset"] == 20
    assert payload["proof_markdown_end_offset"] == 30
    assert payload["proof_markdown_start_line"] == 9
    assert payload["proof_markdown_end_line"] == 10
    assert payload["proof_page_indices"] == [2, 4]


@pytest.mark.parametrize(
    "overrides",
    [
        {"statement_type": ""},
        {"system_number": None},
        {"source_span": object()},
        {"page_coverage": object()},
    ],
)
def test_statement_index_record_rejects_impossible_identity_and_location_states(
    overrides: dict[str, object],
) -> None:
    with pytest.raises(ValueError):
        _record(**overrides)


@pytest.mark.parametrize(
    "kwargs",
    [
        {
            "start_offset": 1,
            "end_offset": None,
            "start_line": 1,
            "end_line": 1,
        },
        {
            "start_offset": None,
            "end_offset": None,
            "start_line": 1,
            "end_line": None,
        },
        {
            "start_offset": 1,
            "end_offset": 2,
            "start_line": None,
            "end_line": None,
        },
    ],
)
def test_statement_source_span_rejects_half_present_storage_fields(
    kwargs: dict[str, int | None],
) -> None:
    with pytest.raises(ValueError):
        statement_source_span(**kwargs)


@pytest.mark.parametrize(
    "indices",
    [(), (True,), (-1,), (2, 1), (1, 1)],
)
def test_statement_page_coverage_rejects_noncanonical_indices(
    indices: tuple[int, ...],
) -> None:
    with pytest.raises(ValueError):
        StatementPageCoverage(indices=indices)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"start_index": 1, "end_index": 3, "page_indices": []},
        {"start_index": None, "end_index": 3, "page_indices": [1, 3]},
        {"start_index": 1, "end_index": 2, "page_indices": [1, 3]},
        {"start_index": True, "end_index": 3, "page_indices": [1, 3]},
    ],
)
def test_statement_page_coverage_rejects_inconsistent_storage_bounds(
    kwargs: dict[str, object],
) -> None:
    with pytest.raises(ValueError):
        statement_page_coverage(**kwargs)  # type: ignore[arg-type]
