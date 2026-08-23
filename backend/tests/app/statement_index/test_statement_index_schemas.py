from __future__ import annotations

from uuid import uuid4

import pytest

from app.statement_index.schemas import (
    CanonicalStatementSpan,
    StatementIndexRecord,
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
        ),
        "proof_source_span": None,
        "references": [],
        "used_by": [],
    }
    values.update(overrides)
    return StatementIndexRecord(**values)  # type: ignore[arg-type]


def test_statement_index_record_owns_accepted_markdown_values() -> None:
    record = _record()

    assert record.source_span == CanonicalStatementSpan(
        start_offset=0,
        end_offset=19,
    )
    assert record.proof_source_span is None


def test_statement_index_record_rejects_unlocated_statement() -> None:
    with pytest.raises(ValueError, match="accepted Markdown span"):
        _record(source_span=None)


@pytest.mark.parametrize(
    "overrides",
    [
        {"statement_type": ""},
        {"system_number": None},
        {"source_span": object()},
    ],
)
def test_statement_index_record_rejects_impossible_identity_and_location_states(
    overrides: dict[str, object],
) -> None:
    with pytest.raises(ValueError):
        _record(**overrides)
