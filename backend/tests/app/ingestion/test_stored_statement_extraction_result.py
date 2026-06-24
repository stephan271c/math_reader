from __future__ import annotations

import pytest

from app.ingestion.statements import StoredStatementExtractionResult
from app.statement_index.contracts import StatementIndexContractError


class _RejectDeepcopy:
    def __deepcopy__(self, memo):
        del memo
        raise AssertionError("raw resolved statement metadata should not be copied")


def test_stored_statement_extraction_result_requires_resolved_statements() -> None:
    with pytest.raises(
        ValueError,
        match="Statement pipeline result requires resolved_statements.",
    ):
        StoredStatementExtractionResult.from_pipeline_payload(
            {"chunking": {"chunk_count": 1}}
        )


def test_stored_statement_extraction_result_counts_sanitized_statement_rows() -> None:
    result = StoredStatementExtractionResult.from_pipeline_payload(
        {
            "chunking": {"chunk_count": 1},
            "resolved_statements": {
                "statements": [
                    {
                        "index": 0,
                        "type": "Theorem",
                        "author_label": "1",
                        "statement": "Statement text.",
                        "source_offsets": {"start": 0, "end": 15},
                        "debug_note": "drop me",
                    }
                ],
                "summary": {"statements_total": 99},
            },
        }
    )

    assert result.statement_count == 1
    assert result.statement_count == len(
        result.app_resolved_statements.statement_rows()
    )
    assert result.as_response_payload()["resolved_statements"] == {
        "statements": [
            {
                "index": 0,
                "type": "Theorem",
                "author_label": "1",
                "statement": "Statement text.",
            }
        ]
    }


def test_stored_statement_extraction_result_returns_fresh_response_payload() -> None:
    result = StoredStatementExtractionResult.from_pipeline_payload(
        {
            "chunking": {"chunk_count": 1},
            "resolved_statements": {
                "statements": [
                    {
                        "index": 0,
                        "type": "Theorem",
                        "author_label": "1",
                        "statement": "Statement text.",
                    }
                ],
            },
        }
    )

    response = result.as_response_payload()
    response["chunking"]["chunk_count"] = 99
    response["resolved_statements"]["statements"][0]["statement"] = "Mutated."

    assert result.as_response_payload() == {
        "chunking": {"chunk_count": 1},
        "resolved_statements": {
            "statements": [
                {
                    "index": 0,
                    "type": "Theorem",
                    "author_label": "1",
                    "statement": "Statement text.",
                }
            ]
        },
    }


def test_stored_statement_extraction_result_does_not_copy_discarded_raw_statements() -> (
    None
):
    result = StoredStatementExtractionResult.from_pipeline_payload(
        {
            "chunking": {"chunk_count": 1},
            "resolved_statements": {
                "statements": [
                    {
                        "index": 0,
                        "type": "Theorem",
                        "author_label": "1",
                        "statement": "Statement text.",
                    }
                ],
                "debug_metadata": _RejectDeepcopy(),
            },
        }
    )

    assert result.as_response_payload()["resolved_statements"] == {
        "statements": [
            {
                "index": 0,
                "type": "Theorem",
                "author_label": "1",
                "statement": "Statement text.",
            }
        ]
    }


def test_stored_statement_extraction_result_uses_app_validation_for_malformed_resolved_statements() -> (
    None
):
    with pytest.raises(
        StatementIndexContractError,
        match="Resolved statements JSON statements must be a list; got str.",
    ):
        StoredStatementExtractionResult.from_pipeline_payload(
            {
                "chunking": {"chunk_count": 1},
                "resolved_statements": {"statements": "bad"},
            }
        )
