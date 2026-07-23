from __future__ import annotations

import pytest

from app.statement_index.contracts import StatementIndexContractError
from app.statement_index.sanitization import AppResolvedStatements


class _RejectDeepcopy:
    def __deepcopy__(self, memo):
        del memo
        raise AssertionError("discarded pipeline metadata should not be copied")


def test_app_resolved_statements_counts_sanitized_statement_rows() -> None:
    result = AppResolvedStatements.from_pipeline_payload(
        {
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
        }
    )

    assert len(result.statement_rows()) == 1
    assert result.as_dict() == {
        "statements": [
            {
                "index": 0,
                "type": "Theorem",
                "author_label": "1",
                "statement": "Statement text.",
            }
        ]
    }


def test_app_resolved_statements_does_not_copy_discarded_pipeline_metadata() -> None:
    result = AppResolvedStatements.from_pipeline_payload(
        {
            "statements": [
                {
                    "index": 0,
                    "type": "Theorem",
                    "author_label": "1",
                    "statement": "Statement text.",
                    "debug_metadata": _RejectDeepcopy(),
                }
            ],
            "debug_metadata": _RejectDeepcopy(),
        }
    )

    assert result.statement_rows()[0].statement_text == "Statement text."


def test_app_resolved_statements_uses_app_validation_for_malformed_payload() -> None:
    with pytest.raises(
        StatementIndexContractError,
        match="Resolved statements JSON statements must be a list; got str.",
    ):
        AppResolvedStatements.from_pipeline_payload({"statements": "bad"})
