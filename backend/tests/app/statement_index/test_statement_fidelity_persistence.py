from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from app.statement_index.builder import StatementIndexInput, build_statement_row_drafts
from app.statement_index.contracts import StatementIndexContractError
from app.statement_index.sanitization import AppResolvedStatements


def _replacement_fidelity(
    *,
    action: str,
    outcome: str,
    include_ocr_span: bool = False,
) -> dict[str, object]:
    original_text = "Lemma 1. Short."
    payload: dict[str, object] = {
        "schema_version": 1,
        "outcome": outcome,
        "action": action,
        "reason_codes": ["strict_ordered_containment"],
        "tex_statement_id": "statement:0",
        "tex_source_tree_hash": "source-tree-v1",
        "original_statement_text": original_text,
        "renderer_version": "strict-tex-display-v1",
    }
    if include_ocr_span:
        payload["visible_ocr_spans"] = [{"start_offset": 7, "end_offset": 36}]
    return payload


def _resolved_statement(**overrides: object) -> dict[str, object]:
    statement: dict[str, object] = {
        "index": 0,
        "type": "Lemma",
        "author_label": "1",
        "system_number": "1",
        "statement": "Lemma 1. Short.",
    }
    statement.update(overrides)
    return statement


def test_tex_origin_and_fidelity_survive_sanitization_and_draft_building() -> None:
    fidelity = _replacement_fidelity(
        action="replace_from_tex",
        outcome="ocr_incomplete_tex_complete",
    )
    app_payload = AppResolvedStatements.from_pipeline_payload(
        {
            "statements": [
                _resolved_statement(
                    statement="Lemma 1. Short, followed by the missing conclusion.",
                    statement_text_origin="tex",
                    fidelity=fidelity,
                    markdown_start_offset=None,
                    markdown_end_offset=None,
                    pdf_regions=[],
                    line_regions=[],
                )
            ]
        }
    )

    exported = app_payload.as_dict()["statements"][0]
    assert exported["statement_text_origin"] == "tex"
    assert exported["fidelity"] == fidelity
    exported_fidelity = exported["fidelity"]
    assert isinstance(exported_fidelity, dict)
    exported_reasons = exported_fidelity["reason_codes"]
    assert isinstance(exported_reasons, list)
    exported_reasons.append("caller_mutation")
    assert app_payload.as_dict()["statements"][0]["fidelity"] == fidelity

    draft = build_statement_row_drafts(
        StatementIndexInput(
            app_resolved_statements=app_payload,
            ocr_markdown="OCR did not contain the complete lemma.",
        )
    )[0]
    assert draft.statement_text_origin == "tex"
    assert draft.fidelity is not None
    assert draft.fidelity.to_payload() == fidelity
    assert draft.markdown_start_offset is None
    assert draft.pdf_regions == []

    row_fidelity = app_payload.statement_rows()[0].fidelity
    assert row_fidelity is not None
    with pytest.raises(FrozenInstanceError):
        row_fidelity.action = "abstain"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        row_fidelity.reason_codes.append("caller_mutation")  # type: ignore[attr-defined]


def test_ocr_origin_requires_statement_text_to_equal_whole_canonical_slice() -> None:
    markdown = "Before\nLemma 1. Complete statement.\nAfter"
    start = markdown.index("Lemma")
    end = start + len("Lemma 1. Complete statement.")
    fidelity = _replacement_fidelity(
        action="replace_from_ocr",
        outcome="llm_incomplete_ocr_complete",
        include_ocr_span=True,
    )
    fidelity["visible_ocr_spans"] = [{"start_offset": start, "end_offset": end}]

    app_payload = AppResolvedStatements.from_pipeline_payload(
        {
            "statements": [
                _resolved_statement(
                    statement="Lemma 1. Complete statement.",
                    statement_text_origin="ocr",
                    fidelity=fidelity,
                    markdown_start_offset=start,
                    markdown_end_offset=end,
                )
            ]
        }
    )
    draft = build_statement_row_drafts(
        StatementIndexInput(
            app_resolved_statements=app_payload,
            ocr_markdown=markdown,
        )
    )[0]
    assert draft.statement_text_origin == "ocr"
    assert draft.statement_text == markdown[start:end]

    with pytest.raises(
        StatementIndexContractError,
        match="complete canonical OCR slice",
    ):
        build_statement_row_drafts(
            StatementIndexInput(
                app_resolved_statements=app_payload,
                ocr_markdown=markdown.replace("Complete", "Changed"),
            )
        )


def test_source_recovered_ocr_origin_needs_no_fidelity_decision() -> None:
    markdown = "Before\nLemma 1. Recovered from OCR.\nAfter"
    start = markdown.index("Lemma")
    end = start + len("Lemma 1. Recovered from OCR.")
    app_payload = AppResolvedStatements.from_pipeline_payload(
        {
            "statements": [
                _resolved_statement(
                    statement="Lemma 1. Recovered from OCR.",
                    statement_text_origin="ocr",
                    markdown_start_offset=start,
                    markdown_end_offset=end,
                )
            ]
        }
    )

    draft = build_statement_row_drafts(
        StatementIndexInput(
            app_resolved_statements=app_payload,
            ocr_markdown=markdown,
        )
    )[0]

    assert draft.statement_text_origin == "ocr"
    assert draft.fidelity is None
    assert draft.statement_text == markdown[start:end]


def test_tex_origin_rejects_canonical_ocr_location_claims() -> None:
    with pytest.raises(StatementIndexContractError, match="TeX-origin"):
        AppResolvedStatements.from_pipeline_payload(
            {
                "statements": [
                    _resolved_statement(
                        statement="Lemma 1. Complete from TeX.",
                        statement_text_origin="tex",
                        fidelity=_replacement_fidelity(
                            action="replace_from_tex",
                            outcome="ocr_incomplete_tex_complete",
                        ),
                        markdown_start_offset=0,
                        markdown_end_offset=8,
                    )
                ]
            }
        )


def test_fidelity_payload_rejects_unknown_versioned_fields() -> None:
    fidelity = _replacement_fidelity(
        action="replace_from_tex",
        outcome="ocr_incomplete_tex_complete",
    )
    fidelity["confidence"] = 0.99

    with pytest.raises(StatementIndexContractError, match="field vocabulary"):
        AppResolvedStatements.from_pipeline_payload(
            {
                "statements": [
                    _resolved_statement(
                        statement="Lemma 1. Complete from TeX.",
                        statement_text_origin="tex",
                        fidelity=fidelity,
                    )
                ]
            }
        )


@pytest.mark.parametrize(
    ("outcome", "action", "origin"),
    [
        ("equivalent", "replace_from_tex", "tex"),
        ("local_content_conflict", "keep_llm", "llm"),
        ("not_evaluable", "replace_from_ocr", "ocr"),
    ],
)
def test_fidelity_payload_rejects_impossible_state_transitions(
    outcome: str,
    action: str,
    origin: str,
) -> None:
    final_text = (
        "Lemma 1. Complete from a replacement."
        if action.startswith("replace")
        else "Lemma 1. Short."
    )
    fidelity = _replacement_fidelity(
        action=action,
        outcome=outcome,
        include_ocr_span=action == "replace_from_ocr",
    )
    if not action.startswith("replace"):
        fidelity.pop("original_statement_text")

    with pytest.raises(StatementIndexContractError, match="incompatible"):
        AppResolvedStatements.from_pipeline_payload(
            {
                "statements": [
                    _resolved_statement(
                        statement=final_text,
                        statement_text_origin=origin,
                        fidelity=fidelity,
                    )
                ]
            }
        )


def test_fidelity_replacement_must_change_the_statement_text() -> None:
    fidelity = _replacement_fidelity(
        action="replace_from_tex",
        outcome="ocr_incomplete_tex_complete",
    )

    with pytest.raises(StatementIndexContractError, match="must change"):
        AppResolvedStatements.from_pipeline_payload(
            {
                "statements": [
                    _resolved_statement(
                        statement="Lemma 1. Short.",
                        statement_text_origin="tex",
                        fidelity=fidelity,
                    )
                ]
            }
        )
