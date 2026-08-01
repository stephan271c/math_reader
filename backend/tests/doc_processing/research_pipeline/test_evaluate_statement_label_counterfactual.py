from __future__ import annotations

from dataclasses import replace
import json
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

from doc_processing.latex_utils.references.normalization import SourceLabelKey
from doc_processing.reconciliation import reconcile_statements
from doc_processing.reconciliation import statement_linker
from doc_processing.reconciliation.contracts import ReconciliationResult
from doc_processing.research_pipeline.s06_analysis.evaluate_statement_label_counterfactual import (
    COUNTERFACTUAL_SCHEMA_VERSION,
    _label_relation,
    _mapping_classifications,
    _statement_recoveries,
    aggregate_counterfactual,
    evaluate_paper_counterfactual,
)
from doc_processing.tex_source.contracts import AuxCompilationResult
from tests.doc_processing.reconciliation.scenarios import (
    llm_statement,
    tex_result,
    tex_statement,
)


def test_counterfactual_rejects_only_unequal_canonical_labels() -> None:
    mismatched_body = (
        "Every compact alpha space admits a finite beta cover with stable content."
    )
    type_correction_body = (
        "Every bounded gamma sequence has a convergent delta subsequence."
    )
    first = tex_statement(
        0,
        mismatched_body,
        statement_type="example",
        display_number="7.8",
    )
    second = tex_statement(
        1,
        type_correction_body,
        statement_type="corollary",
        display_number="7.9",
    )
    source = replace(
        tex_result((first, second)),
        aux=AuxCompilationResult(
            status="available",
            attempt_count=1,
            engine="fixture",
            label_to_display_number={
                SourceLabelKey("thm:0"): "7.8",
                SourceLabelKey("thm:1"): "7.9",
            },
        ),
    )
    llm_rows = (
        llm_statement(
            mismatched_body,
            0,
            statement_type="Remark",
            author_label="7.7",
        ),
        llm_statement(
            type_correction_body,
            1,
            statement_type="Theorem",
            author_label="7.9",
        ),
    )
    markdown = f"{mismatched_body}\n\n{type_correction_body}"
    second_start = markdown.index(type_correction_body)
    reconciliation = reconcile_statements(
        llm_rows,
        markdown_text=markdown,
        tex_result=source,
        llm_spans={
            0: (0, len(mismatched_body)),
            1: (second_start, second_start + len(type_correction_body)),
        },
    )
    with patch.object(statement_linker, "_identity_conflict", return_value=None):
        baseline = reconcile_statements(
            llm_rows,
            markdown_text=markdown,
            tex_result=source,
            llm_spans={
                0: (0, len(mismatched_body)),
                1: (second_start, second_start + len(type_correction_body)),
            },
        )

    paper = evaluate_paper_counterfactual(
        paper_id="paper-labels",
        tex_result=source,
        llm_rows=llm_rows,
        baseline_reconciliation=baseline,
        counterfactual_reconciliation=reconciliation,
    )

    assert paper["coverage"] == {
        "selected_links_with_both_labels": 2,
        "selected_link_label_coverage": 1.0,
        "equal_labels": 1,
        "unequal_labels": 1,
        "unavailable_labels": 0,
        "noncanonical_labels": 0,
    }
    assert paper["counts"]["retained_equal_label_type_mismatches"] == 1
    assert paper["counterfactual"]["rejected_links"] == 1
    assert paper["counterfactual"]["deltas"]["mapping_classifications"] == {
        "definitive_link": -1,
    }
    assert paper["counterfactual"]["deltas"]["statement_recoveries"] == 0
    [example] = paper["rejection_examples"]
    assert example["tex_label"] == "7.8"
    assert example["llm_label"] == "7.7"
    assert example["tex_type"] == "example"
    assert example["llm_type"] == "remark"
    assert example["evidence"] == "canonical_unequal_display_labels"
    serialized = json.dumps(paper, sort_keys=True)
    assert mismatched_body not in serialized
    assert type_correction_body not in serialized


def test_aggregate_reports_label_coverage_and_shadow_limitations() -> None:
    paper = {
        "paper_id": "paper-a",
        "aux_status": "available",
        "aux_mapping_count": 3,
        "counts": {
            "tex_rows": 6,
            "definitive_links": 4,
            "label_relation:equal": 2,
            "label_relation:unequal": 1,
            "label_relation:unavailable": 1,
            "counterfactual_rejections": 1,
            "counterfactual_rejections_fuzzy": 1,
            "retained_equal_label_type_mismatches": 1,
        },
        "baseline": {
            "mapping_classifications": {
                "definitive_link": 4,
                "ordinary_statement_recovery": 1,
                "reference_alias": 1,
            },
            "body_repair_actions": {"keep": 2, "replace": 2},
            "statement_recoveries": 1,
            "final_statement_count": 5,
        },
        "counterfactual": {
            "mapping_classifications": {
                "definitive_link": 3,
                "ordinary_statement_recovery": 2,
                "reference_alias": 1,
            },
            "body_repair_actions": {"keep": 2, "replace": 1},
            "statement_recoveries": 2,
            "final_statement_count": 5,
        },
        "rejection_examples": [
            {
                "paper_id": "paper-a",
                "tex_index": 3,
                "tex_id": "tex-3",
            }
        ],
    }
    skipped = {
        "status": "skipped",
        "paper_id": "paper-b",
        "reason_type": "ValueError",
        "reason": "fixture failure",
    }

    report = aggregate_counterfactual(
        ({"status": "evaluated", "paper": paper}, skipped),
        compile_aux=True,
        requested_paper_count=2,
    )

    assert report["schema_version"] == COUNTERFACTUAL_SCHEMA_VERSION
    assert report["scope"]["evaluated_paper_count"] == 1
    assert report["scope"]["skipped_paper_count"] == 1
    assert report["scope"]["papers_with_aux_mappings"] == 1
    assert report["coverage"]["selected_link_label_coverage"] == 0.75
    assert report["coverage"]["retained_equal_label_type_mismatches"] == 1
    assert report["counterfactual"]["deltas"] == {
        "mapping_classifications": {
            "definitive_link": -1,
            "ordinary_statement_recovery": 1,
            "reference_alias": 0,
        },
        "body_repair_actions": {"keep": 0, "replace": -1},
        "statement_recoveries": 1,
        "mapped_tex_statements": 0,
        "unmapped_tex_statements": 0,
        "final_statements": 0,
    }
    assert report["baseline"]["mapping_classifications"]["reference_alias"] == 1
    assert report["counterfactual"]["statement_recoveries"] == 2
    assert report["policy"]["production_changed"] is True
    assert report["policy"]["reassignment_performed"] is True
    assert report["policy"]["statement_recovery_replayed"] is True


def test_counterfactual_does_not_treat_malformed_aux_output_as_a_label() -> None:
    assert _label_relation("0.1{section}.1", "0.1") == "noncanonical"
    assert _label_relation("7.8", "7.7") == "unequal"
    assert _label_relation("A", "a") == "equal"


def test_mapping_classification_separates_aliases_from_real_recoveries() -> None:
    result = cast(
        ReconciliationResult,
        SimpleNamespace(
            tex_to_final_index=((0, 0), (1, 1), (2, 2)),
            reference_recovery_decisions=(
                SimpleNamespace(target_tex_index=0, action="aliased"),
                SimpleNamespace(target_tex_index=2, action="admitted"),
            ),
            merged_row_recovery_decisions=(),
            link_decisions=(
                SimpleNamespace(
                    tex_id="tex-alias",
                    outcome="linked",
                    link_method="reference_recovery",
                ),
                SimpleNamespace(
                    tex_id="tex-ordinary",
                    outcome="unlinked",
                    link_method="definitive_alignment",
                ),
                SimpleNamespace(
                    tex_id="tex-admitted",
                    outcome="linked",
                    link_method="reference_recovery",
                ),
            ),
        ),
    )

    classifications = _mapping_classifications(result)

    assert classifications == {
        "reference_alias": 1,
        "ordinary_statement_recovery": 1,
        "reference_admitted": 1,
    }
    assert _statement_recoveries(classifications) == 2
