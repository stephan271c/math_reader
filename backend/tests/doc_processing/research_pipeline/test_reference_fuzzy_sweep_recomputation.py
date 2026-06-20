from __future__ import annotations

import argparse
import json

from unittest.mock import patch

from doc_processing.research_pipeline.s05_postprocess.programmatic_reference_audit import (
    audit as audit_module,
)
from doc_processing.research_pipeline.s05_postprocess.programmatic_reference_audit import (
    locator_matching,
)
from doc_processing.research_pipeline.s06_analysis import sweep_reference_fuzzy_params
from doc_processing.research_pipeline.s06_analysis import sweep_reference_fuzzy_weights
from doc_processing.research_pipeline.s06_analysis.sweep_reference_fuzzy_params import (
    ResolvedReport,
    SweepProfile,
    evaluate_profile,
    run_sweep,
)


def _report(statements: list[dict]) -> ResolvedReport:
    return ResolvedReport(
        paper_id="9999.12345",
        path="/tmp/9999.12345/resolved_statements.json",
        statements=statements,
    )


def _statement(proof: str, references: list[dict]) -> dict:
    return {
        "index": 0,
        "type": "Remark",
        "author_label": "R1",
        "system_number": "R1",
        "statement": "A remark.",
        "proof": proof,
        "part_file": "9999.12345_part_001.json",
        "part_statement_index": 0,
        "references": references,
    }


def test_profile_evaluation_reuses_statement_reference_matching_work() -> None:
    report = _report(
        [
            _statement(
                "By Lemma 3.20 we conclude.",
                [
                    {
                        "raw": "Lemma 3.21",
                        "kind": "absolute",
                        "citation": None,
                        "target": "3.21",
                    }
                ],
            )
        ]
    )
    profile = SweepProfile(70.0, 70.0, 70.0, 70.0, 6.0)
    statement = report.statements[0]
    _, direct_audit = audit_module.audit_references_for_statement(
        statement,
        statement["references"],
        profile.fuzzy_config(),
    )

    with (
        patch.object(
            sweep_reference_fuzzy_params,
            "extract_programmatic_references",
            wraps=sweep_reference_fuzzy_params.extract_programmatic_references,
        ) as extract_refs,
        patch.object(
            sweep_reference_fuzzy_params,
            "expand_comparable_entries",
            wraps=sweep_reference_fuzzy_params.expand_comparable_entries,
        ) as expand_entries,
        patch.object(
            audit_module,
            "consume_exact_matches",
            wraps=audit_module.consume_exact_matches,
        ) as audit_exact,
        patch.object(
            audit_module,
            "pair_same_locator_wrong_type",
            wraps=audit_module.pair_same_locator_wrong_type,
        ) as audit_wrong_type,
        patch.object(
            audit_module,
            "_build_locator_candidate_edge_views",
            wraps=audit_module._build_locator_candidate_edge_views,
        ) as edge_views,
        patch.object(
            locator_matching,
            "build_locator_candidate_edges",
            wraps=locator_matching.build_locator_candidate_edges,
        ) as rebuilt_edges,
    ):
        row, review_rows, _ = evaluate_profile([report], profile, labels={})

    assert row["same_type_wrong_locator_total"] == 1
    assert review_rows
    for key in sweep_reference_fuzzy_params.SUMMARY_KEYS:
        assert row[key] == direct_audit[key]
    assert review_rows[0]["case_kind"] == "false_positive"
    assert review_rows[0]["current_result"] == "same_type_wrong_locator"
    assert review_rows[0]["structured_identity"] == "statement:lemma|3.21"
    assert review_rows[0]["programmatic_identity"] == "statement:lemma|3.20"
    assert extract_refs.call_count == 1
    assert expand_entries.call_count == 2
    assert audit_exact.call_count == 1
    assert audit_wrong_type.call_count == 1
    assert edge_views.call_count == 1
    assert rebuilt_edges.call_count == 0
    assert not hasattr(audit_module, "audit_prepared_comparable_reference_entries")


def test_one_sided_review_rows_keep_entry_details() -> None:
    report = _report(
        [
            _statement(
                "By Proposition 4.2 we conclude.",
                [
                    {
                        "raw": "Lemma 9.1",
                        "kind": "absolute",
                        "citation": None,
                        "target": "9.1",
                    }
                ],
            )
        ]
    )
    profile = SweepProfile(78.0, 72.0, 88.0, 82.0, 8.0)

    _, review_rows, _ = evaluate_profile([report], profile, labels={})

    rows_by_kind = {row["case_kind"]: row for row in review_rows}
    structured_row = rows_by_kind["structured_only_unmatched"]
    programmatic_row = rows_by_kind["programmatic_only_unmatched"]
    assert structured_row["unmatched_side"] == "structured"
    assert structured_row["structured_identity"] == "statement:lemma|9.1"
    assert structured_row["structured_type"] == "lemma"
    assert structured_row["structured_locator"] == "9.1"
    assert structured_row["structured_raw"] == "Lemma 9.1"
    assert structured_row["programmatic_identity"] == ""
    assert programmatic_row["unmatched_side"] == "programmatic"
    assert programmatic_row["programmatic_identity"] == "statement:proposition|4.2"
    assert programmatic_row["programmatic_type"] == "proposition"
    assert programmatic_row["programmatic_locator"] == "4.2"
    assert programmatic_row["programmatic_raw"] == "Proposition 4.2"
    assert programmatic_row["programmatic_source_field"] == "proof"
    assert programmatic_row["structured_identity"] == ""


def test_baseline_sweep_reuses_accepted_lookup_from_baseline_evaluation(
    tmp_path,
) -> None:
    report_dir = tmp_path / "processed" / "9999.12345" / "llm_output" / "GLM-5"
    report_dir.mkdir(parents=True)
    (report_dir / "resolved_statements.json").write_text(
        json.dumps(
            {
                "statements": [
                    _statement(
                        "By Lemma 3.20 we conclude.",
                        [
                            {
                                "raw": "Lemma 3.21",
                                "kind": "absolute",
                                "citation": None,
                                "target": "3.21",
                            }
                        ],
                    )
                ]
            }
        ),
        encoding="utf-8",
    )

    with patch.object(
        sweep_reference_fuzzy_params,
        "_evaluate_statement_for_review",
        wraps=sweep_reference_fuzzy_params._evaluate_statement_for_review,
    ) as evaluate_statement:
        run_sweep(
            argparse.Namespace(
                run_id="run1",
                output_root=tmp_path / "out",
                labels_csv=None,
                model="GLM-5",
                report_name="resolved_statements.json",
                processed_dir=tmp_path / "processed",
                limit_reports=None,
                ambig_min_composite_values="78",
                ambig_min_edit_values="72",
                high_min_composite_values="88",
                high_min_edit_values="82",
                margin_min_values="8",
                max_profiles=None,
                workers=1,
            )
        )

    assert evaluate_statement.call_count == 1


def test_weight_sweep_reuses_fixed_baseline_evaluation() -> None:
    report = _report(
        [
            _statement(
                "By Lemma 3.20 we conclude.",
                [
                    {
                        "raw": "Lemma 3.21",
                        "kind": "absolute",
                        "citation": None,
                        "target": "3.21",
                    }
                ],
            )
        ]
    )
    baseline = sweep_reference_fuzzy_weights._fixed_recommended_baseline_profile()

    with (
        patch.object(
            sweep_reference_fuzzy_weights,
            "evaluate_profile_with_accepted_lookup",
            wraps=sweep_reference_fuzzy_weights.evaluate_profile_with_accepted_lookup,
        ) as evaluate_with_lookup,
        patch.object(
            sweep_reference_fuzzy_weights,
            "evaluate_profile",
            wraps=sweep_reference_fuzzy_weights.evaluate_profile,
        ) as evaluate_plain,
    ):
        rows, accepted_by_config, review_rows = (
            sweep_reference_fuzzy_weights._evaluate_profiles(
                split="train",
                reports=[report],
                labels={},
                profiles=[baseline],
                workers=1,
            )
        )

    assert len(rows) == 1
    assert rows[0]["config_id"] == baseline.config_id
    assert accepted_by_config[baseline.config_id]
    assert review_rows
    baseline_pair_rows = [
        row
        for row in review_rows
        if row.get("structured_identity") and row.get("programmatic_identity")
    ]
    assert baseline_pair_rows
    assert (
        baseline_pair_rows[0]["baseline_result"]
        == baseline_pair_rows[0]["current_result"]
    )
    assert evaluate_with_lookup.call_count == 1
    assert evaluate_plain.call_count == 0
