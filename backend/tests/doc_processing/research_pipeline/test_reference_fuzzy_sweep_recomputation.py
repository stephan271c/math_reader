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
                [{"raw": "Lemma 3.21", "kind": "absolute", "target": "3.21"}],
            )
        ]
    )
    profile = SweepProfile(70.0, 70.0, 70.0, 70.0, 6.0)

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
            sweep_reference_fuzzy_params,
            "consume_exact_matches",
            wraps=sweep_reference_fuzzy_params.consume_exact_matches,
        ) as sweep_exact,
        patch.object(
            audit_module,
            "consume_exact_matches",
            wraps=audit_module.consume_exact_matches,
        ) as audit_exact,
        patch.object(
            sweep_reference_fuzzy_params,
            "pair_same_locator_wrong_type",
            wraps=sweep_reference_fuzzy_params.pair_same_locator_wrong_type,
        ) as sweep_wrong_type,
        patch.object(
            audit_module,
            "pair_same_locator_wrong_type",
            wraps=audit_module.pair_same_locator_wrong_type,
        ) as audit_wrong_type,
        patch.object(
            sweep_reference_fuzzy_params,
            "build_locator_candidate_edge_views",
            wraps=sweep_reference_fuzzy_params.build_locator_candidate_edge_views,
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
    assert extract_refs.call_count == 1
    assert expand_entries.call_count == 2
    assert sweep_exact.call_count + audit_exact.call_count == 1
    assert sweep_wrong_type.call_count + audit_wrong_type.call_count == 1
    assert edge_views.call_count == 1
    assert rebuilt_edges.call_count == 0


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
