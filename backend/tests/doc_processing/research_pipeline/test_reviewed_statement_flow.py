from __future__ import annotations

import json
from pathlib import Path

from doc_processing.research_pipeline.s06_analysis.statement_verifier.engine import (
    verify_paper,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.io import (
    load_candidates,
    load_gold_paper,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.policy_eval import (
    LoadedPaper,
    Profile,
    evaluate_profile,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.types import (
    ThresholdConfig,
)
from doc_processing.research_pipeline.s06_analysis.sweep_statement_fuzzy_params import (
    LabelRecord,
    build_case_id,
    compute_labeled_metrics,
)


def test_reviewed_raw_to_report_flow_has_fixed_provenance(
    tmp_path: Path, paper_artifacts
) -> None:
    paper_id = "2012.40071"
    data_root = tmp_path / "data"
    processed_root = tmp_path / "processed"
    statements_path = data_root / "1-100" / paper_id / "statements.json"
    statements_path.parent.mkdir(parents=True)
    statements_path.write_text(
        json.dumps(
            {
                "paper_id": paper_id,
                "statements": [
                    {
                        "type": "Theorem",
                        "label": "1",
                        "line_number": 12,
                        "statement": "Every compact example has a finite cover.",
                        "references": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    model_dir = processed_root / "1-100" / paper_id / "llm_output" / "GLM-5"
    paper_artifacts.write_canonical_llm_part(
        model_dir,
        f"{paper_id}_part_001.json",
        [
            {
                "type": "Theorem",
                "author_label": "1",
                "system_number": "1",
                "inferred": False,
                "statement": "Every compact example has a finite cover.",
                "proof": None,
                "equations": [],
                "references": [],
            }
        ],
    )

    gold = load_gold_paper(statements_path)
    candidates, errors, file_count, warnings = load_candidates([model_dir])
    assert errors == [] and warnings == [] and file_count == 1
    case_id = build_case_id(paper_id, 1, candidates[0].global_index)
    labels = {
        case_id: LabelRecord(
            case_id=case_id,
            paper_id=paper_id,
            gold_index=1,
            candidate_global_index=candidates[0].global_index,
            label="correct_match",
        )
    }
    reviewed_metrics = compute_labeled_metrics(labels, {case_id})
    policy = evaluate_profile(
        [
            LoadedPaper(
                paper_id=paper_id,
                gold=list(gold.statements),
                candidates=candidates,
                output_files=file_count,
                skipped_candidates=0,
            )
        ],
        Profile(
            name="reviewed",
            strictness="balanced",
            accept_covered=True,
            reorder_recovery=True,
        ),
        lookahead=10,
        selection="earliest_acceptable",
        include_diagnostics=True,
    )
    verification = verify_paper(
        paper_id,
        statements_path,
        processed_root,
        ThresholdConfig.from_preset("balanced"),
        lookahead=10,
        report_name="verification_report.json",
        accept_covered=True,
        reorder_recovery=True,
        model="GLM-5",
    )
    final_report = {
        "schema_version": 1,
        "generated_at_utc": "2026-07-26T12:00:00Z",
        "provenance": {
            "paper_id": paper_id,
            "model": "GLM-5",
            "random_seed": 20260523,
            "label_case_ids": [case_id],
        },
        "reviewed_metrics": reviewed_metrics.to_summary_fields(),
        "policy_summary": policy["summary"],
        "verification": verification,
    }

    assert final_report["reviewed_metrics"]["labeled_f1"] == 1.0
    assert final_report["policy_summary"]["pass"] == 1
    assert final_report["verification"]["status"] == "pass"
    assert final_report["provenance"] == {
        "paper_id": paper_id,
        "model": "GLM-5",
        "random_seed": 20260523,
        "label_case_ids": [case_id],
    }
