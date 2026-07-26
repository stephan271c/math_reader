from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import pytest

from doc_processing.references.equation_link import (
    EquationGeometryResolution,
    EquationLink,
    EquationSemanticResolution,
)
from doc_processing.research_pipeline.s06_analysis.equation_resolution_audit import (
    QUEUE_FIELDS,
    build_equation_review_queue,
    evaluate_equation_review_rows,
    main,
)


def test_review_queue_separates_semantic_and_geometry_tasks() -> None:
    equation_link = EquationLink.linked_statement(
        equation_labels=["4"],
        search_mode="owner_region_then_structural_global",
        semantic_resolution=EquationSemanticResolution(
            status="resolved_owner",
            method="tex_aux_equation_owner",
            owner_statement_index=0,
            target_identity={"target_id": "eq-4"},
            alternatives=({"owner_statement_index": 2},),
        ),
        geometry_resolution=EquationGeometryResolution(
            exactness="owner_region",
            method="owner_region_marker_omitted",
            owner_regions=(
                {
                    "page_index": 1,
                    "bbox_2d": [0, 0, 10, 10],
                    "coordinate_space": "pdf_page",
                    "region_role": "proof_pdf_regions",
                },
            ),
            marker_omitted=True,
        ),
    ).to_payload()
    statements = [
        {"index": 0, "references": []},
        {
            "index": 1,
            "pdf_regions": [
                {
                    "page_index": 2,
                    "bbox_2d": [0, 0, 10, 10],
                    "coordinate_space": "pdf_page",
                }
            ],
            "references": [
                {
                    "raw": "the previous Equation (4)",
                    "equation_reference": True,
                    "equation_link": equation_link,
                }
            ],
        },
    ]

    rows = build_equation_review_queue(statements, paper_id="paper-1")

    assert [row["task"] for row in rows] == ["semantic_owner", "geometry"]
    assert rows[0]["label_shape"] == "simple"
    assert rows[0]["predicted_parse"] is True
    assert rows[0]["owner_relation"] == "previous_statement"
    assert rows[0]["repeated_label"] is True
    assert rows[0]["tex_available"] is True
    assert rows[1]["proof_ownership"] is True
    assert rows[1]["predicted_geometry_status"] == "resolved"
    assert rows[1]["marker_state"] == "omitted"
    assert rows[1]["page_distance"] == 1


def test_review_metrics_keep_owner_and_geometry_axes_independent() -> None:
    rows = [
        {
            "task": "semantic_owner",
            "gold_is_equation": "true",
            "predicted_parse": True,
            "predicted_semantic_status": "resolved_owner",
            "gold_owner_statement_index": "2",
            "predicted_owner_statement_index": "2",
            "predicted_owner_candidates": "[2, 3]",
            "gold_owner_in_candidates": "true",
            "severe_error": "",
        },
        {
            "task": "geometry",
            "predicted_geometry_status": "resolved",
            "gold_exact_bbox_correct": "false",
            "gold_geometry_acceptable": "true",
            "severe_error": "source_mention_selected",
        },
    ]

    metrics = evaluate_equation_review_rows(rows)

    assert metrics["parse"]["precision"] == 1.0
    assert metrics["semantic_owner"]["top1_accuracy"] == 1.0
    assert metrics["semantic_owner"]["candidate_recall"] == 1.0
    assert metrics["geometry"]["exact_bbox_accuracy"] == 0.0
    assert metrics["geometry"]["acceptable_region_coverage"] == 1.0
    assert metrics["severe_errors"]["source_mention_selected"] == 1
    assert metrics["predicted_status_counts"] == {
        "semantic": {"resolved_owner": 1},
        "geometry": {"resolved": 1},
    }


def test_review_queue_includes_unparsed_candidates_for_recall_labeling() -> None:
    rows = build_equation_review_queue(
        [
            {
                "index": 0,
                "references": [{"raw": "(4)", "kind": "absolute", "target": None}],
            }
        ],
        paper_id="paper-1",
    )

    assert len(rows) == 2
    assert rows[0]["predicted_parse"] is False
    assert rows[0]["predicted_semantic_status"] == "not_parsed"


def test_nonempty_review_queue_cli_serializes_the_declared_csv_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    equation_link = EquationLink(
        equation_labels=("4",),
        search_mode="owner_region_then_structural_global",
        semantic_resolution=EquationSemanticResolution(
            status="unresolved",
            method="semantic_owner_not_found",
        ),
        geometry_resolution=EquationGeometryResolution(
            exactness="inferred_bbox",
            method="near_bbox_paren_text_mention_preceding",
            bbox_refs=({"global_block_index": 7},),
            status="suggested",
        ),
    )
    input_path = tmp_path / "resolved.json"
    output_path = tmp_path / "queue.csv"
    input_path.write_text(
        json.dumps(
            {
                "document_id": "paper-1",
                "statements": [
                    {
                        "index": 0,
                        "references": [
                            {
                                "raw": "Equation (4)",
                                "equation_reference": True,
                                "equation_link": equation_link.to_payload(),
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys, "argv", ["equation-audit", str(input_path), str(output_path)]
    )

    main()

    with output_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    assert tuple(reader.fieldnames or ()) == QUEUE_FIELDS
    assert len(rows) == 2
    assert rows[0]["predicted_geometry_status"] == "suggested"
