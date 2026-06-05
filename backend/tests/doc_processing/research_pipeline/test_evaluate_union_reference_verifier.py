from __future__ import annotations

from pathlib import Path

from doc_processing.references.resolver import (
    build_equation_statement_registry,
    build_statement_registry,
    resolve_references,
)
from doc_processing.research_pipeline.s06_analysis.evaluate_union_reference_verifier import (
    _build_union_statements,
    _copy_resolved_references_by_index,
    _resolved_data_from_union_statements,
)
from doc_processing.statement_verifier.types import Candidate


def test_union_reference_verifier_uses_resolved_programmatic_references() -> None:
    resolved_payload = {
        "statements": [
            {
                "index": 0,
                "part_file": "paper_part_001.json",
                "part_statement_index": 0,
                "type": "Lemma",
                "author_label": "1",
                "system_number": "1",
                "inferred": False,
                "statement": "Lemma statement.",
                "proof": None,
                "equations": [],
                "references": [],
            },
            {
                "index": 1,
                "part_file": "paper_part_001.json",
                "part_statement_index": 1,
                "type": "Theorem",
                "author_label": "2",
                "system_number": "2",
                "inferred": False,
                "statement": "The theorem statement.",
                "proof": "By Lemma 1.",
                "equations": [],
                "references": [],
                "programmatic_references": [
                    {
                        "raw": "Lemma 1",
                        "kind": "absolute",
                        "citation": None,
                        "target": "1",
                        "source_field": "proof",
                    }
                ],
            },
        ]
    }
    candidates = [
        Candidate(
            global_index=7,
            statement_type="Theorem",
            statement_raw="The theorem statement.",
            statement_norm="the theorem statement",
            tokens=frozenset({"the", "theorem", "statement"}),
            norm_len=21,
            part_file="paper_part_001.json",
            part_number=1,
            index_in_part=1,
        )
    ]

    statements, _stats = _build_union_statements(resolved_payload)
    resolution = resolve_references(
        statements,
        build_statement_registry(statements),
        build_equation_statement_registry(statements),
        bbox_index=None,
        link_equation_bboxes=False,
        bbox_near_window=40,
        bbox_global_fallback=True,
        bbox_anchor_topk=3,
    )
    _copy_resolved_references_by_index(
        evaluation_statements=statements,
        resolved_statements=resolution.statements,
    )

    resolved_data = _resolved_data_from_union_statements(
        statements=statements,
        candidates=candidates,
        report_path=Path("resolved_statements.json"),
    )

    source_statement = resolved_data["candidate_global_to_statement"][7]
    assert source_statement["part_file"] == "paper_part_001.json"
    assert source_statement["part_statement_index"] == 1
    assert source_statement["references"] == [
        {
            "raw": "Lemma 1",
            "kind": "absolute",
            "citation": None,
            "target": "1",
            "source_field": "proof",
            "resolved_index": 0,
            "resolved_type": "Lemma",
            "resolution_method": "absolute_target_registry",
            "resolution_confidence": "high",
            "analysis_status": "success",
        }
    ]
