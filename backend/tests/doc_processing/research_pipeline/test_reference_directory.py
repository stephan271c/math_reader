from __future__ import annotations

import json

from doc_processing.research_pipeline.s05_postprocess.reference_files import (
    resolve_directory,
)


def test_resolve_directory_projects_shared_statement_fields(tmp_path) -> None:
    part_path = tmp_path / "paper_part_001.json"
    part_path.write_text(
        json.dumps(
            {
                "source_file": "paper_part_001.md",
                "model": "glm-5",
                "usage": {},
                "reasoning": [],
                "finish_reason": None,
                "raw_response_chars": 0,
                "response": [
                    {
                        "type": "Lemma",
                        "author_label": "1",
                        "system_number": "1",
                        "inferred": False,
                        "statement": "Lemma statement.",
                        "proof": None,
                        "equations": [],
                        "references": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    result = resolve_directory(tmp_path, link_equation_bboxes=False)

    statement = result["statements"][0]
    assert statement["references"] == []
    assert statement["used_by"] == []
    assert "part_file" not in statement
    assert "part_statement_index" not in statement


def test_resolve_directory_print_unresolved_omits_part_metadata(
    tmp_path, capsys
) -> None:
    part_path = tmp_path / "paper_part_001.json"
    part_path.write_text(
        json.dumps(
            {
                "source_file": "paper_part_001.md",
                "model": "glm-5",
                "usage": {},
                "reasoning": [],
                "finish_reason": None,
                "raw_response_chars": 0,
                "response": [
                    {
                        "type": "Theorem",
                        "author_label": "1",
                        "system_number": "1",
                        "inferred": False,
                        "statement": "Theorem statement.",
                        "proof": None,
                        "equations": [],
                        "references": [
                            {
                                "raw": "Lemma 99",
                                "kind": "absolute",
                                "citation": None,
                                "target": "99",
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    resolve_directory(tmp_path, print_unresolved=True, link_equation_bboxes=False)

    output = capsys.readouterr().out
    assert "idx=0" in output
    assert "raw='Lemma 99'" in output
    assert "part=" not in output
    assert "stmt_local=" not in output
