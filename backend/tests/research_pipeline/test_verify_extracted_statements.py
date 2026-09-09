from __future__ import annotations

import json

from research_pipeline.s02_tex_extract.verify_extracted_statements import (
    compare_extraction_counts,
)


def test_compare_extraction_counts_uses_discovered_statement_environments(
    tmp_path,
) -> None:
    data_dir = tmp_path / "data"
    paper_dir = data_dir / "1-100" / "paper-1"
    source_dir = paper_dir / "paper-1_source"
    source_dir.mkdir(parents=True)
    (source_dir / "main.tex").write_text(
        "\\newtheorem{teor}{Theorem}\n\\begin{teor}\\label{t:1}Body.\\end{teor}\n",
        encoding="utf-8",
    )
    (paper_dir / "statements.json").write_text(
        json.dumps(
            {
                "paper_id": "paper-1",
                "statements": [
                    {
                        "type": "theorem",
                        "label": "t:1",
                        "statement": "Body.",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    result = compare_extraction_counts(
        "paper-1", data_dir, verbose=False, paper_dir=paper_dir
    )

    assert result["status"] == "ok"
    assert result["raw_counts"] == {"theorem": 1}
    assert result["extracted_counts"] == {"theorem": 1}
    assert result["discrepancies"] == []
    assert result["source_statements"] == [
        {
            "type": "theorem",
            "label": "t:1",
            "statement": "\\label{t:1}Body.",
            "source_file_rel": "main.tex",
            "line_number": 2,
            "statement_span": [27, 65],
            "statement_line_span": [2, 2],
        }
    ]
    assert result["extracted_statements"] == [
        {"type": "theorem", "label": "t:1", "statement": "Body."}
    ]
