from __future__ import annotations

import csv
import json
from pathlib import Path

from doc_processing.research_pipeline.s01_ingest.select_open_license_math_papers import (
    select_open_license_math_papers,
)


def test_select_open_license_math_papers_enforces_license_provenance_boundary(
    tmp_path: Path,
    capsys,
) -> None:
    accepted_urls = (
        "http://creativecommons.org/publicdomain/zero/1.0/",
        "http://creativecommons.org/licenses/by/4.0/",
        "http://creativecommons.org/licenses/by-sa/4.0/",
    )
    records = [
        {
            "id": "primary",
            "title": "Primary\n  result",
            "doi": "10.1/primary",
            "categories": "math.AG cs.LG",
            "license": accepted_urls[0],
        },
        {
            "id": "secondary",
            "title": "Secondary result",
            "doi": None,
            "categories": "cs.LG math.PR",
            "license": accepted_urls[1],
        },
        {
            "id": "share-alike",
            "title": "Share alike",
            "categories": "math.OC",
            "license": accepted_urls[2],
        },
        {
            "id": "wrong-license-version",
            "title": "Rejected",
            "categories": "math.AG",
            "license": "http://creativecommons.org/licenses/by/3.0/",
        },
        {
            "id": "license-substring",
            "title": "Rejected suffix",
            "categories": "math.AG",
            "license": f"{accepted_urls[1]}extra",
        },
        {
            "id": "not-math",
            "title": "Physics only",
            "categories": "physics.optics cs.LG",
            "license": accepted_urls[1],
        },
    ]
    input_path = tmp_path / "snapshot.jsonl"
    input_path.write_text(
        "\n".join([json.dumps(records[0]), "{malformed", *map(json.dumps, records[1:])])
        + "\n",
        encoding="utf-8",
    )
    output_path = tmp_path / "manifest.csv"

    summary = select_open_license_math_papers(input_path, output_path)

    with output_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["id"] for row in rows] == ["primary", "secondary", "share-alike"]
    assert rows[0] == {
        "id": "primary",
        "title": "Primary   result",
        "doi": "10.1/primary",
        "license": accepted_urls[0],
    }
    assert [row["license"] for row in rows] == list(accepted_urls)
    assert summary.total_papers == 7
    assert summary.math_papers == 5
    assert summary.exported_papers == 3
    assert "Failed to parse line 2" in capsys.readouterr().out
