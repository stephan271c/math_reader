from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from doc_processing.research_pipeline.s06_analysis import (
    build_reference_gold_review_queue as queue,
)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_queue_artifact_covers_occurrences_links_and_unmatched_statements(
    monkeypatch, tmp_path: Path
) -> None:
    paper_id = "2012.40071"
    data_root = tmp_path / "data"
    statements_path = data_root / "1-100" / paper_id / "statements.json"
    _write_json(statements_path, {"statements": []})
    report_path = (
        tmp_path
        / "processed"
        / "1-100"
        / paper_id
        / "llm_output"
        / "GLM-5"
        / "verification_report.json"
    )
    matched = {
        "gold_index": 1,
        "gold_type": "theorem",
        "gold_label": "1",
        "gold_excerpt": "Gold theorem",
        "result": "matched",
        "best_same_type_candidate": {
            "global_index": 7,
            "part_file": "paper_part_001.json",
            "index_in_part": 0,
            "excerpt": "Candidate theorem",
        },
        "reference_comparison": {
            "reason": "reference_disagreement",
            "missing_signatures": [
                {
                    "signature": {
                        "category": "target_statement",
                        "key": "theorem:1",
                    },
                    "count": 2,
                }
            ],
            "extra_signatures": [
                {
                    "signature": {
                        "category": "target_statement",
                        "key": "lemma:2",
                    },
                    "count": 1,
                }
            ],
        },
    }
    unmatched = {
        "gold_index": 2,
        "gold_type": "lemma",
        "gold_label": "2",
        "gold_excerpt": "Unmatched lemma",
        "result": "missing",
        "reason": "no_candidate",
    }
    _write_json(
        report_path,
        {
            "paper_id": paper_id,
            "reference_analysis": {"status": "ok"},
            "matches": [matched, unmatched],
        },
    )
    _write_json(report_path.parent / "resolved_statements.json", {"statements": []})

    gold_statements = [
        SimpleNamespace(
            references=[{"raw": "Theorem 1"}],
            statement_type="theorem",
            label="1",
            content_raw="Gold theorem",
        ),
        SimpleNamespace(
            references=[{"raw": "Theorem 1"}],
            statement_type="lemma",
            label="2",
            content_raw="Unmatched lemma",
        ),
    ]
    monkeypatch.setattr(queue, "find_statements_file", lambda *_: statements_path)
    monkeypatch.setattr(
        queue, "load_gold_paper", lambda *_: SimpleNamespace(statements=gold_statements)
    )
    monkeypatch.setattr(
        queue,
        "_resolved_statement_maps",
        lambda *_: ({7: {}}, {}, {}),
    )
    monkeypatch.setattr(
        queue,
        "_gold_reference_details",
        lambda *_: {
            "mention_raw": {
                "target_statement|theorem:1": [
                    ("Theorem 1", "absolute"),
                    ("Theorem 1 again", "absolute"),
                ]
            },
            "link_raw": {
                "gold-link": [("Theorem 1", "absolute")],
                "shared-link": [("Theorem 1", "absolute")],
            },
            "unavailable": [],
        },
    )
    monkeypatch.setattr(
        queue,
        "_predicted_reference_details",
        lambda *_args, **_kwargs: {
            "mention_raw": {"target_statement|lemma:2": [("Lemma 2", "absolute")]},
            "link_raw": {
                "predicted-link": [("Lemma 2", "absolute")],
                "shared-link": [("Lemma 2", "absolute")],
            },
        },
    )

    first = queue.build_queue_rows(
        data_root=data_root,
        report_paths=[report_path],
        resolved_report_name="resolved_statements.json",
    )
    second = queue.build_queue_rows(
        data_root=data_root,
        report_paths=[report_path],
        resolved_report_name="resolved_statements.json",
    )

    assert first == second
    assert [row["case_kind"] for row in first] == [
        "missing_mention",
        "missing_mention",
        "extra_mention",
        "missing_link",
        "extra_link",
        "statement_unmatched",
    ]
    assert len({row["case_id"] for row in first}) == len(first)
    assert all(tuple(row) == queue.QUEUE_FIELDS for row in first)


def test_queue_output_preserves_reviewed_labels_and_adds_new_stubs(
    tmp_path: Path,
) -> None:
    output = tmp_path / "run"
    first = queue._make_row(
        base={
            "paper_id": "paper",
            "bucket": "1-100",
            "gold_statement_index": 1,
            "gold_statement_type": "theorem",
            "gold_statement_label": "1",
            "statement_match_result": "matched",
            "candidate_global_index": 1,
            "candidate_part_file": "part.json",
            "candidate_index_in_part": 0,
            "gold_statement_excerpt": "Gold",
            "candidate_statement_excerpt": "Candidate",
            "label": "",
            "reviewer": "",
            "notes": "",
            "updated_at_utc": "",
        },
        paper_id="paper",
        case_kind="missing_link",
        diagnostic_reason="missing_link",
        occurrence=1,
        gold_link_signature="link-1",
    )
    queue.write_queue_outputs([first], output)
    labels_path = output / "train_review_labels.csv"
    with labels_path.open(newline="", encoding="utf-8") as handle:
        reviewed = list(csv.DictReader(handle))
    reviewed[0].update(
        label="gold_correct_llm_wrong_link",
        reviewer="reviewer-a",
        updated_at_utc="2026-07-26T12:00:00Z",
    )
    with labels_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=queue.QUEUE_FIELDS)
        writer.writeheader()
        writer.writerows(reviewed)

    second = {**first, "case_id": "new-case", "gold_link_signature": "link-2"}
    queue.write_queue_outputs([first, second], output)

    with labels_path.open(newline="", encoding="utf-8") as handle:
        labels = list(csv.DictReader(handle))
    assert labels[0]["label"] == "gold_correct_llm_wrong_link"
    assert labels[0]["reviewer"] == "reviewer-a"
    assert labels[1]["case_id"] == "new-case"
    assert labels[1]["label"] == ""
    assert tuple(labels[1]) == queue.QUEUE_FIELDS
