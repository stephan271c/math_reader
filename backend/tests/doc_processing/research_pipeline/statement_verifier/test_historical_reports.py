from __future__ import annotations

import json
from pathlib import Path

import pytest

from doc_processing.research_pipeline.s06_analysis.statement_verifier.historical_reports import (
    read_historical_verifier_report,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.v2 import (
    RECALL_FIRST_2026_POLICY_ID,
    STRONG_FIRST_2026_POLICY_ID,
    historical_checkpoint_by_id,
)


FIXTURE = Path(__file__).with_name("legacy_2026_report_golden.json")


def test_frozen_legacy_report_is_readable_only_as_historical_evidence() -> None:
    report = read_historical_verifier_report(FIXTURE)

    assert report.paper_id == "9999.1387"
    assert report.status == "pass"
    assert report.execution == "read_only_historical_artifact"
    assert report.adapter_version == "historical-legacy-report-reader-v1"
    assert not hasattr(report, "settings")
    assert not hasattr(report, "profile_id")


def test_modern_report_cannot_enter_the_historical_adapter(tmp_path: Path) -> None:
    path = tmp_path / "modern.json"
    path.write_text(
        '{"schema_version":"statement-verifier-report-v5","config":{"mode":"modern"}}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="not historical"):
        read_historical_verifier_report(path)


@pytest.mark.parametrize(
    ("schema_version", "policy_id"),
    [
        ("statement-verifier-report-v3", RECALL_FIRST_2026_POLICY_ID),
        ("statement-verifier-report-v2", STRONG_FIRST_2026_POLICY_ID),
    ],
)
def test_frozen_versioned_reports_are_read_only_historical_artifacts(
    tmp_path: Path, schema_version: str, policy_id: str
) -> None:
    checkpoint = historical_checkpoint_by_id(policy_id)
    path = tmp_path / f"{policy_id}.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": schema_version,
                "policy_id": policy_id,
                "paper_id": "9999.1",
                "status": "pass",
                "summary": {},
                "matches": [],
                "config": {
                    "profile_id": policy_id,
                    "semantic_sha256": checkpoint.semantic_sha256,
                },
            }
        ),
        encoding="utf-8",
    )

    report = read_historical_verifier_report(path)

    assert report.execution == "read_only_historical_artifact"
    assert not hasattr(report, "settings")


def test_unknown_historical_identity_is_rejected_clearly(tmp_path: Path) -> None:
    path = tmp_path / "unknown.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": "statement-verifier-report-v2",
                "policy_id": "unknown-profile",
                "config": {
                    "profile_id": "unknown-profile",
                    "semantic_sha256": "0" * 64,
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unknown schema/profile identity"):
        read_historical_verifier_report(path)
