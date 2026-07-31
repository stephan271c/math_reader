"""Read-only adapters for frozen statement-verifier report artifacts."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Literal

from .v2 import (
    HISTORICAL_CHECKPOINTS,
    PRODUCTION_BASELINE_POLICY_ID,
    RECALL_FIRST_2026_POLICY_ID,
    STRONG_FIRST_2026_POLICY_ID,
)


HISTORICAL_VERIFIER_REPORT_ADAPTER_VERSION = "historical-legacy-report-reader-v1"
_HISTORICAL_REPORT_SCHEMAS = {
    RECALL_FIRST_2026_POLICY_ID: "statement-verifier-report-v3",
    STRONG_FIRST_2026_POLICY_ID: "statement-verifier-report-v2",
}
_HISTORICAL_SEMANTIC_HASHES = {
    checkpoint.policy_id: checkpoint.semantic_sha256
    for checkpoint in HISTORICAL_CHECKPOINTS
    if checkpoint.semantic_sha256 is not None
}


@dataclass(frozen=True, slots=True)
class HistoricalVerifierReport:
    """A labeled observation of a legacy report, never modern run settings."""

    paper_id: str
    status: str
    summary: dict[str, Any]
    matches: tuple[dict[str, Any], ...]
    historical_config: dict[str, Any]
    adapter_version: str = HISTORICAL_VERIFIER_REPORT_ADAPTER_VERSION
    execution: Literal["read_only_historical_artifact"] = (
        "read_only_historical_artifact"
    )


def read_historical_verifier_report(path: Path) -> HistoricalVerifierReport:
    """Read the frozen legacy shape without translating it into modern policy."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("historical verifier report must be a JSON object")
    raw_config = payload.get("config")
    schema_version = payload.get("schema_version")
    policy_id = payload.get("policy_id")
    if policy_id == PRODUCTION_BASELINE_POLICY_ID or (
        isinstance(raw_config, dict) and raw_config.get("mode") == "modern"
    ):
        raise ValueError("modern verifier reports are not historical artifacts")
    if schema_version is not None:
        if not isinstance(schema_version, str) or not isinstance(policy_id, str):
            raise ValueError(
                "historical verifier report has an unknown schema/profile identity"
            )
        expected_schema = _HISTORICAL_REPORT_SCHEMAS.get(policy_id)
        expected_hash = _HISTORICAL_SEMANTIC_HASHES.get(policy_id)
        config_profile = (
            raw_config.get("profile_id") if isinstance(raw_config, dict) else None
        )
        config_hash = (
            raw_config.get("semantic_sha256") if isinstance(raw_config, dict) else None
        )
        if (
            schema_version != expected_schema
            or config_profile != policy_id
            or config_hash != expected_hash
        ):
            raise ValueError(
                "historical verifier report has an unknown schema/profile identity: "
                f"schema={schema_version!r}, policy={policy_id!r}, "
                f"profile={config_profile!r}"
            )
    paper_id = payload.get("paper_id")
    status = payload.get("status")
    summary = payload.get("summary")
    matches = payload.get("matches")
    config = payload.get("config")
    if (
        not isinstance(paper_id, str)
        or not isinstance(status, str)
        or not isinstance(summary, dict)
        or not isinstance(matches, list)
        or not all(isinstance(item, dict) for item in matches)
        or not isinstance(config, dict)
    ):
        raise ValueError("historical verifier report has an invalid legacy shape")
    return HistoricalVerifierReport(
        paper_id=paper_id,
        status=status,
        summary=dict(summary),
        matches=tuple(dict(item) for item in matches),
        historical_config=dict(config),
    )


__all__ = [
    "HISTORICAL_VERIFIER_REPORT_ADAPTER_VERSION",
    "HistoricalVerifierReport",
    "read_historical_verifier_report",
]
