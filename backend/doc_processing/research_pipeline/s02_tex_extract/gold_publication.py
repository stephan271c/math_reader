"""Trusted admission and atomic publication for stage-02 TeX gold artifacts."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile
from typing import Literal

from doc_processing.latex_utils.statements.normalization import normalize_statement_text
from doc_processing.tex_source import TexExtractionResult

from .legacy_serialization import LegacyPayload


GoldIneligibilityReason = Literal[
    "extraction_not_available",
    "no_statements",
    "statement_position_contradiction",
]


@dataclass(frozen=True, slots=True)
class GoldEligibility:
    eligible: bool
    reasons: tuple[GoldIneligibilityReason, ...] = ()

    def __post_init__(self) -> None:
        if self.eligible == bool(self.reasons):
            raise ValueError("gold eligibility must agree with its reasons")


@dataclass(frozen=True, slots=True)
class GoldMembershipComparison:
    old_count: int
    new_count: int
    shared_count: int
    old_only_count: int
    new_only_count: int


def assess_gold_eligibility(result: TexExtractionResult) -> GoldEligibility:
    reasons: list[GoldIneligibilityReason] = []
    if result.status != "available":
        reasons.append("extraction_not_available")
    if not result.statements:
        reasons.append("no_statements")

    positioned = [
        statement
        for statement in result.statements
        if statement.document_position is not None
    ]
    typed_positions = [statement.document_position for statement in positioned]
    if any(
        previous >= current
        for previous, current in zip(typed_positions, typed_positions[1:], strict=False)
    ):
        reasons.append("statement_position_contradiction")
    occurrence_counts = Counter(result.source_occurrences)
    if any(
        statement.span.source_file not in occurrence_counts
        or statement.document_position is None
        or statement.document_position.source_occurrence
        >= occurrence_counts[statement.span.source_file]
        for statement in positioned
    ):
        reasons.append("statement_position_contradiction")
    return GoldEligibility(not reasons, tuple(dict.fromkeys(reasons)))


def stage_gold_payload(output_path: Path, payload: LegacyPayload) -> Path:
    """Durably stage one candidate beside its eventual atomic destination."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    stage_path = output_path.with_name("statements.staged.json")
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_path.parent,
            prefix=".statements-stage-",
            suffix=".json",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, stage_path)
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise
    return stage_path


def publish_staged_gold(stage_path: Path, output_path: Path) -> None:
    if stage_path.parent != output_path.parent:
        raise ValueError("gold stage and destination must share a directory")
    os.replace(stage_path, output_path)


def _gold_membership(payload: object) -> Counter[tuple[str, str]] | None:
    if not isinstance(payload, dict):
        return None
    statements = payload.get("statements")
    if not isinstance(statements, list):
        return None
    rows: list[tuple[str, str]] = []
    for statement in statements:
        if not isinstance(statement, dict):
            return None
        statement_type = statement.get("type")
        statement_text = statement.get("statement")
        if not isinstance(statement_type, str) or not isinstance(statement_text, str):
            return None
        rows.append((statement_type, normalize_statement_text(statement_text)))
    return Counter(rows)


def compare_gold_membership(
    previous: object | None,
    candidate: LegacyPayload,
) -> GoldMembershipComparison | None:

    old = _gold_membership(previous)
    new = _gold_membership(candidate)
    if old is None or new is None:
        return None
    shared = old & new
    return GoldMembershipComparison(
        old_count=old.total(),
        new_count=new.total(),
        shared_count=shared.total(),
        old_only_count=(old - new).total(),
        new_only_count=(new - old).total(),
    )


def is_usable_gold_payload(payload: object) -> bool:
    """Return whether persisted JSON has the minimum membership contract."""

    return _gold_membership(payload) is not None


__all__ = [
    "GoldEligibility",
    "GoldMembershipComparison",
    "assess_gold_eligibility",
    "compare_gold_membership",
    "is_usable_gold_payload",
    "publish_staged_gold",
    "stage_gold_payload",
]
