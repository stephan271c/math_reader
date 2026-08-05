"""Private mutable rows shared by reconciliation phases."""

from __future__ import annotations

from dataclasses import dataclass

from doc_processing.extraction.parts import FlattenedStatement
from doc_processing.extraction.statement_location import (
    CanonicalStatementLocation,
    StatementRowLocationResult,
)
from doc_processing.matching.content import ContentMatchScores, PreparedStatementContent
from doc_processing.text_spans import TextSpan
from doc_processing.tex_source.contracts import TexStatement

from .location import OcrLocationDecision
from .statement_body_repair import StatementBodyRepairDecision
from .statement_linker import StatementLinkDecision, StatementLinkIdentityConflict
from .statement_identity import StatementIdentityDecision


@dataclass(slots=True)
class _LlmRow:
    position: int
    payload: FlattenedStatement
    normalized: PreparedStatementContent
    canonical_type: str | None
    location: CanonicalStatementLocation | None
    location_result: StatementRowLocationResult | None = None
    tex_index: int | None = None

    @property
    def stable_id(self) -> str:
        return f"{self.payload.part_file}#{self.payload.part_statement_index}"

    @property
    def span(self) -> TextSpan | None:
        return self.location.span if self.location is not None else None


@dataclass(slots=True)
class _TexRow:
    position: int
    statement: TexStatement
    matching_text: str
    display_text: str | None
    display_status: str | None
    normalized: PreparedStatementContent
    decision: _StatementState
    link_decision: StatementLinkDecision | None = None
    rejected_identity_conflicts: tuple[StatementLinkIdentityConflict, ...] = ()
    recovery_span: TextSpan | None = None
    canonical_location: CanonicalStatementLocation | None = None
    insertion_slot: int | None = None
    body_repair_decision: StatementBodyRepairDecision | None = None
    complete_ocr_evidence: _RecoveryEvidence | None = None
    accepted_recovery_evidence: _RecoveryEvidence | None = None
    approximate_recovery_evidence: _RecoveryEvidence | None = None
    recovery_location_reason: str | None = None
    recovery_uses_tex: bool = False
    merged_recovery_llm_id: str | None = None
    location_decision: OcrLocationDecision | None = None
    identity_decision: StatementIdentityDecision | None = None
    ocr_heading_type: str | None = None
    ocr_heading_label: str | None = None


def _require_link_decision(
    row: _TexRow,
    *,
    phase: str,
) -> StatementLinkDecision:
    """Return the decision required by every post-link reconciliation phase."""

    decision = row.link_decision
    if decision is None:
        raise RuntimeError(
            f"{phase} requires a link decision for TeX row {row.statement.tex_id!r}"
        )
    if decision.tex_id != row.statement.tex_id:
        raise RuntimeError(
            f"{phase} link decision identity disagrees with TeX row "
            f"{row.statement.tex_id!r}"
        )
    if decision.outcome == "linked" and row.decision.llm_index is None:
        raise RuntimeError(
            f"{phase} requires the linked LLM position for TeX row "
            f"{row.statement.tex_id!r}"
        )
    if decision.outcome == "unlinked" and row.decision.llm_index is not None:
        raise RuntimeError(
            f"{phase} found an LLM position on unlinked TeX row "
            f"{row.statement.tex_id!r}"
        )
    return decision


@dataclass(frozen=True, slots=True)
class _RecoveryEvidence:
    span: TextSpan
    method: str
    scores: ContentMatchScores
    runner_up_score: float | None
    heading_label: str | None = None
    heading_kind: str | None = None
    approximate: bool = False


@dataclass(frozen=True, slots=True)
class _StatementState:
    """Internal recovery/union state; statement identity is owned by the linker."""

    tex_index: int
    tex_id: str
    decision: str
    final_index: int | None
    llm_index: int | None
    method: str | None
    canonical_type: str
    scores: ContentMatchScores | None = None
    score: float | None = None
    runner_up_score: float | None = None
    markdown_start_offset: int | None = None
    markdown_end_offset: int | None = None
    reason: str | None = None
