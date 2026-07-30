"""One deterministic production-owned TeX/LLM statement linker."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast

from doc_processing.matching.command_evidence import (
    CommandEvidence,
    CommandEvidenceCategory,
    CommandEvidenceSignature,
)
from doc_processing.matching.content import (
    ContentMatchScores,
    PreparedStatementContent,
)
from doc_processing.matching.statement_alignment import (
    PINNED_DENSE_ALIGNMENT_POLICY,
    OrderedStatementRow,
    UnlinkedStatementRow,
    align_ordered_statements,
)


STATEMENT_LINKER_VERSION = "statement-linker-v2"
STATEMENT_LINK_GATE = PINNED_DENSE_ALIGNMENT_POLICY.admission_gates[0]
STATEMENT_PARTIAL_LINK_GATE = PINNED_DENSE_ALIGNMENT_POLICY.admission_gates[1]
MAX_LINK_COMMAND_OBSERVATIONS = 16

StatementLinkOutcome = Literal["linked", "unlinked"]
StatementNoLinkReason = Literal[
    "no_admissible_pair",
    "admissible_pair_assigned_elsewhere",
]


@dataclass(frozen=True, slots=True)
class StatementLinkTexRow:
    """One stable TeX row prepared for statement linking."""

    tex_id: str
    content: PreparedStatementContent
    command_content: PreparedStatementContent | None = None
    raw_command_content: PreparedStatementContent | None = None
    sequence_index: int | None = None

    def __post_init__(self) -> None:
        if not self.tex_id or self.tex_id.strip() != self.tex_id:
            raise ValueError("statement-link TeX identity must be non-empty and stable")
        if not isinstance(self.content, PreparedStatementContent):
            raise TypeError("statement-link TeX content must be prepared")
        for value in (self.command_content, self.raw_command_content):
            if value is not None and not isinstance(value, PreparedStatementContent):
                raise TypeError("statement-link command content must be prepared")
        if self.sequence_index is not None and (
            isinstance(self.sequence_index, bool)
            or not isinstance(self.sequence_index, int)
            or self.sequence_index < 0
        ):
            raise ValueError("statement-link TeX sequence index must be non-negative")


@dataclass(frozen=True, slots=True)
class StatementLinkLlmRow:
    """One stable LLM row prepared for statement linking."""

    llm_stable_id: str
    content: PreparedStatementContent
    sequence_index: int | None = None

    def __post_init__(self) -> None:
        if not self.llm_stable_id or self.llm_stable_id.strip() != self.llm_stable_id:
            raise ValueError("statement-link LLM identity must be non-empty and stable")
        if not isinstance(self.content, PreparedStatementContent):
            raise TypeError("statement-link LLM content must be prepared")
        if self.sequence_index is not None and (
            isinstance(self.sequence_index, bool)
            or not isinstance(self.sequence_index, int)
            or self.sequence_index < 0
        ):
            raise ValueError("statement-link LLM sequence index must be non-negative")


def _bounded_signature(
    signature: CommandEvidenceSignature | None,
) -> CommandEvidenceSignature | None:
    if signature is None:
        return None
    return CommandEvidenceSignature(
        lossy_commands=signature.lossy_commands[:MAX_LINK_COMMAND_OBSERVATIONS],
        unknown_commands=signature.unknown_commands[:MAX_LINK_COMMAND_OBSERVATIONS],
    )


def _bounded_command_evidence(evidence: CommandEvidence) -> CommandEvidence:
    return CommandEvidence(
        category=evidence.category,
        source_signature=_bounded_signature(evidence.source_signature),
        candidate_signature=_bounded_signature(evidence.candidate_signature),
        reason=evidence.reason,
        raw_source_signature=_bounded_signature(evidence.raw_source_signature),
    )


@dataclass(frozen=True, slots=True)
class StatementLinkDecision:
    """A compact identity-only decision for one stable TeX statement row."""

    tex_id: str
    outcome: StatementLinkOutcome
    llm_stable_id: str | None
    exact_safe: bool | None
    scores: ContentMatchScores | None
    tie_break_id: str | None
    command_evidence: CommandEvidence | None
    reason: StatementNoLinkReason | None
    linker_version: str = STATEMENT_LINKER_VERSION

    def __post_init__(self) -> None:
        if not self.tex_id or self.tex_id.strip() != self.tex_id:
            raise ValueError("statement link requires a stable TeX identity")
        if self.linker_version != STATEMENT_LINKER_VERSION:
            raise ValueError("unsupported statement linker version")
        if self.outcome == "linked":
            if (
                not self.llm_stable_id
                or self.llm_stable_id.strip() != self.llm_stable_id
                or not isinstance(self.exact_safe, bool)
                or not isinstance(self.scores, ContentMatchScores)
                or self.tie_break_id != f"{self.tex_id}|{self.llm_stable_id}"
                or not isinstance(self.command_evidence, CommandEvidence)
                or self.reason is not None
            ):
                raise ValueError("linked statement decision has incomplete evidence")
            return
        if self.outcome != "unlinked":
            raise ValueError("unknown statement link outcome")
        if (
            self.llm_stable_id is not None
            or self.exact_safe is not None
            or self.scores is not None
            or self.tie_break_id is not None
            or self.command_evidence is not None
            or self.reason
            not in {
                "no_admissible_pair",
                "admissible_pair_assigned_elsewhere",
            }
        ):
            raise ValueError("unlinked statement decision has contradictory evidence")

    def to_payload(self) -> dict[str, object]:
        """Serialize the fixed link schema without statement bodies."""

        return {
            "linker_version": self.linker_version,
            "outcome": self.outcome,
            "tex_id": self.tex_id,
            "llm_stable_id": self.llm_stable_id,
            "exact_safe": self.exact_safe,
            "scores": _scores_payload(self.scores),
            "tie_break_id": self.tie_break_id,
            "command_evidence": _command_evidence_payload(self.command_evidence),
            "reason": self.reason,
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> StatementLinkDecision:
        """Hydrate exactly the current immutable link schema."""

        expected = {
            "linker_version",
            "outcome",
            "tex_id",
            "llm_stable_id",
            "exact_safe",
            "scores",
            "tie_break_id",
            "command_evidence",
            "reason",
        }
        if set(payload) != expected:
            raise ValueError("statement link payload has an invalid vocabulary")
        linker_version = payload["linker_version"]
        outcome = payload["outcome"]
        tex_id = payload["tex_id"]
        llm_stable_id = payload["llm_stable_id"]
        exact_safe = payload["exact_safe"]
        tie_break_id = payload["tie_break_id"]
        reason = payload["reason"]
        if not isinstance(linker_version, str):
            raise ValueError("statement linker version must be a string")
        if outcome not in {"linked", "unlinked"}:
            raise ValueError("statement link outcome is invalid")
        if not isinstance(tex_id, str):
            raise ValueError("statement link TeX identity must be a string")
        if llm_stable_id is not None and not isinstance(llm_stable_id, str):
            raise ValueError("statement link LLM identity must be a string or null")
        if exact_safe is not None and not isinstance(exact_safe, bool):
            raise ValueError("statement link exact observation must be boolean or null")
        if tie_break_id is not None and not isinstance(tie_break_id, str):
            raise ValueError(
                "statement link tie-break identity must be a string or null"
            )
        if reason is not None and reason not in {
            "no_admissible_pair",
            "admissible_pair_assigned_elsewhere",
        }:
            raise ValueError("statement no-link reason is invalid")
        return cls(
            tex_id=tex_id,
            outcome=cast(StatementLinkOutcome, outcome),
            llm_stable_id=llm_stable_id,
            exact_safe=exact_safe,
            scores=_scores_from_payload(payload["scores"]),
            tie_break_id=tie_break_id,
            command_evidence=_command_evidence_from_payload(
                payload["command_evidence"]
            ),
            reason=cast(StatementNoLinkReason | None, reason),
            linker_version=linker_version,
        )


def _scores_payload(scores: ContentMatchScores | None) -> dict[str, object] | None:
    if scores is None:
        return None
    return {
        "overlap_count": scores.overlap_count,
        "tex_recall": scores.multiset_recall,
        "llm_precision": scores.multiset_precision,
        "ordered_similarity": scores.ordered_similarity,
    }


def _scores_from_payload(value: object) -> ContentMatchScores | None:
    if value is None:
        return None
    if not isinstance(value, Mapping) or set(value) != {
        "overlap_count",
        "tex_recall",
        "llm_precision",
        "ordered_similarity",
    }:
        raise ValueError("statement link scores have an invalid shape")
    overlap = value["overlap_count"]
    rates = (
        value["tex_recall"],
        value["llm_precision"],
        value["ordered_similarity"],
    )
    if isinstance(overlap, bool) or not isinstance(overlap, int):
        raise ValueError("statement link overlap must be an integer")
    if any(
        isinstance(rate, bool) or not isinstance(rate, (int, float)) for rate in rates
    ):
        raise ValueError("statement link score rates must be numeric")
    return ContentMatchScores(overlap, *rates)


def _signature_payload(
    signature: CommandEvidenceSignature | None,
) -> dict[str, object] | None:
    if signature is None:
        return None
    return {
        "lossy_commands": list(signature.lossy_commands),
        "unknown_commands": list(signature.unknown_commands),
    }


def _signature_from_payload(value: object) -> CommandEvidenceSignature | None:
    if value is None:
        return None
    if not isinstance(value, Mapping) or set(value) != {
        "lossy_commands",
        "unknown_commands",
    }:
        raise ValueError("statement link command signature has an invalid shape")
    lossy = value["lossy_commands"]
    unknown = value["unknown_commands"]
    if not isinstance(lossy, list) or not isinstance(unknown, list):
        raise ValueError("statement link command observations must be arrays")
    if (
        len(lossy) > MAX_LINK_COMMAND_OBSERVATIONS
        or len(unknown) > MAX_LINK_COMMAND_OBSERVATIONS
        or any(
            not isinstance(command, str) or not command
            for command in (*lossy, *unknown)
        )
    ):
        raise ValueError("statement link command observations are invalid")
    return CommandEvidenceSignature(tuple(lossy), tuple(unknown))


def _command_evidence_payload(
    evidence: CommandEvidence | None,
) -> dict[str, object] | None:
    if evidence is None:
        return None
    return {
        "category": evidence.category,
        "reason": evidence.reason,
        "resolved": evidence.resolved,
        "conflicting": evidence.conflicting,
        "source_signature": _signature_payload(evidence.source_signature),
        "candidate_signature": _signature_payload(evidence.candidate_signature),
        "raw_source_signature": _signature_payload(evidence.raw_source_signature),
    }


def _command_evidence_from_payload(value: object) -> CommandEvidence | None:
    if value is None:
        return None
    if not isinstance(value, Mapping) or set(value) != {
        "category",
        "reason",
        "resolved",
        "conflicting",
        "source_signature",
        "candidate_signature",
        "raw_source_signature",
    }:
        raise ValueError("statement link command evidence has an invalid shape")
    category = value["category"]
    reason = value["reason"]
    resolved = value["resolved"]
    conflicting = value["conflicting"]
    if not isinstance(category, str) or not isinstance(reason, str):
        raise ValueError("statement link command category and reason must be strings")
    if not isinstance(resolved, bool) or not isinstance(conflicting, bool):
        raise ValueError("statement link command observations must be boolean")
    evidence = CommandEvidence(
        category=cast(CommandEvidenceCategory, category),
        source_signature=_signature_from_payload(value["source_signature"]),
        candidate_signature=_signature_from_payload(value["candidate_signature"]),
        reason=reason,
        raw_source_signature=_signature_from_payload(value["raw_source_signature"]),
    )
    if evidence.resolved != resolved or evidence.conflicting != conflicting:
        raise ValueError("statement link command evidence contains contradictory bits")
    return evidence


def _ordered_tex_rows(
    rows: Sequence[StatementLinkTexRow],
) -> tuple[StatementLinkTexRow, ...]:
    ordered = tuple(
        sorted(
            rows,
            key=lambda row: (
                row.sequence_index if row.sequence_index is not None else 0,
                row.tex_id,
            ),
        )
    )
    if len({row.tex_id for row in ordered}) != len(ordered):
        raise ValueError("statement linker requires unique TeX identities")
    _validate_sequence_indices("TeX", ordered)
    return ordered


def _ordered_llm_rows(
    rows: Sequence[StatementLinkLlmRow],
) -> tuple[StatementLinkLlmRow, ...]:
    ordered = tuple(
        sorted(
            rows,
            key=lambda row: (
                row.sequence_index if row.sequence_index is not None else 0,
                row.llm_stable_id,
            ),
        )
    )
    if len({row.llm_stable_id for row in ordered}) != len(ordered):
        raise ValueError("statement linker requires unique LLM identities")
    _validate_sequence_indices("LLM", ordered)
    return ordered


def _validate_sequence_indices(
    name: str,
    rows: Sequence[StatementLinkTexRow] | Sequence[StatementLinkLlmRow],
) -> None:
    indices = [row.sequence_index for row in rows]
    present = [index for index in indices if index is not None]
    if present and len(present) != len(indices):
        raise ValueError(f"statement linker requires complete {name} sequence indices")
    if len(present) != len(set(present)):
        raise ValueError(f"statement linker requires unique {name} sequence indices")


def _production_no_link_reason(row: UnlinkedStatementRow) -> StatementNoLinkReason:
    if row.reason in {"no_admissible_pair", "crossing_exact_edge_excluded"}:
        return "no_admissible_pair"
    return "admissible_pair_assigned_elsewhere"


def link_statements(
    tex_rows: Sequence[StatementLinkTexRow],
    llm_rows: Sequence[StatementLinkLlmRow],
) -> tuple[StatementLinkDecision, ...]:
    """Link production rows through the pinned shared alignment core once."""

    ordered_tex = _ordered_tex_rows(tex_rows)
    ordered_llm = _ordered_llm_rows(llm_rows)
    tex_positions = {
        row.tex_id: (row.sequence_index if row.sequence_index is not None else position)
        for position, row in enumerate(ordered_tex)
    }
    llm_positions = {
        row.llm_stable_id: (
            row.sequence_index if row.sequence_index is not None else position
        )
        for position, row in enumerate(ordered_llm)
    }
    alignment = align_ordered_statements(
        tuple(
            OrderedStatementRow(
                stable_id=row.tex_id,
                sequence_index=tex_positions[row.tex_id],
                content=row.content,
                command_content=row.command_content,
                raw_command_content=row.raw_command_content,
            )
            for row in ordered_tex
        ),
        tuple(
            OrderedStatementRow(
                stable_id=row.llm_stable_id,
                sequence_index=llm_positions[row.llm_stable_id],
                content=row.content,
            )
            for row in ordered_llm
        ),
        policy=PINNED_DENSE_ALIGNMENT_POLICY,
    )
    edge_by_tex = {edge.source_id: edge for edge in alignment.selected_edges}
    unlinked_by_tex = {
        row.stable_id: row for row in alignment.unlinked_rows if row.side == "source"
    }
    decisions: list[StatementLinkDecision] = []
    for tex in sorted(ordered_tex, key=lambda row: row.tex_id):
        edge = edge_by_tex.get(tex.tex_id)
        if edge is None:
            unlinked = unlinked_by_tex[tex.tex_id]
            decisions.append(
                StatementLinkDecision(
                    tex_id=tex.tex_id,
                    outcome="unlinked",
                    llm_stable_id=None,
                    exact_safe=None,
                    scores=None,
                    tie_break_id=None,
                    command_evidence=None,
                    reason=_production_no_link_reason(unlinked),
                )
            )
            continue
        decisions.append(
            StatementLinkDecision(
                tex_id=edge.source_id,
                outcome="linked",
                llm_stable_id=edge.candidate_id,
                exact_safe=edge.evidence.exact_safe_equal,
                scores=edge.evidence.scores,
                tie_break_id=edge.stable_edge_id,
                command_evidence=_bounded_command_evidence(
                    edge.evidence.command_evidence
                ),
                reason=None,
            )
        )
    return tuple(decisions)


__all__ = [
    "MAX_LINK_COMMAND_OBSERVATIONS",
    "STATEMENT_LINKER_VERSION",
    "STATEMENT_LINK_GATE",
    "StatementLinkDecision",
    "StatementLinkLlmRow",
    "StatementLinkTexRow",
    "link_statements",
]
