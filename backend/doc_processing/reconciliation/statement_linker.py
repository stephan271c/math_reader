"""One deterministic production-owned TeX/LLM statement linker."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

from doc_processing.matching.command_evidence import (
    CommandEvidence,
    CommandEvidenceSignature,
)
from doc_processing.matching.content import (
    ContentMatchScores,
    PreparedStatementContent,
)
from doc_processing.matching.statement_alignment import (
    DEFINITIVE_STATEMENT_ALIGNMENT_POLICY,
    InputOrderContract,
    OrderDisposition,
    OrderedStatementRow,
    StatementAlignmentResult,
    UnlinkedStatementRow,
    align_statements,
)


STATEMENT_LINKER_VERSION = "statement-linker-v4"
STATEMENT_LINK_GATE = DEFINITIVE_STATEMENT_ALIGNMENT_POLICY.admission_gates[0]
STATEMENT_PARTIAL_LINK_GATE = DEFINITIVE_STATEMENT_ALIGNMENT_POLICY.admission_gates[1]
MAX_LINK_COMMAND_OBSERVATIONS = 16

StatementLinkOutcome = Literal["linked", "unlinked"]
StatementNoLinkReason = Literal[
    "no_admissible_pair",
    "admissible_pair_assigned_elsewhere",
]


@dataclass(frozen=True, slots=True)
class StatementLinkDiagnostics:
    """Bounded production-safe observations for one shared-core invocation."""

    elapsed_seconds: float
    algorithm_version: str
    input_order_contract: InputOrderContract
    order_disposition: OrderDisposition
    source_row_count: int
    candidate_row_count: int
    retrieved_pair_count: int
    admissible_edge_count: int
    unordered_component_count: int
    abstained_component_count: int
    largest_work_unit_pair_count: int

    @classmethod
    def from_alignment(
        cls,
        alignment: StatementAlignmentResult,
        *,
        elapsed_seconds: float,
        input_order_contract: InputOrderContract,
    ) -> StatementLinkDiagnostics:
        statistics = alignment.statistics
        return cls(
            elapsed_seconds=elapsed_seconds,
            algorithm_version=alignment.algorithm_version,
            input_order_contract=input_order_contract,
            order_disposition=alignment.order_disposition,
            source_row_count=statistics.source_row_count,
            candidate_row_count=statistics.candidate_row_count,
            retrieved_pair_count=statistics.retrieved_pair_count,
            admissible_edge_count=statistics.admissible_edge_count,
            unordered_component_count=statistics.unordered_component_count,
            abstained_component_count=statistics.abstained_component_count,
            largest_work_unit_pair_count=statistics.largest_work_unit_pair_count,
        )

    def to_payload(self) -> dict[str, object]:
        return {
            "elapsed_ms": round(self.elapsed_seconds * 1000.0, 3),
            "algorithm_version": self.algorithm_version,
            "input_order_contract": self.input_order_contract,
            "order_disposition": self.order_disposition,
            "source_row_count": self.source_row_count,
            "candidate_row_count": self.candidate_row_count,
            "retrieved_pair_count": self.retrieved_pair_count,
            "admissible_edge_count": self.admissible_edge_count,
            "unordered_component_count": self.unordered_component_count,
            "abstained_component_count": self.abstained_component_count,
            "largest_work_unit_pair_count": self.largest_work_unit_pair_count,
        }


@dataclass(frozen=True, slots=True)
class StatementLinkRun:
    """Production decisions paired with non-authoritative matcher diagnostics."""

    decisions: tuple[StatementLinkDecision, ...]
    diagnostics: StatementLinkDiagnostics | None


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
            "command_evidence": (
                self.command_evidence.to_payload()
                if self.command_evidence is not None
                else None
            ),
            "reason": self.reason,
        }


def _scores_payload(scores: ContentMatchScores | None) -> dict[str, object] | None:
    if scores is None:
        return None
    return {
        "overlap_count": scores.overlap_count,
        "tex_recall": scores.multiset_recall,
        "llm_precision": scores.multiset_precision,
        "ordered_similarity": scores.ordered_similarity,
    }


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


def _production_no_link_reason(
    row: UnlinkedStatementRow,
) -> StatementNoLinkReason:
    if row.reason == "no_admissible_pair":
        return "no_admissible_pair"
    return "admissible_pair_assigned_elsewhere"


def link_statements(
    tex_rows: Sequence[StatementLinkTexRow],
    llm_rows: Sequence[StatementLinkLlmRow],
    *,
    order_contract: InputOrderContract = "trusted",
    diagnostics_enabled: bool = False,
) -> StatementLinkRun:
    """Link production rows once with optional non-authoritative diagnostics."""

    if order_contract not in ("trusted", "untrusted"):
        raise ValueError("statement linker requires an explicit order contract")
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
    source_rows = tuple(
        OrderedStatementRow(
            stable_id=row.tex_id,
            sequence_index=tex_positions[row.tex_id],
            content=row.content,
            command_content=row.command_content,
            raw_command_content=row.raw_command_content,
        )
        for row in ordered_tex
    )
    candidate_rows = tuple(
        OrderedStatementRow(
            stable_id=row.llm_stable_id,
            sequence_index=llm_positions[row.llm_stable_id],
            content=row.content,
        )
        for row in ordered_llm
    )
    started = perf_counter() if diagnostics_enabled else None
    alignment = align_statements(
        source_rows,
        candidate_rows,
        order_contract=order_contract,
        policy=DEFINITIVE_STATEMENT_ALIGNMENT_POLICY,
        collect_diagnostics=diagnostics_enabled,
        measure_memory=False,
        measure_timings=diagnostics_enabled,
    )
    elapsed_seconds = perf_counter() - started if started is not None else 0.0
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
    decision_rows = tuple(decisions)
    diagnostics = (
        StatementLinkDiagnostics.from_alignment(
            alignment,
            elapsed_seconds=elapsed_seconds,
            input_order_contract=order_contract,
        )
        if diagnostics_enabled
        else None
    )
    return StatementLinkRun(decisions=decision_rows, diagnostics=diagnostics)


__all__ = [
    "MAX_LINK_COMMAND_OBSERVATIONS",
    "STATEMENT_LINKER_VERSION",
    "STATEMENT_LINK_GATE",
    "StatementLinkDecision",
    "StatementLinkDiagnostics",
    "StatementLinkLlmRow",
    "StatementLinkRun",
    "StatementLinkTexRow",
    "link_statements",
]
