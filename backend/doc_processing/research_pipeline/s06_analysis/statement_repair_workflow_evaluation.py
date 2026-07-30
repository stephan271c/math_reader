"""Typed recall opportunities adjacent to selected-statement body repair."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Literal

from doc_processing.matching.content import PreparedStatementContent
from doc_processing.matching.command_evidence import classify_command_evidence
from doc_processing.text_spans import TextSpan

from .statement_repair_evaluation import (
    ProductionRepairEvidence,
    ResearchDecision,
    SelectedStatementRepairCase,
    canonical_sha256,
    text_sha256,
)


WORKFLOW_EVALUATION_SCHEMA_VERSION = "statement-repair-workflow-opportunities-v1"

SourceOnlyOutcome = Literal[
    "admitted",
    "duplicate_overlap",
    "locator_rejected",
    "rejected_after_complete_ocr",
]
BodyDifferenceKind = Literal[
    "normalized_equal",
    "material_omission",
    "small_local_difference",
    "operator_conflict",
    "complex_difference",
    "projection_unavailable",
]


def _span_payload(span: TextSpan | None) -> list[int] | None:
    return [span.start, span.end] if span is not None else None


@dataclass(frozen=True, slots=True)
class SourceOnlyStatementObservation:
    paper_id: str
    tex_id: str
    canonical_type: str
    outcome: SourceOnlyOutcome
    locator_reason: str
    candidate_span: TextSpan | None
    candidate_body: str | None
    tex_body: str
    final_index: int | None = None

    def __post_init__(self) -> None:
        if not self.paper_id or not self.tex_id or not self.tex_body.strip():
            raise ValueError("source-only observations require stable TeX evidence")
        if (self.candidate_span is None) != (self.candidate_body is None):
            raise ValueError("source-only candidate span and body must be paired")
        if self.candidate_span is not None and (
            self.candidate_span.end - self.candidate_span.start
            != len(self.candidate_body or "")
        ):
            raise ValueError("source-only candidate body must equal its OCR slice")
        if (self.outcome == "admitted") != (self.final_index is not None):
            raise ValueError("only admitted source-only statements have final indices")

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "paper_id": self.paper_id,
            "tex_id": self.tex_id,
            "canonical_type": self.canonical_type,
            "outcome": self.outcome,
            "locator_reason": self.locator_reason,
            "candidate_span": _span_payload(self.candidate_span),
            "candidate_body": self.candidate_body,
            "candidate_body_sha256": (
                text_sha256(self.candidate_body)
                if self.candidate_body is not None
                else None
            ),
            "tex_body": self.tex_body,
            "tex_body_sha256": text_sha256(self.tex_body),
            "final_index": self.final_index,
        }
        payload["semantic_sha256"] = canonical_sha256(payload)
        return payload


@dataclass(frozen=True, slots=True)
class ReferenceProjectionObservation:
    paper_id: str
    mention_id: str
    raw_tex: str
    decision: str
    source_tex_index: int | None
    target_tex_index: int | None
    source_final_index: int | None
    target_final_index: int | None
    target_kind: str | None
    reason: str | None

    def __post_init__(self) -> None:
        if not self.paper_id or not self.mention_id:
            raise ValueError("reference observations require stable identities")

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "paper_id": self.paper_id,
            "mention_id": self.mention_id,
            "raw_tex": self.raw_tex,
            "decision": self.decision,
            "source_tex_index": self.source_tex_index,
            "target_tex_index": self.target_tex_index,
            "source_final_index": self.source_final_index,
            "target_final_index": self.target_final_index,
            "target_kind": self.target_kind,
            "reason": self.reason,
        }
        payload["semantic_sha256"] = canonical_sha256(payload)
        return payload


@dataclass(frozen=True, slots=True)
class ProductionRepairObservation:
    paper_id: str
    tex_id: str
    llm_stable_id: str
    repair: ProductionRepairEvidence

    def __post_init__(self) -> None:
        if not self.paper_id or not self.tex_id or not self.llm_stable_id:
            raise ValueError("production repair observation requires stable identity")

    @property
    def pair_id(self) -> tuple[str, str, str]:
        return (self.paper_id, self.tex_id, self.llm_stable_id)

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "paper_id": self.paper_id,
            "tex_id": self.tex_id,
            "llm_stable_id": self.llm_stable_id,
            "production_repair": self.repair.to_payload(),
        }
        payload["semantic_sha256"] = canonical_sha256(payload)
        return payload


@dataclass(frozen=True, slots=True)
class PaperWorkflowObservations:
    paper_id: str
    tex_statement_count: int
    llm_statement_count: int
    linked_statement_count: int
    source_only: tuple[SourceOnlyStatementObservation, ...]
    references: tuple[ReferenceProjectionObservation, ...]
    reference_projection_error: str | None = None
    body_repairs: tuple[ProductionRepairObservation, ...] = ()
    statement_text_origins: tuple[tuple[str, int], ...] = ()
    proof_ownership_methods: tuple[tuple[str, int], ...] = ()
    approximate_geometry_count: int = 0

    def __post_init__(self) -> None:
        if not self.paper_id or any(
            value < 0
            for value in (
                self.tex_statement_count,
                self.llm_statement_count,
                self.linked_statement_count,
                self.approximate_geometry_count,
            )
        ):
            raise ValueError("paper workflow observations require valid counts")
        if tuple(sorted(row.pair_id for row in self.body_repairs)) != tuple(
            row.pair_id for row in self.body_repairs
        ) or len({row.pair_id for row in self.body_repairs}) != len(self.body_repairs):
            raise ValueError("workflow body repair decisions must be sorted and unique")
        if any(row.paper_id != self.paper_id for row in self.body_repairs):
            raise ValueError("workflow body repair decision belongs to another paper")
        for counts in (self.statement_text_origins, self.proof_ownership_methods):
            if tuple(sorted(counts)) != counts or any(
                not name or count < 0 for name, count in counts
            ):
                raise ValueError("paper workflow named counts must be sorted and valid")

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "paper_id": self.paper_id,
            "tex_statement_count": self.tex_statement_count,
            "llm_statement_count": self.llm_statement_count,
            "linked_statement_count": self.linked_statement_count,
            "source_only_count": len(self.source_only),
            "reference_decision_count": len(self.references),
            "reference_projection_error": self.reference_projection_error,
            "body_repair_actions": dict(
                sorted(Counter(row.repair.action for row in self.body_repairs).items())
            ),
            "body_repair_decisions": [row.to_payload() for row in self.body_repairs],
            "statement_text_origins": dict(self.statement_text_origins),
            "proof_ownership_methods": dict(self.proof_ownership_methods),
            "approximate_geometry_count": self.approximate_geometry_count,
        }
        payload["semantic_sha256"] = canonical_sha256(payload)
        return payload


@dataclass(frozen=True, slots=True)
class BodyDifferenceObservation:
    case_id: str
    paper_id: str
    tex_id: str
    llm_stable_id: str
    kind: BodyDifferenceKind
    tex_token_count: int
    llm_token_count: int
    missing_tex_token_count: int
    extra_llm_token_count: int
    changed_block_count: int
    largest_changed_tex_run: int
    explicit_operator_conflict: bool
    material_omission: bool

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "case_id": self.case_id,
            "paper_id": self.paper_id,
            "tex_id": self.tex_id,
            "llm_stable_id": self.llm_stable_id,
            "kind": self.kind,
            "tex_token_count": self.tex_token_count,
            "llm_token_count": self.llm_token_count,
            "missing_tex_token_count": self.missing_tex_token_count,
            "extra_llm_token_count": self.extra_llm_token_count,
            "changed_block_count": self.changed_block_count,
            "largest_changed_tex_run": self.largest_changed_tex_run,
            "explicit_operator_conflict": self.explicit_operator_conflict,
            "material_omission": self.material_omission,
        }
        payload["semantic_sha256"] = canonical_sha256(payload)
        return payload


def build_body_difference_observations(
    cases: Sequence[SelectedStatementRepairCase],
    decisions: Sequence[ResearchDecision],
) -> tuple[BodyDifferenceObservation, ...]:
    """Describe selected-body differences without granting mutation authority."""

    decision_by_id = {decision.case_id: decision for decision in decisions}
    observations: list[BodyDifferenceObservation] = []
    for case in cases:
        if not case.identity_selected or case.replay_unavailable_reason is not None:
            continue
        decision = decision_by_id[case.case_id]
        if case.projected_tex_body is None:
            kind: BodyDifferenceKind = "projection_unavailable"
            tex_tokens: tuple[str, ...] = ()
            llm_tokens: tuple[str, ...] = ()
            missing = extra = changed_blocks = largest_changed = 0
            operator_conflict = False
        else:
            assert case.llm_body is not None
            assert case.raw_tex_body is not None
            tex = PreparedStatementContent.from_text(case.projected_tex_body)
            llm = PreparedStatementContent.from_text(case.llm_body)
            tex_tokens = tex.tokens
            llm_tokens = llm.tokens
            changes = [
                opcode
                for opcode in SequenceMatcher(
                    None, tex_tokens, llm_tokens, autojunk=False
                ).get_opcodes()
                if opcode[0] != "equal"
            ]
            missing = sum(
                tex_end - tex_start for _, tex_start, tex_end, _, _ in changes
            )
            extra = sum(llm_end - llm_start for _, _, _, llm_start, llm_end in changes)
            changed_blocks = len(changes)
            largest_changed = max(
                (tex_end - tex_start for _, tex_start, tex_end, _, _ in changes),
                default=0,
            )
            command = classify_command_evidence(
                tex,
                llm,
                raw_source=PreparedStatementContent.from_text(case.raw_tex_body),
            )
            operator_conflict = (
                command.category == "explicit_semantic_operator_conflict"
            )
            if not changes:
                kind = "normalized_equal"
            elif operator_conflict:
                kind = "operator_conflict"
            elif decision.material_omission:
                kind = "material_omission"
            elif missing + extra <= 4 and changed_blocks <= 2:
                kind = "small_local_difference"
            else:
                kind = "complex_difference"
        observations.append(
            BodyDifferenceObservation(
                case.case_id,
                case.paper_id,
                case.tex_id,
                case.llm_stable_id,
                kind,
                len(tex_tokens),
                len(llm_tokens),
                missing,
                extra,
                changed_blocks,
                largest_changed,
                operator_conflict,
                decision.material_omission,
            )
        )
    return tuple(sorted(observations, key=lambda row: row.case_id))


def assert_production_case_parity(
    papers: Sequence[PaperWorkflowObservations],
    cases: Sequence[SelectedStatementRepairCase],
) -> None:
    """Reject artifacts unless every canonical repair has one matching case."""

    workflow = {
        row.pair_id: row.repair for paper in papers for row in paper.body_repairs
    }
    represented = {
        (case.paper_id, case.tex_id, case.llm_stable_id): case.production_repair
        for case in cases
        if case.production_repair is not None
    }
    if set(workflow) != set(represented):
        missing = sorted(set(workflow) - set(represented))
        extra = sorted(set(represented) - set(workflow))
        raise ValueError(
            "production/case repair identity mismatch: "
            f"missing={missing[:3]} extra={extra[:3]}"
        )
    for pair_id, repair in workflow.items():
        if represented[pair_id] != repair:
            raise ValueError(f"production/case repair mismatch for {pair_id}")


def aggregate_workflow_observations(
    papers: Sequence[PaperWorkflowObservations],
    body_differences: Sequence[BodyDifferenceObservation],
) -> dict[str, object]:
    source_only = [row for paper in papers for row in paper.source_only]
    references = [row for paper in papers for row in paper.references]

    def summed_counts(attribute: str) -> dict[str, int]:
        counts: Counter[str] = Counter()
        for paper in papers:
            counts.update(dict(getattr(paper, attribute)))
        return dict(sorted(counts.items()))

    aggregate: dict[str, object] = {
        "schema_version": WORKFLOW_EVALUATION_SCHEMA_VERSION,
        "paper_count": len(papers),
        "tex_statement_count": sum(row.tex_statement_count for row in papers),
        "llm_statement_count": sum(row.llm_statement_count for row in papers),
        "linked_statement_count": sum(row.linked_statement_count for row in papers),
        "body_repair_actions": dict(
            sorted(
                Counter(
                    row.repair.action for paper in papers for row in paper.body_repairs
                ).items()
            )
        ),
        "body_repair_body_sources": dict(
            sorted(
                Counter(
                    row.repair.body_source
                    for paper in papers
                    for row in paper.body_repairs
                ).items()
            )
        ),
        "tex_projection_statuses": dict(
            sorted(
                Counter(
                    row.repair.tex_projection_status
                    for paper in papers
                    for row in paper.body_repairs
                    if row.repair.tex_projection_status is not None
                ).items()
            )
        ),
        "statement_text_origins": summed_counts("statement_text_origins"),
        "proof_ownership_methods": summed_counts("proof_ownership_methods"),
        "approximate_geometry_count": sum(
            row.approximate_geometry_count for row in papers
        ),
        "reference_projection_error_count": sum(
            row.reference_projection_error is not None for row in papers
        ),
        "body_differences": {
            "count": len(body_differences),
            "by_kind": dict(
                sorted(Counter(row.kind for row in body_differences).items())
            ),
        },
        "source_only_statements": {
            "count": len(source_only),
            "by_outcome": dict(
                sorted(Counter(row.outcome for row in source_only).items())
            ),
        },
        "reference_projection": {
            "count": len(references),
            "by_decision": dict(
                sorted(Counter(row.decision for row in references).items())
            ),
        },
        "limitations": [
            "These are shadow observations and do not mutate production data.",
            "Body-difference categories identify review strata, not correctness.",
            "A projected TeX edge still requires source and target mapping into the final union.",
        ],
    }
    aggregate["semantic_sha256"] = canonical_sha256(aggregate)
    return aggregate


__all__ = [
    "BodyDifferenceObservation",
    "PaperWorkflowObservations",
    "ProductionRepairObservation",
    "ReferenceProjectionObservation",
    "SourceOnlyOutcome",
    "SourceOnlyStatementObservation",
    "WORKFLOW_EVALUATION_SCHEMA_VERSION",
    "aggregate_workflow_observations",
    "assert_production_case_parity",
    "build_body_difference_observations",
]
