"""Typed output of the deterministic TeX/LLM/OCR reconciliation pass."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Literal, TypedDict

from doc_processing.matching.content import ContentGateThresholds
from doc_processing.latex_utils.references.normalization import normalize_type
from doc_processing.tex_source.contracts import ProofOwnershipResolution

from .statement_body_repair import StatementBodyRepairDecision
from .statement_linker import (
    StatementLinkDecision,
    StatementLinkDiagnostics,
    StatementLinkIdentityConflict,
)
from .statement_identity import StatementIdentityDecision

if TYPE_CHECKING:
    from doc_processing.extraction.contracts import ExtractedReferencePayload
    from doc_processing.extraction.statement_location import CanonicalStatementLocation


RECONCILIATION_SCHEMA_VERSION = 7
RECONCILIATION_POLICY_VERSION = "statement-identity-v2"

ProofDecisionKind = Literal[
    "attached",
    "already_complete",
    "ambiguous",
    "unmatched",
    "before_owner",
    "statement_overlap",
    "attachment_conflict",
    "owner_not_represented",
]
StatementTextOrigin = Literal["llm", "ocr", "tex"]
ReferenceRecoveryAction = Literal[
    "aliased",
    "admitted",
    "abstained",
]
MergedRowRecoveryAction = Literal["split_recovered", "abstained"]
MergedRowSegmentRole = Literal["owner", "recovered", "candidate"]


class ReconciledStatementPayload(TypedDict):
    """Published statement after reconciliation assigns canonical numbering."""

    type: str
    author_label: str | None
    system_number: str
    inferred: bool
    statement: str
    proof: str | None
    equations: list[str]
    references: list[ExtractedReferencePayload]
    index: int
    part_file: str
    part_statement_index: int


@dataclass(frozen=True, slots=True)
class MergedRowSegmentEvidence:
    """Body-free identity and geometry for one potential merged-row segment."""

    tex_id: str
    tex_label: str | None
    tex_type: str | None
    start_offset: int
    end_offset: int
    role: MergedRowSegmentRole

    def __post_init__(self) -> None:
        if not self.tex_id or self.tex_id.strip() != self.tex_id:
            raise ValueError("merged-row segment requires a stable TeX identity")
        if (
            isinstance(self.start_offset, bool)
            or isinstance(self.end_offset, bool)
            or not isinstance(self.start_offset, int)
            or not isinstance(self.end_offset, int)
            or self.start_offset < 0
            or self.start_offset >= self.end_offset
        ):
            raise ValueError("merged-row segment offsets are invalid")
        if self.role not in {"owner", "recovered", "candidate"}:
            raise ValueError("merged-row segment role is invalid")

    def to_payload(self) -> dict[str, object]:
        return {
            "tex_id": self.tex_id,
            "tex_label": self.tex_label,
            "tex_type": self.tex_type,
            "start_offset": self.start_offset,
            "end_offset": self.end_offset,
            "role": self.role,
        }


@dataclass(frozen=True, slots=True)
class MergedRowRecoveryDecision:
    """One deterministic split or bounded abstention for a merged LLM row."""

    llm_stable_id: str
    llm_label: str | None
    llm_type: str | None
    llm_start_offset: int
    llm_end_offset: int
    action: MergedRowRecoveryAction
    evidence: str
    reason: str
    segments: tuple[MergedRowSegmentEvidence, ...]
    owner_start_offset: int | None = None
    owner_end_offset: int | None = None

    def __post_init__(self) -> None:
        if not self.llm_stable_id or self.llm_stable_id.strip() != self.llm_stable_id:
            raise ValueError("merged-row decision requires a stable LLM identity")
        if (
            isinstance(self.llm_start_offset, bool)
            or isinstance(self.llm_end_offset, bool)
            or not isinstance(self.llm_start_offset, int)
            or not isinstance(self.llm_end_offset, int)
            or self.llm_start_offset < 0
            or self.llm_start_offset >= self.llm_end_offset
        ):
            raise ValueError("merged-row decision offsets are invalid")
        if self.action not in {"split_recovered", "abstained"}:
            raise ValueError("merged-row decision action is invalid")
        if (self.owner_start_offset is None) != (self.owner_end_offset is None):
            raise ValueError("merged-row owner offsets must occur together")
        if self.owner_start_offset is not None and (
            isinstance(self.owner_start_offset, bool)
            or isinstance(self.owner_end_offset, bool)
            or not isinstance(self.owner_start_offset, int)
            or not isinstance(self.owner_end_offset, int)
            or self.owner_start_offset < self.llm_start_offset
            or self.owner_end_offset is None
            or self.owner_start_offset >= self.owner_end_offset
            or self.owner_end_offset > self.llm_end_offset
        ):
            raise ValueError("merged-row owner offsets are invalid")
        if not self.evidence or not self.reason or not self.segments:
            raise ValueError("merged-row decision requires bounded evidence")
        if len({row.tex_id for row in self.segments}) != len(self.segments):
            raise ValueError("merged-row segment identities must be unique")
        if any(
            row.start_offset < self.llm_start_offset
            or row.end_offset > self.llm_end_offset
            for row in self.segments
        ):
            raise ValueError("merged-row segments must stay inside the LLM row")
        owner_count = sum(row.role == "owner" for row in self.segments)
        recovered_count = sum(row.role == "recovered" for row in self.segments)
        if self.action == "abstained":
            if recovered_count or owner_count > 1:
                raise ValueError("abstained merged-row evidence has invalid roles")
            return
        ordered = tuple(
            sorted(self.segments, key=lambda row: (row.start_offset, row.end_offset))
        )
        if ordered != self.segments or any(
            left.end_offset > right.start_offset
            for left, right in zip(ordered, ordered[1:], strict=False)
        ):
            raise ValueError(
                "recovered merged-row segments must be ordered and disjoint"
            )
        if len(self.segments) == 1:
            if recovered_count != 1 or owner_count or self.owner_start_offset is None:
                raise ValueError("single-subspan recovery requires an external owner")
        elif (
            owner_count != 1
            or recovered_count != len(self.segments) - 1
            or self.owner_start_offset is not None
        ):
            raise ValueError("multi-segment recovery requires exactly one typed owner")

    def to_payload(self) -> dict[str, object]:
        return {
            "llm_stable_id": self.llm_stable_id,
            "llm_label": self.llm_label,
            "llm_type": self.llm_type,
            "llm_start_offset": self.llm_start_offset,
            "llm_end_offset": self.llm_end_offset,
            "owner_start_offset": self.owner_start_offset,
            "owner_end_offset": self.owner_end_offset,
            "action": self.action,
            "evidence": self.evidence,
            "reason": self.reason,
            "segments": [row.to_payload() for row in self.segments],
        }


@dataclass(frozen=True, slots=True)
class ReconciliationPolicy:
    """Location and proof policies outside statement identity/body repair."""

    automatic_recovery_enabled: bool = True
    approximate_tex_recovery_enabled: bool = True
    tex_body_fallback_enabled: bool = True
    reference_backed_recovery_enabled: bool = True
    statement_location_gate: ContentGateThresholds = ContentGateThresholds(
        1, 0.94, 0.90, 0.84
    )
    location_min_length_ratio: float = 0.82
    location_max_length_ratio: float = 1.22
    proof_gate: ContentGateThresholds = ContentGateThresholds(1, 0.92, 0.88, 0.80)
    proof_min_length_ratio: float = 0.78
    proof_max_length_ratio: float = 1.28
    edge_ngram_sizes: tuple[int, ...] = (12, 8, 6, 4)
    approximate_statement_gate: ContentGateThresholds = ContentGateThresholds(
        6, 0.35, 0.72, 0.58
    )
    approximate_location_min_margin: float = 0.05
    fuzzy_proof_owner_gate: ContentGateThresholds = ContentGateThresholds(
        8, 0.65, 0.65, 0.72
    )
    fuzzy_proof_owner_min_tokens: int = 12
    fuzzy_proof_owner_min_margin: float = 0.08

    def __post_init__(self) -> None:
        ratio_bounds = (
            (self.location_min_length_ratio, self.location_max_length_ratio),
            (self.proof_min_length_ratio, self.proof_max_length_ratio),
        )
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
            for bounds in ratio_bounds
            for value in bounds
        ):
            raise ValueError("matching length ratios must be finite and positive")
        if any(minimum > maximum for minimum, maximum in ratio_bounds):
            raise ValueError("minimum length ratios cannot exceed maximum ratios")
        if not self.edge_ngram_sizes or any(
            isinstance(size, bool) or not isinstance(size, int) or size < 3
            for size in self.edge_ngram_sizes
        ):
            raise ValueError("edge n-gram sizes must contain values of at least three")
        if (
            isinstance(self.fuzzy_proof_owner_min_tokens, bool)
            or not isinstance(self.fuzzy_proof_owner_min_tokens, int)
            or self.fuzzy_proof_owner_min_tokens < 1
        ):
            raise ValueError("fuzzy proof ownership requires a positive token minimum")
        for value in (
            self.approximate_location_min_margin,
            self.fuzzy_proof_owner_min_margin,
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ValueError("matching margins must be within [0, 1]")


@dataclass(frozen=True, slots=True)
class ReferenceRecoveryDecision:
    """One conservative second-pass decision backed by resolved TeX references."""

    target_tex_index: int
    target_tex_id: str
    action: ReferenceRecoveryAction
    supporting_mention_ids: tuple[str, ...]
    source_tex_indices: tuple[int, ...]
    reason: str
    final_index: int | None = None
    llm_index: int | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.target_tex_index, bool)
            or not isinstance(self.target_tex_index, int)
            or self.target_tex_index < 0
            or not self.target_tex_id
            or not self.reason
        ):
            raise ValueError("reference recovery decision has invalid identity")
        if (
            not self.supporting_mention_ids
            or tuple(sorted(set(self.supporting_mention_ids)))
            != self.supporting_mention_ids
            or any(
                not isinstance(mention_id, str) or not mention_id.strip()
                for mention_id in self.supporting_mention_ids
            )
        ):
            raise ValueError("reference recovery mentions must be sorted and unique")
        if (
            not self.source_tex_indices
            or tuple(sorted(set(self.source_tex_indices))) != self.source_tex_indices
            or any(
                isinstance(index, bool) or not isinstance(index, int) or index < 0
                for index in self.source_tex_indices
            )
        ):
            raise ValueError("reference recovery sources must be sorted and unique")
        if self.final_index is not None and (
            isinstance(self.final_index, bool)
            or not isinstance(self.final_index, int)
            or self.final_index < 0
        ):
            raise ValueError("reference recovery final index must be non-negative")
        if self.llm_index is not None and (
            isinstance(self.llm_index, bool)
            or not isinstance(self.llm_index, int)
            or self.llm_index < 0
        ):
            raise ValueError("reference recovery LLM index must be non-negative")
        if self.action in {"aliased", "admitted"}:
            if self.final_index is None:
                raise ValueError("recovered reference target has invalid provenance")
            if (self.action == "aliased") != (self.llm_index is not None):
                raise ValueError("only an aliased target names an LLM row")
            return
        if self.action != "abstained" or any(
            value is not None for value in (self.final_index, self.llm_index)
        ):
            raise ValueError("abstained reference recovery cannot claim mutation")


@dataclass(frozen=True, slots=True)
class ProofDecision:
    proof_id: str
    ownership: ProofOwnershipResolution
    owner_tex_index: int | None
    decision: ProofDecisionKind
    owner_final_index: int | None
    location_method: str | None
    proof_text_origin: StatementTextOrigin | None = None
    markdown_start_offset: int | None = None
    markdown_end_offset: int | None = None
    score: float | None = None
    runner_up_score: float | None = None
    reason: str | None = None

    @property
    def accepted(self) -> bool:
        return self.decision in {"attached", "already_complete"}

    @property
    def semantic_owner_resolved(self) -> bool:
        """Return whether proof ownership can source semantic references."""

        return self.ownership.status == "resolved" and self.owner_tex_index is not None

    @property
    def owner_tex_id(self) -> str | None:
        return self.ownership.owner_statement_id

    @property
    def ownership_method(self) -> str | None:
        return self.ownership.method

    def __post_init__(self) -> None:
        for field_name, value in (
            ("owner TeX", self.owner_tex_index),
            ("owner final", self.owner_final_index),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"proof {field_name} index must be non-negative")
        if (self.markdown_start_offset is None) != (self.markdown_end_offset is None):
            raise ValueError("proof span offsets must be present together")
        start = self.markdown_start_offset
        end = self.markdown_end_offset
        if start is not None and end is not None:
            if any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in (start, end)
            ):
                raise ValueError("proof span offsets must be integers")
            if start < 0 or start >= end:
                raise ValueError("proof span must be ordered")
        if self.decision == "attached":
            if (
                self.owner_tex_id is None
                or self.owner_tex_index is None
                or self.owner_final_index is None
                or self.proof_text_origin not in {"ocr", "tex"}
            ):
                raise ValueError("attached proof requires an admitted owner and origin")
            if self.proof_text_origin == "ocr" and self.markdown_start_offset is None:
                raise ValueError("OCR proof attachment requires a Markdown span")
            if self.proof_text_origin == "tex" and (
                self.markdown_start_offset is not None
                or self.location_method is not None
            ):
                raise ValueError("TeX proof attachment cannot claim OCR location")
        if self.decision == "already_complete" and self.proof_text_origin != "llm":
            raise ValueError("existing complete proof must retain its LLM origin")
        if (self.ownership.status == "resolved") != (self.owner_tex_index is not None):
            raise ValueError("resolved proof ownership requires its TeX owner index")


@dataclass(frozen=True, slots=True)
class ReconciliationResult:
    """The final union and the production decisions that produced it."""

    statements: tuple[ReconciledStatementPayload, ...]
    statement_text_origins: tuple[StatementTextOrigin, ...]
    tex_to_final_index: tuple[tuple[int, int], ...]
    link_decisions: tuple[StatementLinkDecision, ...]
    body_repair_decisions: tuple[StatementBodyRepairDecision, ...]
    proof_decisions: tuple[ProofDecision, ...]
    statement_identity_decisions: tuple[StatementIdentityDecision, ...]
    statement_link_identity_conflicts: tuple[StatementLinkIdentityConflict, ...] = (
        field(default_factory=tuple)
    )
    merged_row_recovery_decisions: tuple[MergedRowRecoveryDecision, ...] = field(
        default_factory=tuple
    )
    statement_link_diagnostics: StatementLinkDiagnostics | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    reference_recovery_decisions: tuple[ReferenceRecoveryDecision, ...] = field(
        default_factory=tuple
    )
    diagnostics: tuple[str, ...] = field(default_factory=tuple)
    statement_locations: tuple[tuple[int, CanonicalStatementLocation], ...] = field(
        default_factory=tuple,
        repr=False,
        compare=False,
    )
    schema_version: int = RECONCILIATION_SCHEMA_VERSION
    policy_version: str = RECONCILIATION_POLICY_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != RECONCILIATION_SCHEMA_VERSION:
            raise ValueError("unsupported reconciliation schema version")
        for index, statement in enumerate(self.statements):
            if statement.get("index") != index:
                raise ValueError("final statement union has non-contiguous indices")
            text = statement.get("statement")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("final statement union contains invalid text")
            if statement.get("system_number") != str(index + 1):
                raise ValueError(
                    "final statement union has inconsistent system numbers"
                )
        if len(self.statement_text_origins) != len(self.statements) or any(
            origin not in {"llm", "ocr", "tex"}
            for origin in self.statement_text_origins
        ):
            raise ValueError(
                "final statement text origins must cover the union exactly once"
            )
        if len(self.statement_identity_decisions) != len(self.statements) or any(
            not isinstance(row, StatementIdentityDecision)
            for row in self.statement_identity_decisions
        ):
            raise ValueError(
                "reconciled statement identities must cover the union exactly once"
            )
        identity_tex_ids = tuple(
            identity.tex_id
            for identity in self.statement_identity_decisions
            if identity.tex_id is not None
        )
        identity_llm_ids = tuple(
            identity.llm_stable_id
            for identity in self.statement_identity_decisions
            if identity.llm_stable_id is not None
        )
        if len(set(identity_tex_ids)) != len(identity_tex_ids):
            raise ValueError("reconciled TeX identities must be unique")
        if len(set(identity_llm_ids)) != len(identity_llm_ids):
            raise ValueError("reconciled LLM identities must be unique")
        for statement, identity in zip(
            self.statements, self.statement_identity_decisions, strict=True
        ):
            if (
                normalize_type(statement.get("type")) != identity.canonical_type
                or statement.get("author_label") != identity.canonical_author_label
            ):
                raise ValueError(
                    "published statement identity disagrees with its decision"
                )
            if identity.llm_stable_id is not None and identity.llm_stable_id != (
                f"{statement.get('part_file')}#{statement.get('part_statement_index')}"
            ):
                raise ValueError(
                    "reconciled LLM identity is out of final statement order"
                )
        if len({row.tex_id for row in self.link_decisions}) != len(self.link_decisions):
            raise ValueError("statement link TeX identities must be unique")
        conflict_pairs = tuple(
            (row.tex_id, row.llm_stable_id)
            for row in self.statement_link_identity_conflicts
        )
        if len(set(conflict_pairs)) != len(conflict_pairs):
            raise ValueError("statement identity conflicts must name unique pairs")
        decision_by_tex = {row.tex_id: row for row in self.link_decisions}
        if any(
            row.tex_id not in decision_by_tex
            for row in self.statement_link_identity_conflicts
        ):
            raise ValueError("statement identity conflicts must name a TeX decision")
        if any(
            row.identity_conflict is not None
            and (row.tex_id, row.identity_conflict.llm_stable_id) not in conflict_pairs
            for row in self.link_decisions
        ):
            raise ValueError(
                "unlinked identity conflict is absent from result evidence"
            )
        merged_llm_ids = tuple(
            row.llm_stable_id for row in self.merged_row_recovery_decisions
        )
        if len(set(merged_llm_ids)) != len(merged_llm_ids):
            raise ValueError("merged-row decisions must have unique LLM identities")
        linked = [row for row in self.link_decisions if row.outcome == "linked"]
        linked_llm_ids = [row.llm_stable_id for row in linked]
        if len(linked_llm_ids) != len(set(linked_llm_ids)):
            raise ValueError("statement links must be one-to-one")
        repair_by_pair = {
            (row.tex_id, row.llm_stable_id): row for row in self.body_repair_decisions
        }
        if len(repair_by_pair) != len(self.body_repair_decisions):
            raise ValueError("body repair decisions must have unique linked identities")
        linked_pairs = {(row.tex_id, row.llm_stable_id) for row in linked}
        if set(repair_by_pair) != linked_pairs:
            raise ValueError("body repair decisions must cover every linked pair")
        if any(
            isinstance(index, bool) or not isinstance(index, int) or index < 0
            for pair in self.tex_to_final_index
            for index in pair
        ):
            raise ValueError("TeX mapping indices must be non-negative integers")
        mapping = dict(self.tex_to_final_index)
        if len(mapping) != len(self.tex_to_final_index):
            raise ValueError("TeX mapping keys must be unique")
        if tuple(mapping) != tuple(sorted(mapping)):
            raise ValueError("TeX mapping keys must be sorted")
        if len(set(mapping.values())) != len(mapping):
            raise ValueError("TeX mapping must be one-to-one")
        if any(index >= len(self.statements) for index in mapping.values()):
            raise ValueError("TeX mapping contains an invalid final index")
        if any(index >= len(self.link_decisions) for index in mapping):
            raise ValueError("TeX mapping contains an invalid source index")
        tex_index_by_id = {
            row.tex_id: index for index, row in enumerate(self.link_decisions)
        }
        expected_mapping: dict[int, int] = {}
        for final_index, identity in enumerate(self.statement_identity_decisions):
            if identity.tex_id is None:
                continue
            tex_index = tex_index_by_id.get(identity.tex_id)
            if tex_index is None:
                raise ValueError(
                    "reconciled TeX identity is absent from statement decisions"
                )
            expected_mapping[tex_index] = final_index
            if identity.llm_stable_id is not None:
                link = self.link_decisions[tex_index]
                if (
                    link.outcome != "linked"
                    or link.llm_stable_id != identity.llm_stable_id
                ):
                    raise ValueError(
                        "reconciled linked identity disagrees with statement decision"
                    )
        if mapping != expected_mapping:
            raise ValueError("TeX mapping disagrees with reconciled identities")
        for tex_index, final_index in mapping.items():
            if (
                self.statement_identity_decisions[final_index].tex_id
                != self.link_decisions[tex_index].tex_id
            ):
                raise ValueError(
                    "reconciled TeX identity is out of final statement order"
                )
        recovery_targets = tuple(
            row.target_tex_index for row in self.reference_recovery_decisions
        )
        if recovery_targets != tuple(sorted(set(recovery_targets))):
            raise ValueError("reference recovery targets must be sorted and unique")
        for row in self.reference_recovery_decisions:
            if row.target_tex_index >= len(self.link_decisions):
                raise ValueError("reference recovery target is outside TeX statements")
            if row.target_tex_id != self.link_decisions[row.target_tex_index].tex_id:
                raise ValueError(
                    "reference recovery target identity disagrees with TeX"
                )
            if any(
                index >= len(self.link_decisions) for index in row.source_tex_indices
            ):
                raise ValueError("reference recovery source is outside TeX statements")
            if row.final_index is not None and not 0 <= row.final_index < len(
                self.statements
            ):
                raise ValueError("reference recovery final index is outside the union")
            if row.llm_index is not None and row.llm_index >= len(self.statements):
                raise ValueError("reference recovery LLM index is outside the union")
            if (
                row.action in {"aliased", "admitted"}
                and mapping.get(row.target_tex_index) != row.final_index
            ):
                raise ValueError(
                    "recovered reference target is absent from TeX mapping"
                )
            target_link = self.link_decisions[row.target_tex_index]
            if row.action == "aliased" and target_link.outcome != "linked":
                raise ValueError("reference alias must become an authoritative link")
            if row.action == "admitted" and target_link.outcome != "unlinked":
                raise ValueError(
                    "reference admission must originate from an unlinked row"
                )
        if any(
            index not in mapping
            for index, link in enumerate(self.link_decisions)
            if link.outcome == "linked"
        ):
            raise ValueError("TeX mapping disagrees with linked statement decisions")
        if len({row.proof_id for row in self.proof_decisions}) != len(
            self.proof_decisions
        ):
            raise ValueError("proof decision identities must be unique")
        location_indices = tuple(index for index, _ in self.statement_locations)
        if location_indices != tuple(sorted(set(location_indices))):
            raise ValueError("canonical statement locations must have unique indices")
        if any(
            index < 0 or index >= len(self.statements) for index in location_indices
        ):
            raise ValueError("canonical statement location index is outside the union")
        ordered_locations = sorted(
            (location.span for _, location in self.statement_locations),
            key=lambda span: (span.start, span.end),
        )
        if any(
            left.end > right.start
            for left, right in zip(
                ordered_locations, ordered_locations[1:], strict=False
            )
        ):
            raise ValueError("canonical statement locations must not overlap")
        link_index_by_tex_id = {
            row.tex_id: index for index, row in enumerate(self.link_decisions)
        }
        for proof in self.proof_decisions:
            if (proof.owner_tex_id is None) != (proof.owner_tex_index is None):
                raise ValueError(
                    "proof owner identity and index must be present together"
                )
            if proof.owner_tex_index is not None:
                if (
                    link_index_by_tex_id.get(proof.owner_tex_id or "")
                    != proof.owner_tex_index
                ):
                    raise ValueError(
                        "proof owner identity disagrees with statement link"
                    )
                if proof.owner_final_index != mapping.get(proof.owner_tex_index):
                    raise ValueError(
                        "proof owner final index disagrees with TeX mapping"
                    )
            if proof.owner_final_index is not None and not (
                0 <= proof.owner_final_index < len(self.statements)
            ):
                raise ValueError("proof decision contains an invalid owner final index")
            if proof.accepted and proof.owner_final_index is None:
                raise ValueError("accepted proof requires a mapped owner")
        accepted_owner_indices = [
            proof.owner_final_index
            for proof in self.proof_decisions
            if proof.accepted and proof.owner_final_index is not None
        ]
        if len(accepted_owner_indices) != len(set(accepted_owner_indices)):
            raise ValueError("a final statement can accept at most one TeX proof")

    def final_index_for_tex(self, tex_index: int) -> int | None:
        return dict(self.tex_to_final_index).get(tex_index)


__all__ = [
    "MergedRowRecoveryAction",
    "MergedRowRecoveryDecision",
    "MergedRowSegmentEvidence",
    "MergedRowSegmentRole",
    "ProofDecision",
    "ProofDecisionKind",
    "RECONCILIATION_POLICY_VERSION",
    "RECONCILIATION_SCHEMA_VERSION",
    "ReferenceRecoveryAction",
    "ReferenceRecoveryDecision",
    "ReconciledStatementPayload",
    "ReconciliationPolicy",
    "ReconciliationResult",
    "StatementTextOrigin",
    "StatementIdentityDecision",
]
