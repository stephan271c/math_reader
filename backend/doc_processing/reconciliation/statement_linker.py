"""One deterministic production-owned TeX/LLM statement linker."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import re
from time import perf_counter
from typing import Literal

from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical,
    normalize_type,
)
from doc_processing.matching.command_evidence import (
    CommandEvidence,
    CommandEvidenceSignature,
)
from doc_processing.matching.content import (
    ContentGateThresholds,
    ContentMatchScores,
    PreparedStatementContent,
)
from doc_processing.matching.statement_identity import (
    StatementPairEvidence,
    collect_statement_pair_evidence,
)
from doc_processing.tex_source.contracts import TexStatementNumberAuthority
from doc_processing.matching.statement_alignment import (
    AssignmentMethod,
    DEFINITIVE_STATEMENT_ALIGNMENT_POLICY,
    InputOrderContract,
    OrderDisposition,
    OrderedStatementRow,
    SelectedStatementEdge,
    StatementAlignmentResult,
    UnlinkedStatementRow,
    align_statements,
)


STATEMENT_LINKER_VERSION = "statement-linker-v8"
STATEMENT_LINK_GATE = DEFINITIVE_STATEMENT_ALIGNMENT_POLICY.admission_gates[0]
STATEMENT_PARTIAL_LINK_GATE = DEFINITIVE_STATEMENT_ALIGNMENT_POLICY.admission_gates[1]
MAX_LINK_COMMAND_OBSERVATIONS = 16
STATEMENT_IDENTITY_CORRECTION_MIN_MARGIN = 0.08
STATEMENT_IDENTITY_CORRECTION_GATE = ContentGateThresholds(6, 0.95, 0.95, 0.92)

StatementLinkOutcome = Literal["linked", "unlinked"]
StatementLinkMethod = Literal[
    "definitive_alignment",
    "merged_row_recovery",
    "reference_recovery",
]
StatementNoLinkReason = Literal[
    "no_admissible_pair",
    "admissible_pair_assigned_elsewhere",
    "label_identity_conflict",
]
StatementCorrectionReason = Literal[
    "eligible",
    "semantic_conflict",
    "weak_content",
    "untrusted_order",
    "insufficient_margin",
    "untrusted_tex_authority",
    "ocr_contradiction",
]

_CANONICAL_AUTHOR_LABEL_RE = re.compile(r"^(?:[A-Za-z]?\d+(?:\.\d+)*|[A-Za-z]+)$")


def canonical_author_label(raw_label: object) -> str | None:
    """Return a clean author-facing statement label suitable for identity policy."""

    label = normalize_label_canonical(raw_label)
    if label is None or _CANONICAL_AUTHOR_LABEL_RE.fullmatch(label) is None:
        return None
    return label


@dataclass(frozen=True, slots=True)
class StatementLinkIdentityConflict:
    """Bounded, body-free evidence for a rejected statement identity."""

    tex_id: str
    llm_stable_id: str
    tex_label: str
    llm_label: str
    tex_type: str | None
    llm_type: str | None
    llm_start_offset: int | None
    llm_end_offset: int | None
    exact_safe: bool
    scores: ContentMatchScores
    command_evidence_category: str
    evidence: Literal["canonical_unequal_author_labels"] = (
        "canonical_unequal_author_labels"
    )

    def __post_init__(self) -> None:
        if not self.tex_id or self.tex_id.strip() != self.tex_id:
            raise ValueError(
                "statement identity conflict requires a stable TeX identity"
            )
        if not self.llm_stable_id or self.llm_stable_id.strip() != self.llm_stable_id:
            raise ValueError(
                "statement identity conflict requires a stable LLM identity"
            )
        if (
            not isinstance(self.exact_safe, bool)
            or not isinstance(self.scores, ContentMatchScores)
            or not self.command_evidence_category
        ):
            raise ValueError("statement identity conflict requires selected-edge facts")
        if (
            canonical_author_label(self.tex_label) != self.tex_label
            or canonical_author_label(self.llm_label) != self.llm_label
            or self.tex_label == self.llm_label
        ):
            raise ValueError("statement identity conflict requires unequal labels")
        if (self.llm_start_offset is None) != (self.llm_end_offset is None):
            raise ValueError("statement identity conflict offsets must occur together")
        if self.llm_start_offset is not None and (
            isinstance(self.llm_start_offset, bool)
            or isinstance(self.llm_end_offset, bool)
            or not isinstance(self.llm_start_offset, int)
            or not isinstance(self.llm_end_offset, int)
            or self.llm_start_offset < 0
            or self.llm_start_offset >= self.llm_end_offset
        ):
            raise ValueError("statement identity conflict offsets are invalid")

    def to_payload(self) -> dict[str, object]:
        return {
            "evidence": self.evidence,
            "tex_id": self.tex_id,
            "llm_stable_id": self.llm_stable_id,
            "tex_label": self.tex_label,
            "llm_label": self.llm_label,
            "tex_type": self.tex_type,
            "llm_type": self.llm_type,
            "llm_start_offset": self.llm_start_offset,
            "llm_end_offset": self.llm_end_offset,
            "exact_safe": self.exact_safe,
            "scores": _scores_payload(self.scores),
            "command_evidence_category": self.command_evidence_category,
        }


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

    def to_payload(self) -> dict[str, str | int | float]:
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
    identity_conflicts: tuple[StatementLinkIdentityConflict, ...]
    diagnostics: StatementLinkDiagnostics | None


@dataclass(frozen=True, slots=True)
class StatementLinkTexRow:
    """One stable TeX row prepared for statement linking."""

    tex_id: str
    content: PreparedStatementContent
    command_content: PreparedStatementContent | None = None
    raw_command_content: PreparedStatementContent | None = None
    sequence_index: int | None = None
    author_label: str | None = None
    canonical_type: str | None = None
    number_authority: TexStatementNumberAuthority | None = None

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
        if self.number_authority is not None and not isinstance(
            self.number_authority, TexStatementNumberAuthority
        ):
            raise TypeError("statement-link number authority must be typed")


@dataclass(frozen=True, slots=True)
class StatementLinkLlmRow:
    """One stable LLM row prepared for statement linking."""

    llm_stable_id: str
    content: PreparedStatementContent
    sequence_index: int | None = None
    author_label: str | None = None
    canonical_type: str | None = None
    start_offset: int | None = None
    end_offset: int | None = None
    ocr_heading_type: str | None = None
    ocr_heading_label: str | None = None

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
        if (self.start_offset is None) != (self.end_offset is None):
            raise ValueError("statement-link LLM offsets must occur together")
        if self.start_offset is not None and (
            isinstance(self.start_offset, bool)
            or isinstance(self.end_offset, bool)
            or not isinstance(self.start_offset, int)
            or not isinstance(self.end_offset, int)
            or self.start_offset < 0
            or self.start_offset >= self.end_offset
        ):
            raise ValueError("statement-link LLM offsets are invalid")


@dataclass(frozen=True, slots=True)
class StatementCorrectionEligibility:
    """One body-free decision shared by linking and identity reconciliation."""

    tex_id: str
    llm_stable_id: str
    link_method: StatementLinkMethod
    assignment_method: AssignmentMethod | None
    order_disposition: OrderDisposition | None
    exact_safe: bool
    scores: ContentMatchScores
    content_threshold_passed: bool
    correction_margin: float | None
    margin_passed: bool | None
    tex_authority_qualified: bool
    tex_canonical_type: str | None
    ocr_heading_type: str | None
    ocr_heading_label: str | None
    ocr_type_contradiction: bool
    ocr_label_contradiction: bool
    content_eligible: bool
    type_correction_eligible: bool
    label_correction_eligible: bool
    reason: StatementCorrectionReason

    def __post_init__(self) -> None:
        if not self.tex_id or not self.llm_stable_id:
            raise ValueError("correction eligibility requires stable link identities")
        if not isinstance(self.scores, ContentMatchScores):
            raise TypeError("correction eligibility requires typed content scores")
        if self.correction_margin is not None and not 0 <= self.correction_margin <= 1:
            raise ValueError("correction eligibility margin must be within [0, 1]")
        if self.margin_passed is not None and self.correction_margin is None:
            raise ValueError("correction margin outcome requires a measured margin")
        if self.type_correction_eligible != (
            self.content_eligible and not self.ocr_type_contradiction
        ):
            raise ValueError("type correction eligibility disagrees with its facts")
        if self.label_correction_eligible != (
            self.content_eligible
            and self.tex_authority_qualified
            and not self.ocr_label_contradiction
        ):
            raise ValueError("label correction eligibility disagrees with its facts")

    def to_payload(self) -> dict[str, object]:
        """Serialize bounded identity evidence without statement bodies."""

        return {
            "tex_id": self.tex_id,
            "llm_stable_id": self.llm_stable_id,
            "content_method": self.assignment_method or self.link_method,
            "exact_safe": self.exact_safe,
            "content_threshold_passed": self.content_threshold_passed,
            "correction_margin": self.correction_margin,
            "margin_passed": self.margin_passed,
            "tex_authority_qualified": self.tex_authority_qualified,
            "ocr_type_contradiction": self.ocr_type_contradiction,
            "ocr_label_contradiction": self.ocr_label_contradiction,
            "type_correction_eligible": self.type_correction_eligible,
            "label_correction_eligible": self.label_correction_eligible,
            "reason": self.reason,
        }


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


def _signature_is_bounded(signature: CommandEvidenceSignature | None) -> bool:
    return signature is None or (
        len(signature.lossy_commands) <= MAX_LINK_COMMAND_OBSERVATIONS
        and len(signature.unknown_commands) <= MAX_LINK_COMMAND_OBSERVATIONS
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
    identity_conflict: StatementLinkIdentityConflict | None = None
    correction_eligibility: StatementCorrectionEligibility | None = field(
        default=None, compare=False
    )
    link_method: StatementLinkMethod = "definitive_alignment"
    linker_version: str = STATEMENT_LINKER_VERSION
    assignment_method: AssignmentMethod | None = field(default=None, compare=False)
    order_disposition: OrderDisposition | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if not self.tex_id or self.tex_id.strip() != self.tex_id:
            raise ValueError("statement link requires a stable TeX identity")
        if self.linker_version != STATEMENT_LINKER_VERSION:
            raise ValueError("unsupported statement linker version")
        if self.link_method not in {
            "definitive_alignment",
            "merged_row_recovery",
            "reference_recovery",
        }:
            raise ValueError("unsupported statement link method")
        if self.outcome == "unlinked" and self.link_method != "definitive_alignment":
            raise ValueError("only linked statements can use recovery link provenance")
        if self.outcome == "linked":
            if (
                not self.llm_stable_id
                or self.llm_stable_id.strip() != self.llm_stable_id
                or not isinstance(self.exact_safe, bool)
                or not isinstance(self.scores, ContentMatchScores)
                or self.tie_break_id != f"{self.tex_id}|{self.llm_stable_id}"
                or not isinstance(self.command_evidence, CommandEvidence)
                or self.reason is not None
                or self.identity_conflict is not None
                or not isinstance(
                    self.correction_eligibility, StatementCorrectionEligibility
                )
            ):
                raise ValueError("linked statement decision has incomplete evidence")
            if not all(
                _signature_is_bounded(signature)
                for signature in (
                    self.command_evidence.source_signature,
                    self.command_evidence.candidate_signature,
                    self.command_evidence.raw_source_signature,
                )
            ):
                raise ValueError("linked statement command evidence must be bounded")
            if (
                self.correction_eligibility.tex_id != self.tex_id
                or self.correction_eligibility.llm_stable_id != self.llm_stable_id
                or self.correction_eligibility.link_method != self.link_method
            ):
                raise ValueError("linked correction eligibility has the wrong identity")
            return
        if self.outcome != "unlinked":
            raise ValueError("unknown statement link outcome")
        if (
            self.llm_stable_id is not None
            or self.exact_safe is not None
            or self.scores is not None
            or self.tie_break_id is not None
            or self.command_evidence is not None
            or self.correction_eligibility is not None
            or self.reason
            not in {
                "no_admissible_pair",
                "admissible_pair_assigned_elsewhere",
                "label_identity_conflict",
            }
        ):
            raise ValueError("unlinked statement decision has contradictory evidence")
        if (self.reason == "label_identity_conflict") != isinstance(
            self.identity_conflict, StatementLinkIdentityConflict
        ):
            raise ValueError("label-conflicted decisions require bounded evidence")

    def to_payload(self) -> dict[str, object]:
        """Serialize the fixed link schema without statement bodies."""

        return {
            "linker_version": self.linker_version,
            "link_method": self.link_method,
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
            "identity_conflict": (
                self.identity_conflict.to_payload()
                if self.identity_conflict is not None
                else None
            ),
            "correction_eligibility": (
                self.correction_eligibility.to_payload()
                if self.correction_eligibility is not None
                else None
            ),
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


def _identity_conflict(
    tex: StatementLinkTexRow,
    llm: StatementLinkLlmRow,
    *,
    exact_safe: bool,
    scores: ContentMatchScores,
    command_evidence: CommandEvidence,
) -> StatementLinkIdentityConflict | None:
    tex_label = canonical_author_label(tex.author_label)
    llm_label = canonical_author_label(llm.author_label)
    if tex_label is None or llm_label is None or tex_label == llm_label:
        return None
    return StatementLinkIdentityConflict(
        tex_id=tex.tex_id,
        llm_stable_id=llm.llm_stable_id,
        tex_label=tex_label,
        llm_label=llm_label,
        tex_type=normalize_type(tex.canonical_type),
        llm_type=normalize_type(llm.canonical_type),
        llm_start_offset=llm.start_offset,
        llm_end_offset=llm.end_offset,
        exact_safe=exact_safe,
        scores=scores,
        command_evidence_category=command_evidence.category,
    )


def _evidence_strength(scores: ContentMatchScores) -> float:
    return (
        scores.multiset_recall + scores.multiset_precision + scores.ordered_similarity
    ) / 3.0


def _correction_margin(
    selected_tex: StatementLinkTexRow,
    selected_llm: StatementLinkLlmRow,
    *,
    tex_rows: Sequence[StatementLinkTexRow],
    llm_rows: Sequence[StatementLinkLlmRow],
    selected_scores: ContentMatchScores,
) -> float:
    """Return the selected edge's bounded margin over either endpoint's rivals."""

    selected_strength = _evidence_strength(selected_scores)
    rivals: list[float] = []
    for llm in llm_rows:
        if llm.llm_stable_id == selected_llm.llm_stable_id:
            continue
        evidence = collect_statement_pair_evidence(
            selected_tex.content,
            llm.content,
            command_source=selected_tex.command_content,
            raw_command_source=selected_tex.raw_command_content,
        )
        if (
            evidence.command_evidence.category != "explicit_semantic_operator_conflict"
            and DEFINITIVE_STATEMENT_ALIGNMENT_POLICY.admits(evidence)
        ):
            rivals.append(_evidence_strength(evidence.scores))
    for tex in tex_rows:
        if tex.tex_id == selected_tex.tex_id:
            continue
        evidence = collect_statement_pair_evidence(
            tex.content,
            selected_llm.content,
            command_source=tex.command_content,
            raw_command_source=tex.raw_command_content,
        )
        if (
            evidence.command_evidence.category != "explicit_semantic_operator_conflict"
            and DEFINITIVE_STATEMENT_ALIGNMENT_POLICY.admits(evidence)
        ):
            rivals.append(_evidence_strength(evidence.scores))
    return max(0.0, min(1.0, selected_strength - max(rivals, default=0.0)))


def statement_correction_eligibility(
    *,
    tex_id: str,
    llm_stable_id: str,
    link_method: StatementLinkMethod,
    assignment_method: AssignmentMethod | None,
    order_disposition: OrderDisposition | None,
    exact_safe: bool,
    scores: ContentMatchScores,
    command_evidence: CommandEvidence,
    correction_margin: float | None,
    number_authority: TexStatementNumberAuthority | None,
    tex_canonical_type: str | None,
    ocr_heading_type: str | None,
    ocr_heading_label: str | None,
) -> StatementCorrectionEligibility:
    """Evaluate identity correction once for every accepted link."""

    threshold_passed = STATEMENT_IDENTITY_CORRECTION_GATE.accepts(scores)
    semantic_conflict = (
        command_evidence.category == "explicit_semantic_operator_conflict"
    )
    margin_passed = (
        correction_margin >= STATEMENT_IDENTITY_CORRECTION_MIN_MARGIN
        if correction_margin is not None
        else None
    )
    if semantic_conflict:
        content_eligible = False
        content_reason: StatementCorrectionReason = "semantic_conflict"
    elif assignment_method == "exact_anchor" or (
        link_method != "definitive_alignment" and exact_safe
    ):
        content_eligible = True
        content_reason = "eligible"
    elif link_method != "definitive_alignment":
        content_eligible = threshold_passed
        content_reason = "eligible" if content_eligible else "weak_content"
    elif (
        assignment_method != "monotonic_assignment"
        or order_disposition != "trusted_monotonic"
    ):
        content_eligible = False
        content_reason = "untrusted_order"
    elif not threshold_passed:
        content_eligible = False
        content_reason = "weak_content"
    elif margin_passed is not True:
        content_eligible = False
        content_reason = "insufficient_margin"
    else:
        content_eligible = True
        content_reason = "eligible"

    heading_type = normalize_type(ocr_heading_type)
    source_type = normalize_type(tex_canonical_type)
    heading_label = canonical_author_label(ocr_heading_label)
    authority_qualified = bool(
        number_authority is not None and number_authority.authoritative
    )
    trusted_label = (
        canonical_author_label(number_authority.display_number)
        if authority_qualified and number_authority is not None
        else None
    )
    label_contradiction = bool(
        trusted_label is not None
        and heading_label is not None
        and trusted_label != heading_label
    )
    type_contradiction = bool(
        source_type is not None
        and source_type != "other"
        and heading_type is not None
        and heading_type != "other"
        and source_type != heading_type
    )
    # Source type mapping remains independent of AUX number authority. OCR type
    # is retained as evidence, while only a visible number contradiction vetoes
    # the qualified TeX/AUX identity correction.
    type_eligible = content_eligible and not type_contradiction
    label_eligible = (
        content_eligible and authority_qualified and not label_contradiction
    )
    if content_reason != "eligible":
        reason = content_reason
    elif type_contradiction or label_contradiction:
        reason = "ocr_contradiction"
    elif not authority_qualified:
        reason = "untrusted_tex_authority"
    else:
        reason = "eligible"
    return StatementCorrectionEligibility(
        tex_id=tex_id,
        llm_stable_id=llm_stable_id,
        link_method=link_method,
        assignment_method=assignment_method,
        order_disposition=order_disposition,
        exact_safe=exact_safe,
        scores=scores,
        content_threshold_passed=threshold_passed,
        correction_margin=correction_margin,
        margin_passed=margin_passed,
        tex_authority_qualified=authority_qualified,
        tex_canonical_type=source_type,
        ocr_heading_type=heading_type,
        ocr_heading_label=heading_label,
        ocr_type_contradiction=type_contradiction,
        ocr_label_contradiction=label_contradiction,
        content_eligible=content_eligible,
        type_correction_eligible=type_eligible,
        label_correction_eligible=label_eligible,
        reason=reason,
    )


@dataclass(frozen=True, slots=True)
class AcceptedStatementLink:
    """Canonical accepted link plus the normalized heading facts it publishes."""

    decision: StatementLinkDecision
    correction_eligibility: StatementCorrectionEligibility

    def __post_init__(self) -> None:
        if self.decision.correction_eligibility is not self.correction_eligibility:
            raise ValueError("accepted link must expose its decision eligibility")

    @property
    def ocr_heading_type(self) -> str | None:
        return self.correction_eligibility.ocr_heading_type

    @property
    def ocr_heading_label(self) -> str | None:
        return self.correction_eligibility.ocr_heading_label


def construct_accepted_statement_link(
    *,
    tex_id: str,
    llm_stable_id: str,
    evidence: StatementPairEvidence,
    link_method: StatementLinkMethod,
    number_authority: TexStatementNumberAuthority | None,
    tex_canonical_type: str | None,
    ocr_heading_type: str | None,
    ocr_heading_label: str | None,
    assignment_method: AssignmentMethod | None = None,
    order_disposition: OrderDisposition | None = None,
    correction_margin: float | None = None,
) -> AcceptedStatementLink:
    """Construct every durable accepted link from one canonical evidence value."""

    command_evidence = _bounded_command_evidence(evidence.command_evidence)
    eligibility = statement_correction_eligibility(
        tex_id=tex_id,
        llm_stable_id=llm_stable_id,
        link_method=link_method,
        assignment_method=assignment_method,
        order_disposition=order_disposition,
        exact_safe=evidence.exact_safe_equal,
        scores=evidence.scores,
        command_evidence=command_evidence,
        correction_margin=correction_margin,
        number_authority=number_authority,
        tex_canonical_type=tex_canonical_type,
        ocr_heading_type=ocr_heading_type,
        ocr_heading_label=ocr_heading_label,
    )
    decision = StatementLinkDecision(
        tex_id=tex_id,
        outcome="linked",
        llm_stable_id=llm_stable_id,
        exact_safe=evidence.exact_safe_equal,
        scores=evidence.scores,
        tie_break_id=f"{tex_id}|{llm_stable_id}",
        command_evidence=command_evidence,
        reason=None,
        correction_eligibility=eligibility,
        link_method=link_method,
        assignment_method=assignment_method,
        order_disposition=order_disposition,
    )
    return AcceptedStatementLink(
        decision=decision,
        correction_eligibility=eligibility,
    )


def _edge_accepted_link(
    *,
    edge: SelectedStatementEdge,
    alignment: StatementAlignmentResult,
    tex: StatementLinkTexRow,
    llm: StatementLinkLlmRow,
    tex_rows: Sequence[StatementLinkTexRow],
    llm_rows: Sequence[StatementLinkLlmRow],
) -> AcceptedStatementLink:
    evidence = edge.evidence
    margin = (
        1.0
        if edge.assignment_method == "exact_anchor"
        else _correction_margin(
            tex,
            llm,
            tex_rows=tex_rows,
            llm_rows=llm_rows,
            selected_scores=evidence.scores,
        )
        if edge.assignment_method == "monotonic_assignment"
        and alignment.order_disposition == "trusted_monotonic"
        and STATEMENT_IDENTITY_CORRECTION_GATE.accepts(evidence.scores)
        else None
    )
    return construct_accepted_statement_link(
        tex_id=tex.tex_id,
        llm_stable_id=llm.llm_stable_id,
        evidence=evidence,
        link_method="definitive_alignment",
        assignment_method=edge.assignment_method,
        order_disposition=alignment.order_disposition,
        correction_margin=margin,
        number_authority=tex.number_authority,
        tex_canonical_type=tex.canonical_type,
        ocr_heading_type=llm.ocr_heading_type,
        ocr_heading_label=llm.ocr_heading_label,
    )


def link_statements(
    tex_rows: Sequence[StatementLinkTexRow],
    llm_rows: Sequence[StatementLinkLlmRow],
    *,
    order_contract: InputOrderContract = "trusted",
    diagnostics_enabled: bool = False,
) -> StatementLinkRun:
    """Link rows, rerunning assignment when label conflicts shadow valid edges."""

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
    tex_by_id = {row.tex_id: row for row in ordered_tex}
    llm_by_id = {row.llm_stable_id: row for row in ordered_llm}
    started = perf_counter() if diagnostics_enabled else None
    alignment = align_statements(
        source_rows,
        candidate_rows,
        order_contract=order_contract,
        policy=DEFINITIVE_STATEMENT_ALIGNMENT_POLICY,
        collect_diagnostics=diagnostics_enabled,
    )
    rejected_pairs: set[tuple[str, str]] = set()
    rejected_conflicts: dict[tuple[str, str], StatementLinkIdentityConflict] = {}
    accepted_link_by_pair: dict[tuple[str, str], AcceptedStatementLink] = {}
    while True:
        newly_rejected: set[tuple[str, str]] = set()
        for edge in alignment.selected_edges:
            tex = tex_by_id[edge.source_id]
            llm = llm_by_id[edge.candidate_id]
            accepted_link = _edge_accepted_link(
                edge=edge,
                alignment=alignment,
                tex=tex,
                llm=llm,
                tex_rows=ordered_tex,
                llm_rows=ordered_llm,
            )
            accepted_link_by_pair[(edge.source_id, edge.candidate_id)] = accepted_link
            conflict = _identity_conflict(
                tex,
                llm,
                exact_safe=edge.evidence.exact_safe_equal,
                scores=edge.evidence.scores,
                command_evidence=edge.evidence.command_evidence,
            )
            if conflict is None:
                continue
            if not (
                accepted_link.correction_eligibility.content_eligible
                and accepted_link.correction_eligibility.tex_authority_qualified
            ):
                pair = (edge.source_id, edge.candidate_id)
                newly_rejected.add(pair)
                rejected_conflicts[pair] = conflict
        newly_rejected -= rejected_pairs
        if not newly_rejected:
            break
        rejected_pairs.update(newly_rejected)
        alignment = align_statements(
            source_rows,
            candidate_rows,
            order_contract=order_contract,
            policy=DEFINITIVE_STATEMENT_ALIGNMENT_POLICY,
            excluded_pairs=rejected_pairs,
            collect_diagnostics=diagnostics_enabled,
        )
    identity_conflicts = tuple(
        rejected_conflicts[pair] for pair in sorted(rejected_conflicts)
    )
    elapsed_seconds = perf_counter() - started if started is not None else 0.0
    edge_by_tex = {edge.source_id: edge for edge in alignment.selected_edges}
    conflict_by_tex = {row.tex_id: row for row in identity_conflicts}
    unlinked_by_tex = {
        row.stable_id: row for row in alignment.unlinked_rows if row.side == "source"
    }
    decisions: list[StatementLinkDecision] = []
    for tex in sorted(ordered_tex, key=lambda row: row.tex_id):
        edge = edge_by_tex.get(tex.tex_id)
        if edge is None:
            unlinked = unlinked_by_tex[tex.tex_id]
            conflict = conflict_by_tex.get(tex.tex_id)
            decisions.append(
                StatementLinkDecision(
                    tex_id=tex.tex_id,
                    outcome="unlinked",
                    llm_stable_id=None,
                    exact_safe=None,
                    scores=None,
                    tie_break_id=None,
                    command_evidence=None,
                    reason=(
                        "label_identity_conflict"
                        if conflict is not None
                        else _production_no_link_reason(unlinked)
                    ),
                    identity_conflict=conflict,
                )
            )
            continue
        decisions.append(
            accepted_link_by_pair[(edge.source_id, edge.candidate_id)].decision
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
    return StatementLinkRun(
        decisions=decision_rows,
        identity_conflicts=identity_conflicts,
        diagnostics=diagnostics,
    )


__all__ = [
    "AcceptedStatementLink",
    "MAX_LINK_COMMAND_OBSERVATIONS",
    "STATEMENT_LINKER_VERSION",
    "STATEMENT_LINK_GATE",
    "StatementCorrectionEligibility",
    "StatementLinkIdentityConflict",
    "StatementLinkDecision",
    "StatementLinkDiagnostics",
    "StatementLinkLlmRow",
    "StatementLinkMethod",
    "StatementLinkRun",
    "StatementLinkTexRow",
    "canonical_author_label",
    "construct_accepted_statement_link",
    "link_statements",
    "statement_correction_eligibility",
]
