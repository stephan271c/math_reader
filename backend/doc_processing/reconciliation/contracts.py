"""Typed output of the TeX/LLM Markdown-fragment reconciliation pass."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Literal, TypedDict

from doc_processing.matching.content import ContentGateThresholds, ContentMatchScores
from doc_processing.text_spans import TextSpan
from doc_processing.tex_source.contracts import ProofOwnershipResolution

from .source_order import SourceOrderSearchDecision

if TYPE_CHECKING:
    from doc_processing.extraction.contracts import ExtractedReferencePayload
    from doc_processing.extraction.statement_location import (
        CanonicalStatementLocation,
        SpanLocationEvidence,
    )
    from doc_processing.matching.statement_alignment import (
        StatementAlignmentObservation,
    )
    from .statement_identity import StatementIdentityDecision


RECONCILIATION_POLICY_VERSION = "tex-llm-fragments-v1"

StatementTextOrigin = Literal["llm", "ocr", "tex"]
TexRenderAdmissionStatus = Literal["usable", "ignored"]
TexRenderAdmissionReason = Literal[
    "usable",
    "unavailable_extraction",
    "unexecuted_occurrence",
    "ambiguous_environment",
    "unsupported_type_mapping",
    "projection_missing",
    "projection_not_exact",
]
TexAuthorNumberState = Literal["known", "unnumbered", "unknown"]
StatementPairOutcome = Literal["paired", "unpaired"]
StatementPairRelationship = Literal[
    "tex_contains_llm",
    "llm_contains_tex",
    "partial_overlap",
    "content_aligned",
    "none",
]
StatementFragmentKind = Literal[
    "llm",
    "paired_containment",
    "paired_overlap",
    "paired_content",
    "tex_standalone",
    "llm_truncated",
]
TexProofAdmissionStatus = Literal["usable", "ignored"]
TexProofAdmissionReason = Literal[
    "usable",
    "unresolved_owner",
    "owner_not_admitted",
    "unexecuted_occurrence",
    "malformed_boundaries",
    "projection_missing",
    "projection_not_exact",
    "owner_conflict",
]
CanonicalProofOrigin = Literal[
    "ocr_from_tex",
    "projected_tex",
    "retained_llm",
    "none",
]


class ReconciledStatementPayload(TypedDict):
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
class ReconciliationPolicy:
    """Fixed fragment-location and proof-location thresholds."""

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
        margin = self.approximate_location_min_margin
        if (
            isinstance(margin, bool)
            or not isinstance(margin, (int, float))
            or not math.isfinite(margin)
            or not 0 <= margin <= 1
        ):
            raise ValueError("matching margin must be within [0, 1]")


@dataclass(frozen=True, slots=True)
class TexAuthorNumberDecision:
    state: TexAuthorNumberState
    value: str | None
    reason: str

    def __post_init__(self) -> None:
        if self.state not in {"known", "unnumbered", "unknown"}:
            raise ValueError("unknown TeX author-number state")
        if not self.reason:
            raise ValueError("TeX author-number decision requires a reason")
        if self.state == "known":
            if self.value is None or not self.value.strip():
                raise ValueError("known TeX author number requires a value")
        elif self.value is not None:
            raise ValueError("only known TeX author number can carry a value")

    def to_payload(self) -> dict[str, object]:
        return {"state": self.state, "value": self.value, "reason": self.reason}


@dataclass(frozen=True, slots=True)
class TexRenderAdmissionDecision:
    tex_index: int
    tex_id: str
    status: TexRenderAdmissionStatus
    reason: TexRenderAdmissionReason
    author_number: TexAuthorNumberDecision

    def __post_init__(self) -> None:
        if self.tex_index < 0 or not self.tex_id:
            raise ValueError("TeX admission requires a stable source identity")
        if self.status not in {"usable", "ignored"}:
            raise ValueError("unknown TeX render-admission status")
        if (self.status == "usable") != (self.reason == "usable"):
            raise ValueError("TeX render-admission status and reason disagree")

    def to_payload(self) -> dict[str, object]:
        return {
            "tex_index": self.tex_index,
            "tex_id": self.tex_id,
            "status": self.status,
            "reason": self.reason,
            "author_number": self.author_number.to_payload(),
        }


@dataclass(frozen=True, slots=True)
class StatementPairDecision:
    tex_index: int
    tex_id: str
    outcome: StatementPairOutcome
    relationship: StatementPairRelationship
    llm_index: int | None = None
    llm_stable_id: str | None = None
    scores: ContentMatchScores | None = None
    reason: str = ""

    def __post_init__(self) -> None:
        if self.tex_index < 0 or not self.tex_id or not self.reason:
            raise ValueError(
                "statement pair decision requires bounded identity evidence"
            )
        paired = self.outcome == "paired"
        if self.outcome not in {"paired", "unpaired"}:
            raise ValueError("unknown statement pair outcome")
        if paired != (self.llm_index is not None and self.llm_stable_id is not None):
            raise ValueError("paired statement decision requires one LLM identity")
        if paired != (self.relationship != "none"):
            raise ValueError("statement pair relationship disagrees with outcome")
        if self.llm_index is not None and self.llm_index < 0:
            raise ValueError("statement pair LLM index must be non-negative")

    def to_payload(self) -> dict[str, object]:
        return {
            "tex_index": self.tex_index,
            "tex_id": self.tex_id,
            "outcome": self.outcome,
            "relationship": self.relationship,
            "llm_index": self.llm_index,
            "llm_stable_id": self.llm_stable_id,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class StatementFragmentDecision:
    final_index: int
    kind: StatementFragmentKind
    tex_index: int | None
    llm_index: int | None
    markdown_start_offset: int | None
    markdown_end_offset: int | None
    reason: str

    def __post_init__(self) -> None:
        if self.final_index < 0 or not self.reason:
            raise ValueError("statement fragment decision requires bounded identity")
        if self.tex_index is None and self.llm_index is None:
            raise ValueError("statement fragment requires a TeX or LLM owner")
        if (self.markdown_start_offset is None) != (self.markdown_end_offset is None):
            raise ValueError("statement fragment offsets must occur together")
        if self.markdown_start_offset is not None and (
            self.markdown_start_offset < 0
            or self.markdown_end_offset is None
            or self.markdown_start_offset >= self.markdown_end_offset
        ):
            raise ValueError("statement fragment offsets must be ordered")

    @property
    def has_markdown(self) -> bool:
        return self.markdown_start_offset is not None

    def to_payload(self) -> dict[str, object]:
        return {
            "final_index": self.final_index,
            "kind": self.kind,
            "tex_index": self.tex_index,
            "llm_index": self.llm_index,
            "markdown_start_offset": self.markdown_start_offset,
            "markdown_end_offset": self.markdown_end_offset,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class TexProofAdmissionDecision:
    proof_id: str
    ownership: ProofOwnershipResolution
    owner_tex_index: int | None
    owner_final_index: int | None
    status: TexProofAdmissionStatus
    reason: TexProofAdmissionReason

    @property
    def semantic_owner_resolved(self) -> bool:
        return (
            self.status == "usable"
            and self.ownership.status == "resolved"
            and self.owner_tex_index is not None
            and self.owner_final_index is not None
        )

    @property
    def owner_tex_id(self) -> str | None:
        return self.ownership.owner_statement_id

    @property
    def ownership_method(self) -> str | None:
        return self.ownership.method

    def __post_init__(self) -> None:
        if not self.proof_id:
            raise ValueError("proof admission requires a stable identity")
        if self.status not in {"usable", "ignored"}:
            raise ValueError("unknown proof-admission status")
        if (self.status == "usable") != (self.reason == "usable"):
            raise ValueError("proof-admission status and reason disagree")
        if self.status == "usable" and not self.semantic_owner_resolved:
            raise ValueError("usable proof requires one represented owner")


@dataclass(frozen=True, slots=True)
class CanonicalProofDecision:
    final_index: int
    origin: CanonicalProofOrigin
    tex_proof_id: str | None
    llm_proof_present: bool
    location_method: str | None = None
    markdown_start_offset: int | None = None
    markdown_end_offset: int | None = None

    def __post_init__(self) -> None:
        if self.final_index < 0:
            raise ValueError("canonical proof decision requires a final owner")
        tex_origin = self.origin in {"ocr_from_tex", "projected_tex"}
        if tex_origin != (self.tex_proof_id is not None):
            raise ValueError("canonical proof origin disagrees with TeX provenance")
        if (self.markdown_start_offset is None) != (self.markdown_end_offset is None):
            raise ValueError("proof offsets must occur together")
        if self.markdown_start_offset is not None and (
            self.markdown_start_offset < 0
            or self.markdown_end_offset is None
            or self.markdown_start_offset >= self.markdown_end_offset
        ):
            raise ValueError("proof offsets must be ordered")
        has_geometry = self.markdown_start_offset is not None
        if has_geometry != (self.origin == "ocr_from_tex"):
            raise ValueError("only OCR-from-TeX proof publication carries geometry")
        if has_geometry != (self.location_method is not None):
            raise ValueError("proof geometry requires its location method")
        if self.origin == "retained_llm" and not self.llm_proof_present:
            raise ValueError("retained LLM proof origin requires LLM provenance")
        if self.origin == "none" and self.llm_proof_present:
            raise ValueError(
                "missing canonical proof cannot carry LLM proof provenance"
            )


@dataclass(frozen=True, slots=True)
class PageHintSearchCounts:
    """Aggregate page-hint search routes, emitted only for diagnostics."""

    hinted_searches: int = 0
    page_window_matches: int = 0
    widened_window_matches: int = 0
    monotonic_fallbacks: int = 0
    bound_conflicts: int = 0

    def __post_init__(self) -> None:
        values = (
            self.hinted_searches,
            self.page_window_matches,
            self.widened_window_matches,
            self.monotonic_fallbacks,
            self.bound_conflicts,
        )
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in values
        ):
            raise ValueError("page-hint search counts must be nonnegative integers")
        if (
            self.page_window_matches
            + self.widened_window_matches
            + self.monotonic_fallbacks
            != self.hinted_searches
        ):
            raise ValueError("page-hint search routes must reconcile to total")
        if self.bound_conflicts > self.hinted_searches:
            raise ValueError("page-hint bound conflicts exceed hinted searches")


@dataclass(frozen=True, slots=True)
class ReconciliationResult:
    """One validated final union and the decisions that produced it."""

    statements: tuple[ReconciledStatementPayload, ...]
    statement_text_origins: tuple[StatementTextOrigin, ...]
    render_admission_decisions: tuple[TexRenderAdmissionDecision, ...]
    pair_decisions: tuple[StatementPairDecision, ...]
    fragment_decisions: tuple[StatementFragmentDecision, ...]
    proof_admission_decisions: tuple[TexProofAdmissionDecision, ...]
    canonical_proof_decisions: tuple[CanonicalProofDecision, ...]
    source_order_search_decisions: tuple[SourceOrderSearchDecision, ...]
    statement_identity_decisions: tuple[StatementIdentityDecision, ...]
    tex_to_final_index: tuple[tuple[int, int], ...]
    page_hint_search_counts: PageHintSearchCounts = field(
        default_factory=PageHintSearchCounts
    )
    statement_locations: tuple[
        tuple[int, CanonicalStatementLocation | SpanLocationEvidence], ...
    ] = field(default_factory=tuple, repr=False, compare=False)
    statement_alignment_observation: StatementAlignmentObservation | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    residual_geometry_abstention_count: int = 0
    diagnostics: tuple[str, ...] = ()
    policy_version: str = RECONCILIATION_POLICY_VERSION

    def __post_init__(self) -> None:
        from .statement_identity import StatementIdentityDecision

        count = len(self.statements)
        if not 0 <= self.residual_geometry_abstention_count <= count:
            raise ValueError("residual geometry abstention count is out of range")
        if not (
            len(self.statement_text_origins)
            == len(self.fragment_decisions)
            == len(self.statement_identity_decisions)
            == count
        ):
            raise ValueError("final reconciliation evidence must cover every row")
        for index, (statement, fragment, identity) in enumerate(
            zip(
                self.statements,
                self.fragment_decisions,
                self.statement_identity_decisions,
                strict=True,
            )
        ):
            if statement.get("index") != index or statement.get("system_number") != str(
                index + 1
            ):
                raise ValueError("final statement numbering must be contiguous")
            if (
                not isinstance(statement.get("statement"), str)
                or not statement["statement"].strip()
            ):
                raise ValueError("final statement body must be nonblank")
            if fragment.final_index != index:
                raise ValueError("fragment decision is out of final order")
            if not isinstance(identity, StatementIdentityDecision):
                raise TypeError("statement identities must use the typed contract")
            if statement["type"].casefold() != identity.canonical_type.casefold() or (
                statement["author_label"] != identity.canonical_author_label
            ):
                raise ValueError("published identity disagrees with its decision")
        admission_indices = tuple(
            row.tex_index for row in self.render_admission_decisions
        )
        if admission_indices != tuple(range(len(admission_indices))):
            raise ValueError("TeX admission decisions must cover source order")
        usable_indices = {
            row.tex_index
            for row in self.render_admission_decisions
            if row.status == "usable"
        }
        if {row.tex_index for row in self.pair_decisions} != usable_indices:
            raise ValueError("pair decisions must cover every usable TeX row")
        mapping = dict(self.tex_to_final_index)
        if tuple(sorted(mapping.items())) != self.tex_to_final_index:
            raise ValueError("TeX-to-final mapping must be unique and ordered")
        if set(mapping) != usable_indices or any(
            final_index < 0 or final_index >= count for final_index in mapping.values()
        ):
            raise ValueError(
                "TeX-to-final mapping must cover every usable row and no ignored row"
            )
        if any(
            self.statement_identity_decisions[final_index].tex_index != tex_index
            for tex_index, final_index in mapping.items()
        ):
            raise ValueError(
                "TeX-to-final mapping disagrees with final identity ownership"
            )
        location_indices = tuple(index for index, _ in self.statement_locations)
        if location_indices != tuple(sorted(set(location_indices))):
            raise ValueError("statement locations must have unique ordered indices")
        from doc_processing.extraction.statement_location import (
            CanonicalStatementLocation,
        )

        ordered_spans = [
            location.span
            if isinstance(location, CanonicalStatementLocation)
            else TextSpan(*location.document_span)
            if location.document_span is not None
            else None
            for _, location in self.statement_locations
        ]
        if any(span is None for span in ordered_spans):
            raise ValueError("reconciliation statement locations must carry spans")
        if any(
            left is not None and right is not None and left.end > right.start
            for left, right in zip(ordered_spans, ordered_spans[1:], strict=False)
        ):
            raise ValueError("final statement locations must not overlap")
        proof_ids = tuple(row.proof_id for row in self.proof_admission_decisions)
        if len(proof_ids) != len(set(proof_ids)):
            raise ValueError("proof admission must cover each candidate once")
        usable_proofs = {
            row.proof_id: row
            for row in self.proof_admission_decisions
            if row.status == "usable"
        }
        if any(
            row.owner_tex_index is None
            or mapping.get(row.owner_tex_index) != row.owner_final_index
            for row in usable_proofs.values()
        ):
            raise ValueError("usable proof admission disagrees with final TeX mapping")
        if tuple(row.final_index for row in self.canonical_proof_decisions) != tuple(
            range(count)
        ):
            raise ValueError("canonical proof decisions must cover every final row")
        for decision in self.canonical_proof_decisions:
            proof = self.statements[decision.final_index].get("proof")
            has_published_proof = isinstance(proof, str) and bool(proof.strip())
            if (decision.origin != "none") != has_published_proof:
                raise ValueError(
                    "canonical proof decisions disagree with published payloads"
                )
        if any(
            decision.tex_proof_id not in usable_proofs
            or usable_proofs[decision.tex_proof_id].owner_final_index
            != decision.final_index
            for decision in self.canonical_proof_decisions
            if decision.tex_proof_id is not None
        ):
            raise ValueError("canonical TeX proof publication lacks usable admission")
        if {
            decision.tex_proof_id
            for decision in self.canonical_proof_decisions
            if decision.tex_proof_id is not None
        } != set(usable_proofs):
            raise ValueError("every usable proof must be published exactly once")
        search_subjects = tuple(
            (row.bound.subject_kind, row.bound.subject_id)
            for row in self.source_order_search_decisions
        )
        if len(search_subjects) != len(set(search_subjects)):
            raise ValueError("source-order search decisions must be unique by subject")

    def final_index_for_tex(self, tex_index: int) -> int | None:
        return dict(self.tex_to_final_index).get(tex_index)


__all__ = [
    "CanonicalProofDecision",
    "CanonicalProofOrigin",
    "PageHintSearchCounts",
    "RECONCILIATION_POLICY_VERSION",
    "ReconciledStatementPayload",
    "ReconciliationPolicy",
    "ReconciliationResult",
    "StatementFragmentDecision",
    "StatementFragmentKind",
    "StatementPairDecision",
    "StatementPairOutcome",
    "StatementPairRelationship",
    "StatementTextOrigin",
    "TexAuthorNumberDecision",
    "TexAuthorNumberState",
    "TexRenderAdmissionDecision",
    "TexRenderAdmissionReason",
    "TexRenderAdmissionStatus",
    "TexProofAdmissionDecision",
    "TexProofAdmissionReason",
    "TexProofAdmissionStatus",
]
