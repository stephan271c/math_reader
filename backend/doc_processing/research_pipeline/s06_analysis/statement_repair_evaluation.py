"""Direct selected-identity statement-repair research experiment.

The experiment deliberately separates four authorities: the selected TeX/LLM
identity, an OCR occurrence anchor, a complete replacement body, and local
safety.  It is shadow-only and cannot mutate a reconciled statement.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Literal

from doc_processing.matching.content import (
    ContentMatchScores,
    PreparedStatementContent,
    score_content,
)
from doc_processing.latex_utils.references.normalization import normalize_type
from doc_processing.matching.command_evidence import classify_command_evidence
from doc_processing.reconciliation.statement_body_repair import (
    STATEMENT_BODY_REPAIR_CONTENT_GATE,
    StatementBodyRepairDecision,
    contains_specialized_markup,
    has_material_tex_omission,
    prepare_statement_repair_projection,
    span_conflicts_with_protected_content,
)
from doc_processing.text_spans import TextSpan, spans_overlap
from doc_processing.tex_source.display_projection import TEX_DISPLAY_PROJECTOR_VERSION


REPAIR_EVALUATION_SCHEMA_VERSION = "selected-statement-repair-evaluation-v1"
REPAIR_CASE_ID_VERSION = "selected-statement-repair-case-v1"
REPAIR_CASE_SCHEMA_VERSION = "selected-statement-repair-case-v1"
REPAIR_DECISION_VERSION = "selected-statement-repair-challenger-v1"
REPAIR_LABEL_SCHEMA_VERSION = "selected-statement-repair-review-v1"

RepairSplit = Literal["development", "confirmation"]
ResearchCohort = Literal[
    "selected_identity",
    "retained_only_diagnostic",
    "different_identity_negative",
]
ResearchAction = Literal[
    "not_a_candidate",
    "keep_complete",
    "repair_from_ocr",
    "repair_from_tex",
    "abstain_unsafe_or_ambiguous",
]
LocationKind = Literal[
    "accepted_ocr_exact",
    "existing_llm_canonical",
    "approximate_ocr_anchor",
    "unavailable",
]
AnchorKind = Literal["accepted_ocr_locator", "rejected_partial_ocr"]
NeighborKind = Literal["selected_statement", "proof"]
AnchorDirection = Literal["predecessor", "successor"]
ProductionBodySource = Literal["llm", "ocr", "tex"]


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def canonical_sha256(value: object) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _is_sha256(value: str | None) -> bool:
    return bool(
        value is not None
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def build_repair_case_id(paper_id: str, tex_id: str, llm_stable_id: str) -> str:
    if not paper_id or not tex_id or not llm_stable_id:
        raise ValueError("repair case identity fields must be non-empty")
    raw = f"{REPAIR_CASE_ID_VERSION}|{paper_id}|{tex_id}|{llm_stable_id}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _span_payload(span: TextSpan | None) -> list[int] | None:
    return [span.start, span.end] if span is not None else None


def _scores_payload(scores: ContentMatchScores) -> dict[str, object]:
    return {
        "overlap_count": scores.overlap_count,
        "tex_recall": scores.multiset_recall,
        "ocr_precision": scores.multiset_precision,
        "ordered_similarity": scores.ordered_similarity,
    }


@dataclass(frozen=True, slots=True)
class ArtifactDigest:
    name: str
    role: str
    sha256: str

    def __post_init__(self) -> None:
        if not self.name or not self.role or not _is_sha256(self.sha256):
            raise ValueError("artifact digest requires a name, role, and SHA-256")

    def to_payload(self) -> dict[str, str]:
        return {"name": self.name, "role": self.role, "sha256": self.sha256}


@dataclass(frozen=True, slots=True)
class RepairEvaluationManifest:
    corpus_id: str
    artifacts: tuple[ArtifactDigest, ...]
    source_versions: tuple[tuple[str, str], ...]
    selection_rules: tuple[str, ...]
    exclusions: tuple[str, ...]
    development_papers: tuple[str, ...]
    confirmation_papers: tuple[str, ...]
    positive_enriched_papers: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.corpus_id:
            raise ValueError("repair manifest requires a corpus identity")
        development = set(self.development_papers)
        confirmation = set(self.confirmation_papers)
        if development & confirmation:
            raise ValueError("repair evaluation papers must be paper-disjoint")
        if set(self.positive_enriched_papers) - (development | confirmation):
            raise ValueError("positive-enriched papers must belong to one split")
        for values in (
            self.development_papers,
            self.confirmation_papers,
            self.positive_enriched_papers,
        ):
            if tuple(sorted(set(values))) != values:
                raise ValueError("manifest paper lists must be sorted and unique")
        if tuple(sorted(self.source_versions)) != self.source_versions:
            raise ValueError("source versions must be deterministically ordered")

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema_version": REPAIR_EVALUATION_SCHEMA_VERSION,
            "corpus_id": self.corpus_id,
            "artifacts": [row.to_payload() for row in self.artifacts],
            "source_versions": dict(self.source_versions),
            "selection_rules": list(self.selection_rules),
            "exclusions": list(self.exclusions),
            "splits": {
                "development": list(self.development_papers),
                "confirmation": list(self.confirmation_papers),
                "paper_overlap": [],
            },
            "positive_enriched_papers": list(self.positive_enriched_papers),
        }
        payload["semantic_sha256"] = canonical_sha256(payload)
        return payload


@dataclass(frozen=True, slots=True)
class NeighborAnchor:
    anchor_id: str
    kind: NeighborKind
    direction: AnchorDirection
    span: TextSpan

    def __post_init__(self) -> None:
        if not self.anchor_id:
            raise ValueError("neighbor anchor requires a stable identity")
        if self.kind not in {"selected_statement", "proof"}:
            raise ValueError("neighbor anchor has an unknown kind")
        if self.direction not in {"predecessor", "successor"}:
            raise ValueError("neighbor anchor has an unknown direction")

    def to_payload(self) -> dict[str, object]:
        return {
            "anchor_id": self.anchor_id,
            "kind": self.kind,
            "direction": self.direction,
            "span": _span_payload(self.span),
        }


@dataclass(frozen=True, slots=True)
class OcrCandidateEvidence:
    span: TextSpan
    body: str
    method: str
    scores: ContentMatchScores
    heading_type: str | None = None
    heading_label: str | None = None

    def __post_init__(self) -> None:
        if not self.body.strip() or not self.method:
            raise ValueError("OCR candidate requires a non-empty body and method")
        if self.span.end - self.span.start != len(self.body):
            raise ValueError(
                "OCR candidate body must equal its complete recorded slice"
            )

    def to_payload(self) -> dict[str, object]:
        return {
            "span": _span_payload(self.span),
            "body": self.body,
            "body_sha256": text_sha256(self.body),
            "method": self.method,
            "scores": _scores_payload(self.scores),
            "heading_type": self.heading_type,
            "heading_label": self.heading_label,
        }


@dataclass(frozen=True, slots=True)
class ProductionRepairEvidence:
    """Typed outcome plus digest of one full canonical production decision."""

    action: Literal["keep", "replace_from_ocr", "replace_from_tex"]
    reason: str
    body_source: ProductionBodySource
    final_body_sha256: str | None
    tex_projection_status: Literal["rendered", "best_effort"] | None
    canonical_decision_sha256: str

    def __post_init__(self) -> None:
        expected_source: ProductionBodySource = {
            "keep": "llm",
            "replace_from_ocr": "ocr",
            "replace_from_tex": "tex",
        }[self.action]
        if self.body_source != expected_source:
            raise ValueError("production repair body source disagrees with its action")
        replacement = self.action != "keep"
        if replacement != (self.final_body_sha256 is not None):
            raise ValueError("production replacement requires one final body digest")
        if self.action == "replace_from_tex":
            if self.tex_projection_status not in {"rendered", "best_effort"}:
                raise ValueError("production TeX repair requires projection status")
        elif self.tex_projection_status is not None:
            raise ValueError("only production TeX repair has projection status")
        if not _is_sha256(self.canonical_decision_sha256):
            raise ValueError("canonical production decision digest must be SHA-256")

    @classmethod
    def from_decision(
        cls, decision: StatementBodyRepairDecision
    ) -> ProductionRepairEvidence:
        if decision.action == "replace_from_ocr":
            assert decision.final_ocr_body is not None
            body_source: ProductionBodySource = "ocr"
            final_body_sha256 = text_sha256(decision.final_ocr_body)
        elif decision.action == "replace_from_tex":
            assert decision.final_tex_body is not None
            body_source = "tex"
            final_body_sha256 = text_sha256(decision.final_tex_body)
        else:
            body_source = "llm"
            final_body_sha256 = None
        return cls(
            decision.action,
            decision.reason,
            body_source,
            final_body_sha256,
            decision.tex_projection_status,
            canonical_sha256(decision.to_payload()),
        )

    def to_payload(self) -> dict[str, object]:
        return {
            "action": self.action,
            "reason": self.reason,
            "body_source": self.body_source,
            "final_body_sha256": self.final_body_sha256,
            "tex_projection_status": self.tex_projection_status,
            "canonical_decision_sha256": self.canonical_decision_sha256,
        }


@dataclass(frozen=True, slots=True)
class SelectedStatementRepairCase:
    case_id: str
    paper_id: str
    split: RepairSplit
    cohort: ResearchCohort
    tex_id: str
    canonical_type: str
    llm_stable_id: str
    selection_sources: tuple[str, ...]
    tex_body: str | None
    raw_tex_body: str | None
    llm_body: str | None
    projected_tex_body: str | None
    projection_status: Literal["rendered", "best_effort", "abstained", "missing"]
    projection_version: str | None
    projection_sha256: str | None
    projection_diagnostics: tuple[str, ...]
    locator_reason: str
    accepted_ocr: OcrCandidateEvidence | None
    best_rejected_ocr: OcrCandidateEvidence | None
    runner_up_ocr: OcrCandidateEvidence | None
    existing_llm_location: TextSpan | None
    neighboring_anchors: tuple[NeighborAnchor, ...]
    protected_spans: tuple[TextSpan, ...]
    production_repair: ProductionRepairEvidence | None = None
    related_field_conflict: bool = False
    unsupported_semantic_construct: bool = False
    replay_unavailable_reason: str | None = None

    def __post_init__(self) -> None:
        if self.case_id != build_repair_case_id(
            self.paper_id, self.tex_id, self.llm_stable_id
        ):
            raise ValueError("repair case ID disagrees with selected identities")
        if not self.canonical_type.strip():
            raise ValueError("repair cases require a canonical statement type")
        if tuple(sorted(set(self.selection_sources))) != self.selection_sources:
            raise ValueError("selection sources must be sorted and unique")
        if self.cohort == "selected_identity" and not self.selection_sources:
            raise ValueError("selected cases require an identity authority source")
        if self.replay_unavailable_reason is not None:
            if not self.replay_unavailable_reason.strip():
                raise ValueError("replay-unavailable reason must be non-empty")
            if any(
                value is not None
                for value in (
                    self.tex_body,
                    self.raw_tex_body,
                    self.llm_body,
                    self.projected_tex_body,
                    self.accepted_ocr,
                    self.best_rejected_ocr,
                    self.runner_up_ocr,
                    self.production_repair,
                )
            ):
                raise ValueError(
                    "replay-unavailable case cannot invent content or repair evidence"
                )
            if self.projection_status != "missing":
                raise ValueError(
                    "replay-unavailable case must record missing projection"
                )
        elif not all(
            isinstance(value, str) and value.strip()
            for value in (self.tex_body, self.raw_tex_body, self.llm_body)
        ):
            raise ValueError("repair cases require TeX and LLM statement bodies")
        if self.accepted_ocr is not None and self.locator_reason != "accepted":
            raise ValueError(
                "accepted OCR evidence requires an accepted locator result"
            )
        if self.projection_status in {"rendered", "best_effort"}:
            if (
                self.projected_tex_body is None
                or self.projection_version != TEX_DISPLAY_PROJECTOR_VERSION
                or self.projection_sha256 != text_sha256(self.projected_tex_body)
            ):
                raise ValueError("TeX display projection provenance is incomplete")
        elif any(
            value is not None
            for value in (
                self.projected_tex_body,
                self.projection_version,
                self.projection_sha256,
            )
        ):
            raise ValueError("unavailable projection cannot carry body provenance")
        if self.projection_status == "abstained" and not self.projection_diagnostics:
            raise ValueError("abstained projection requires compact diagnostics")
        if self.production_repair is not None:
            if self.production_repair.action == "replace_from_tex":
                if (
                    self.projected_tex_body is None
                    or self.production_repair.final_body_sha256
                    != text_sha256(self.projected_tex_body)
                    or self.production_repair.tex_projection_status
                    != self.projection_status
                ):
                    raise ValueError(
                        "production TeX repair disagrees with reviewed projection"
                    )
            elif self.production_repair.action == "replace_from_ocr":
                if (
                    self.accepted_ocr is None
                    or self.production_repair.final_body_sha256
                    != text_sha256(self.accepted_ocr.body)
                ):
                    raise ValueError(
                        "production OCR repair disagrees with accepted OCR body"
                    )

    @property
    def identity_selected(self) -> bool:
        return self.cohort == "selected_identity"

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema_version": REPAIR_CASE_SCHEMA_VERSION,
            "case_id": self.case_id,
            "paper_id": self.paper_id,
            "split": self.split,
            "cohort": self.cohort,
            "selected_identity": {
                "tex_id": self.tex_id,
                "canonical_type": self.canonical_type,
                "llm_stable_id": self.llm_stable_id,
                "authority_sources": list(self.selection_sources),
            },
            "bodies": {
                "tex": self.tex_body,
                "raw_tex": self.raw_tex_body,
                "llm": self.llm_body,
                "tex_display_projection": self.projected_tex_body,
            },
            "projection": {
                "status": self.projection_status,
                "version": self.projection_version,
                "sha256": self.projection_sha256,
                "diagnostics": list(self.projection_diagnostics),
                "unsupported_semantic_construct": self.unsupported_semantic_construct,
            },
            "ocr_locator": {
                "reason": self.locator_reason,
                "accepted": self.accepted_ocr.to_payload()
                if self.accepted_ocr
                else None,
                "best_rejected": self.best_rejected_ocr.to_payload()
                if self.best_rejected_ocr
                else None,
                "runner_up": self.runner_up_ocr.to_payload()
                if self.runner_up_ocr
                else None,
            },
            "existing_llm_location": _span_payload(self.existing_llm_location),
            "neighboring_anchors": [
                row.to_payload() for row in self.neighboring_anchors
            ],
            "protected_spans": [_span_payload(span) for span in self.protected_spans],
            "production_repair": (
                self.production_repair.to_payload()
                if self.production_repair is not None
                else None
            ),
            "related_field_conflict": self.related_field_conflict,
            "replay_unavailable_reason": self.replay_unavailable_reason,
        }
        payload["semantic_sha256"] = canonical_sha256(payload)
        return payload


@dataclass(frozen=True, slots=True)
class OccurrenceAnchor:
    kind: AnchorKind
    span: TextSpan
    locator_reason: str

    def to_payload(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "span": _span_payload(self.span),
            "locator_reason": self.locator_reason,
        }


@dataclass(frozen=True, slots=True)
class LocationProvenance:
    kind: LocationKind
    span: TextSpan | None
    exact_final_body_ocr_equality: bool

    def __post_init__(self) -> None:
        if self.kind == "unavailable" and self.span is not None:
            raise ValueError("unavailable location cannot carry a span")
        if self.kind == "accepted_ocr_exact" and (
            self.span is None or not self.exact_final_body_ocr_equality
        ):
            raise ValueError("exact OCR location requires exact body equality")
        if self.kind != "accepted_ocr_exact" and self.exact_final_body_ocr_equality:
            raise ValueError("only accepted OCR provenance may claim body equality")

    def to_payload(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "span": _span_payload(self.span),
            "exact_final_body_ocr_equality": self.exact_final_body_ocr_equality,
        }


@dataclass(frozen=True, slots=True)
class ResearchDecision:
    case_id: str
    action: ResearchAction
    reason: str
    occurrence_anchor: OccurrenceAnchor | None
    proposed_body: str | None
    proposed_body_sha256: str | None
    body_source: Literal["ocr", "tex"] | None
    location: LocationProvenance
    material_omission: bool
    complete_body_source: Literal["ocr", "tex"] | None
    replacement_body_complete: bool
    replacement_body_faithful: bool
    local_safety_passed: bool
    shadow_only: bool = True

    def __post_init__(self) -> None:
        if not self.case_id or not self.reason:
            raise ValueError("research decisions require identity and a compact reason")
        proposed = self.action in {"repair_from_ocr", "repair_from_tex"}
        if proposed != (self.proposed_body is not None):
            raise ValueError("repair actions require exactly one complete body")
        if proposed != (self.body_source is not None):
            raise ValueError("repair actions require exactly one body source")
        if proposed != (self.proposed_body_sha256 is not None):
            raise ValueError("repair actions require exactly one body digest")
        if self.proposed_body is not None and self.proposed_body_sha256 != text_sha256(
            self.proposed_body
        ):
            raise ValueError("proposed repair body digest is inconsistent")
        if self.action == "repair_from_ocr" and (
            self.body_source != "ocr"
            or self.occurrence_anchor is None
            or self.occurrence_anchor.kind != "accepted_ocr_locator"
            or self.location.kind != "accepted_ocr_exact"
        ):
            raise ValueError("OCR repairs require complete exact OCR provenance")
        if self.action == "repair_from_tex" and (
            self.body_source != "tex"
            or self.occurrence_anchor is None
            or self.occurrence_anchor.kind != "rejected_partial_ocr"
            or self.location.exact_final_body_ocr_equality
        ):
            raise ValueError(
                "TeX repairs require a partial anchor and independent location"
            )
        if proposed and not (self.material_omission and self.local_safety_passed):
            raise ValueError("repair proposal requires omission and local safety")
        if self.replacement_body_faithful and not self.replacement_body_complete:
            raise ValueError("faithful replacement body must first be complete")
        if self.replacement_body_complete != (self.complete_body_source is not None):
            raise ValueError("complete body stage requires exactly one body source")
        if proposed and (
            not self.replacement_body_faithful
            or self.complete_body_source != self.body_source
        ):
            raise ValueError(
                "repair proposal requires faithful matching body authority"
            )
        if (
            self.local_safety_passed
            and self.material_omission
            and not (self.replacement_body_complete and self.replacement_body_faithful)
        ):
            raise ValueError(
                "local repair safety follows complete faithful body authority"
            )
        if not self.shadow_only:
            raise ValueError("research decisions cannot grant production authority")

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "decision_version": REPAIR_DECISION_VERSION,
            "evidence_kind": "synthetic_challenger",
            "case_id": self.case_id,
            "action": self.action,
            "reason": self.reason,
            "occurrence_anchor": self.occurrence_anchor.to_payload()
            if self.occurrence_anchor
            else None,
            "proposed_body": self.proposed_body,
            "proposed_body_sha256": self.proposed_body_sha256,
            "body_source": self.body_source,
            "location_provenance": self.location.to_payload(),
            "material_omission": self.material_omission,
            "replacement_body_authority": {
                "source": self.complete_body_source,
                "complete": self.replacement_body_complete,
                "faithful": self.replacement_body_faithful,
            },
            "local_safety_passed": self.local_safety_passed,
            "authority_delta": {
                "statement_type": 0,
                "numbering": 0,
                "proof": 0,
                "equations": 0,
                "references": 0,
                "mapping": 0,
            },
            "shadow_only": self.shadow_only,
        }
        payload["semantic_sha256"] = canonical_sha256(payload)
        return payload


_PARTIAL_MIN_OVERLAP = 3
_PARTIAL_MIN_TEX_RECALL = 0.35
_PARTIAL_MIN_OCR_PRECISION = 0.80
_PARTIAL_MIN_ORDER = 0.55
_CREDIBLE_RUNNER_MARGIN = 0.08


def _candidate_crosses_protected(
    candidate: OcrCandidateEvidence, case: SelectedStatementRepairCase
) -> bool:
    return span_conflicts_with_protected_content(
        candidate.span,
        target_span=None,
        claimed_statement_spans=case.protected_spans,
        proof_spans=(),
    )


def _monotonic_with_neighbors(
    candidate: OcrCandidateEvidence, case: SelectedStatementRepairCase
) -> bool:
    return all(
        neighbor.span.end <= candidate.span.start
        if neighbor.direction == "predecessor"
        else candidate.span.end <= neighbor.span.start
        for neighbor in case.neighboring_anchors
    )


_MAX_EXISTING_LOCATION_DISTANCE = 256


def _agrees_with_existing_location(
    candidate: OcrCandidateEvidence, case: SelectedStatementRepairCase
) -> bool:
    existing = case.existing_llm_location
    if existing is None:
        return True
    if spans_overlap(candidate.span, existing):
        return True
    distance = min(
        abs(candidate.span.start - existing.end),
        abs(existing.start - candidate.span.end),
    )
    return distance <= _MAX_EXISTING_LOCATION_DISTANCE


def _credible_runner(
    best: OcrCandidateEvidence, runner: OcrCandidateEvidence | None
) -> bool:
    if runner is None or runner.span == best.span:
        return False
    return (
        runner.scores.overlap_count >= _PARTIAL_MIN_OVERLAP
        and runner.scores.multiset_precision >= _PARTIAL_MIN_OCR_PRECISION
        and runner.scores.ordered_similarity
        >= best.scores.ordered_similarity - _CREDIBLE_RUNNER_MARGIN
    )


def _partial_anchor(case: SelectedStatementRepairCase) -> OccurrenceAnchor | None:
    best = case.best_rejected_ocr
    if case.locator_reason != "completeness_gate" or best is None:
        return None
    scores = best.scores
    if not (
        scores.overlap_count >= _PARTIAL_MIN_OVERLAP
        and scores.multiset_recall >= _PARTIAL_MIN_TEX_RECALL
        and scores.multiset_precision >= _PARTIAL_MIN_OCR_PRECISION
        and scores.ordered_similarity >= _PARTIAL_MIN_ORDER
    ):
        return None
    if best.heading_type is not None and normalize_type(
        best.heading_type
    ) != normalize_type(case.canonical_type):
        return None
    if (
        best.heading_type is None
        and best.heading_label is None
        and case.existing_llm_location is None
        and not case.neighboring_anchors
    ):
        return None
    if _credible_runner(best, case.runner_up_ocr):
        return None
    if not _monotonic_with_neighbors(best, case) or _candidate_crosses_protected(
        best, case
    ):
        return None
    if not _agrees_with_existing_location(best, case):
        return None
    return OccurrenceAnchor("rejected_partial_ocr", best.span, case.locator_reason)


def _location_for_tex(
    case: SelectedStatementRepairCase, anchor: OccurrenceAnchor
) -> LocationProvenance:
    if case.existing_llm_location is not None:
        return LocationProvenance(
            "existing_llm_canonical", case.existing_llm_location, False
        )
    return LocationProvenance("approximate_ocr_anchor", anchor.span, False)


def _no_repair(
    case: SelectedStatementRepairCase,
    action: ResearchAction,
    reason: str,
    *,
    anchor: OccurrenceAnchor | None = None,
    omission: bool = False,
    complete_body_source: Literal["ocr", "tex"] | None = None,
    body_complete: bool = False,
    body_faithful: bool = False,
    safe: bool = False,
) -> ResearchDecision:
    return ResearchDecision(
        case_id=case.case_id,
        action=action,
        reason=reason,
        occurrence_anchor=anchor,
        proposed_body=None,
        proposed_body_sha256=None,
        body_source=None,
        location=LocationProvenance("unavailable", None, False),
        material_omission=omission,
        complete_body_source=complete_body_source,
        replacement_body_complete=body_complete,
        replacement_body_faithful=body_faithful,
        local_safety_passed=safe,
    )


def evaluate_selected_statement_case(
    case: SelectedStatementRepairCase,
) -> ResearchDecision:
    """Emit exactly one direct research decision for a pair."""

    if not case.identity_selected:
        return _no_repair(case, "not_a_candidate", "identity was not selected")
    if case.replay_unavailable_reason is not None:
        return _no_repair(
            case,
            "abstain_unsafe_or_ambiguous",
            f"production replay unavailable: {case.replay_unavailable_reason}",
        )

    anchor = (
        OccurrenceAnchor(
            "accepted_ocr_locator",
            case.accepted_ocr.span,
            "accepted",
        )
        if case.accepted_ocr is not None
        else _partial_anchor(case)
    )
    if anchor is None:
        reason = (
            "closest OCR occurrence was incomplete but not unambiguous"
            if case.locator_reason == "completeness_gate"
            else "no plausible OCR occurrence"
        )
        return _no_repair(case, "abstain_unsafe_or_ambiguous", reason)

    assert case.tex_body is not None
    assert case.raw_tex_body is not None
    assert case.llm_body is not None
    tex = PreparedStatementContent.from_text(case.tex_body)
    rendered_tex = PreparedStatementContent.from_text(
        prepare_statement_repair_projection(case.projected_tex_body)
        if case.projected_tex_body is not None
        else case.tex_body
    )
    llm = PreparedStatementContent.from_text(case.llm_body)
    ocr_evidence = case.accepted_ocr or case.best_rejected_ocr
    assert ocr_evidence is not None
    effective_ocr_content = PreparedStatementContent.from_text(ocr_evidence.body)
    effective_ocr_scores = score_content(rendered_tex, effective_ocr_content)
    omission = has_material_tex_omission(
        tex,
        llm,
        ocr_recall=effective_ocr_scores.multiset_recall,
    )
    if not omission:
        return _no_repair(
            case,
            "keep_complete",
            "LLM body already covers the selected TeX statement",
            anchor=anchor,
            safe=True,
        )

    if case.accepted_ocr is not None:
        body = case.accepted_ocr.body
        if body == case.llm_body:
            return _no_repair(
                case,
                "abstain_unsafe_or_ambiguous",
                "accepted OCR body equals the incomplete LLM body",
                anchor=anchor,
                omission=True,
            )
        if not STATEMENT_BODY_REPAIR_CONTENT_GATE.accepts(effective_ocr_scores):
            return _no_repair(
                case,
                "abstain_unsafe_or_ambiguous",
                "accepted OCR body lacks sufficient TeX coverage",
                anchor=anchor,
                omission=True,
            )
        command = classify_command_evidence(
            tex,
            effective_ocr_content,
            raw_source=PreparedStatementContent.from_text(case.raw_tex_body),
        )
        if command.category == "explicit_semantic_operator_conflict":
            return _no_repair(
                case,
                "abstain_unsafe_or_ambiguous",
                "accepted OCR body contradicts TeX operators",
                anchor=anchor,
                omission=True,
                complete_body_source="ocr",
                body_complete=True,
            )
        if case.related_field_conflict:
            return _no_repair(
                case,
                "abstain_unsafe_or_ambiguous",
                "omitted content belongs to a related field",
                anchor=anchor,
                omission=True,
                complete_body_source="ocr",
                body_complete=True,
                body_faithful=True,
            )
        if _candidate_crosses_protected(case.accepted_ocr, case):
            return _no_repair(
                case,
                "abstain_unsafe_or_ambiguous",
                "accepted OCR body intersects protected content",
                anchor=anchor,
                omission=True,
                complete_body_source="ocr",
                body_complete=True,
                body_faithful=True,
            )
        if contains_specialized_markup(body):
            return _no_repair(
                case,
                "abstain_unsafe_or_ambiguous",
                "accepted OCR body contains unsupported specialized markup",
                anchor=anchor,
                omission=True,
                complete_body_source="ocr",
                body_complete=True,
                body_faithful=True,
            )
        return ResearchDecision(
            case_id=case.case_id,
            action="repair_from_ocr",
            reason="challenger accepts one complete safe OCR statement body",
            occurrence_anchor=anchor,
            proposed_body=body,
            proposed_body_sha256=text_sha256(body),
            body_source="ocr",
            location=LocationProvenance("accepted_ocr_exact", anchor.span, True),
            material_omission=True,
            complete_body_source="ocr",
            replacement_body_complete=True,
            replacement_body_faithful=True,
            local_safety_passed=True,
        )

    projection = case.projected_tex_body
    if (
        case.projection_status not in {"rendered", "best_effort"}
        or projection is None
        or case.projection_version != TEX_DISPLAY_PROJECTOR_VERSION
        or case.projection_sha256 != text_sha256(projection)
        or case.unsupported_semantic_construct
    ):
        return _no_repair(
            case,
            "abstain_unsafe_or_ambiguous",
            "complete faithful TeX projection is unavailable",
            anchor=anchor,
            omission=True,
        )
    projected = PreparedStatementContent.from_text(
        prepare_statement_repair_projection(projection)
    )
    retained = PreparedStatementContent.from_text(ocr_evidence.body)
    agreement = score_content(projected, retained)
    if not (
        agreement.overlap_count >= _PARTIAL_MIN_OVERLAP
        and agreement.multiset_recall >= _PARTIAL_MIN_TEX_RECALL
        and agreement.multiset_precision >= _PARTIAL_MIN_OCR_PRECISION
        and agreement.ordered_similarity >= _PARTIAL_MIN_ORDER
    ):
        return _no_repair(
            case,
            "abstain_unsafe_or_ambiguous",
            "TeX projection disagrees with retained OCR content",
            anchor=anchor,
            omission=True,
            complete_body_source="tex",
            body_complete=True,
        )
    command = classify_command_evidence(
        projected,
        retained,
        raw_source=PreparedStatementContent.from_text(case.raw_tex_body),
    )
    if command.category == "explicit_semantic_operator_conflict":
        return _no_repair(
            case,
            "abstain_unsafe_or_ambiguous",
            "TeX projection contradicts retained OCR operators",
            anchor=anchor,
            omission=True,
            complete_body_source="tex",
            body_complete=True,
        )
    if case.related_field_conflict:
        return _no_repair(
            case,
            "abstain_unsafe_or_ambiguous",
            "omitted content belongs to a related field",
            anchor=anchor,
            omission=True,
            complete_body_source="tex",
            body_complete=True,
            body_faithful=True,
        )
    if _candidate_crosses_protected(ocr_evidence, case):
        return _no_repair(
            case,
            "abstain_unsafe_or_ambiguous",
            "occurrence intersects a selected statement or proof",
            anchor=anchor,
            omission=True,
            complete_body_source="tex",
            body_complete=True,
            body_faithful=True,
        )
    if contains_specialized_markup(projection):
        return _no_repair(
            case,
            "abstain_unsafe_or_ambiguous",
            "TeX projection contains unsupported specialized markup",
            anchor=anchor,
            omission=True,
            complete_body_source="tex",
            body_complete=True,
            body_faithful=True,
        )
    return ResearchDecision(
        case_id=case.case_id,
        action="repair_from_tex",
        reason="selected identity and partial OCR anchor support the full TeX projection",
        occurrence_anchor=anchor,
        proposed_body=projection,
        proposed_body_sha256=text_sha256(projection),
        body_source="tex",
        location=_location_for_tex(case, anchor),
        material_omission=True,
        complete_body_source="tex",
        replacement_body_complete=True,
        replacement_body_faithful=True,
        local_safety_passed=True,
    )


@dataclass(frozen=True, slots=True)
class RepairReviewLabel:
    case_id: str
    paper_id: str
    split: RepairSplit
    review_status: Literal["complete", "excluded_inspected", "incomplete"]
    expected_action: ResearchAction | None
    expected_body_sha256: str | None
    reviewed_notes: str = ""

    def __post_init__(self) -> None:
        if (
            self.review_status in {"complete", "excluded_inspected"}
            and self.expected_action is None
        ):
            raise ValueError("completed reviews require an expected action")
        expected_repair = self.expected_action in {
            "repair_from_ocr",
            "repair_from_tex",
        }
        if expected_repair != (self.expected_body_sha256 is not None):
            raise ValueError("reviewed repair actions require one body digest")
        if self.expected_body_sha256 is not None and not _is_sha256(
            self.expected_body_sha256
        ):
            raise ValueError("review body digest must be lowercase SHA-256")

    def to_payload(self) -> dict[str, object]:
        return {
            "schema_version": REPAIR_LABEL_SCHEMA_VERSION,
            "case_id": self.case_id,
            "paper_id": self.paper_id,
            "split": self.split,
            "review_status": self.review_status,
            "expected_action": self.expected_action,
            "expected_body_sha256": self.expected_body_sha256,
            "reviewed_notes": self.reviewed_notes,
        }


@dataclass(frozen=True, slots=True)
class _ReviewOutcome:
    case_id: str
    action: ResearchAction
    proposed_body_sha256: str | None


def _production_review_outcomes(
    cases: Sequence[SelectedStatementRepairCase],
) -> tuple[_ReviewOutcome, ...]:
    action_map: dict[
        Literal["keep", "replace_from_ocr", "replace_from_tex"], ResearchAction
    ] = {
        "keep": "keep_complete",
        "replace_from_ocr": "repair_from_ocr",
        "replace_from_tex": "repair_from_tex",
    }
    return tuple(
        _ReviewOutcome(
            case.case_id,
            action_map[case.production_repair.action],
            case.production_repair.final_body_sha256,
        )
        for case in cases
        if case.production_repair is not None
    )


def _confusion(
    decisions: Sequence[ResearchDecision] | Sequence[_ReviewOutcome],
    labels: Mapping[str, RepairReviewLabel],
    *,
    source: Literal["ocr", "tex"] | None = None,
) -> dict[str, object]:
    tp = fp = fn = tn = 0
    reviewed_proposed = reviewed_nonproposed = 0
    examples: list[dict[str, object]] = []
    for decision in decisions:
        label = labels.get(decision.case_id)
        if label is None or label.review_status != "complete":
            continue
        if source is None:
            expected_positive = label.expected_action in {
                "repair_from_ocr",
                "repair_from_tex",
            }
            proposed_positive = decision.action in {
                "repair_from_ocr",
                "repair_from_tex",
            }
        else:
            source_action = "repair_from_ocr" if source == "ocr" else "repair_from_tex"
            expected_positive = label.expected_action == source_action
            proposed_positive = decision.action == source_action
        if proposed_positive:
            reviewed_proposed += 1
        else:
            reviewed_nonproposed += 1
        correct_positive = (
            expected_positive
            and proposed_positive
            and label.expected_action == decision.action
            and label.expected_body_sha256 == decision.proposed_body_sha256
        )
        if correct_positive:
            tp += 1
        elif proposed_positive:
            fp += 1
            if expected_positive:
                fn += 1
        elif expected_positive:
            fn += 1
        else:
            tn += 1
        examples.append(
            {
                "case_id": decision.case_id,
                "expected_action": label.expected_action,
                "observed_action": decision.action,
                "body_exact": label.expected_body_sha256
                == decision.proposed_body_sha256,
            }
        )
    proposal_conditioned = bool(examples) and reviewed_nonproposed == 0
    recall_available = reviewed_nonproposed > 0 and tp + fn > 0
    if proposal_conditioned:
        recall_unavailable_reason = (
            "review labels contain only proposed decisions; false negatives "
            "outside proposals are unobservable"
        )
    elif not examples:
        recall_unavailable_reason = "no complete review labels are available"
    elif tp + fn == 0:
        recall_unavailable_reason = "review labels contain no expected repairs"
    else:
        recall_unavailable_reason = None
    return {
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "precision": round(tp / (tp + fp), 6) if tp + fp else None,
        "recall": round(tp / (tp + fn), 6) if recall_available else None,
        "recall_available": recall_available,
        "proposal_conditioned": proposal_conditioned,
        "recall_unavailable_reason": recall_unavailable_reason,
        "reviewed_proposed_count": reviewed_proposed,
        "reviewed_nonproposed_count": reviewed_nonproposed,
        "reviewed_examples": examples,
    }


def aggregate_research_decisions(
    cases: Sequence[SelectedStatementRepairCase],
    decisions: Sequence[ResearchDecision],
    labels: Sequence[RepairReviewLabel] = (),
    *,
    expected_seed_count: int | None = None,
) -> dict[str, object]:
    if len({case.case_id for case in cases}) != len(cases):
        raise ValueError("research cases must have unique stable IDs")
    decision_by_id = {decision.case_id: decision for decision in decisions}
    if len(decision_by_id) != len(decisions) or set(decision_by_id) != {
        case.case_id for case in cases
    }:
        raise ValueError("every research case must emit exactly one decision")
    label_by_id = {label.case_id: label for label in labels}
    if len(label_by_id) != len(labels):
        raise ValueError("repair review labels must have unique case IDs")
    case_by_id = {case.case_id: case for case in cases}
    for label in labels:
        case = case_by_id.get(label.case_id)
        if case is None:
            raise ValueError("repair review label references an unknown case")
        if label.paper_id != case.paper_id or label.split != case.split:
            raise ValueError("repair review label paper/split disagrees with its case")
    seed_count = len(cases) if expected_seed_count is None else expected_seed_count
    if seed_count < len(cases):
        raise ValueError("expected seed count cannot be smaller than emitted cases")
    selected = [case for case in cases if case.identity_selected]
    selected_decisions = [decision_by_id[case.case_id] for case in selected]
    anchored = [row for row in selected_decisions if row.occurrence_anchor is not None]
    omitted = [row for row in anchored if row.material_omission]
    body_authorized = [
        row
        for row in omitted
        if row.replacement_body_complete and row.replacement_body_faithful
    ]
    safe = [row for row in body_authorized if row.local_safety_passed]
    action_counts = Counter(row.action for row in decisions)
    production_cases = [case for case in cases if case.production_repair is not None]
    production_outcomes = _production_review_outcomes(production_cases)
    production_by_id = {row.case_id: row for row in production_outcomes}
    complete_reviews = [row for row in labels if row.review_status == "complete"]
    excluded_inspections = [
        row for row in labels if row.review_status == "excluded_inspected"
    ]
    production_reviews = [
        row for row in complete_reviews if row.case_id in production_by_id
    ]
    reviewed_proposed_count = sum(
        production_by_id[label.case_id].action in {"repair_from_ocr", "repair_from_tex"}
        for label in production_reviews
    )
    reviewed_nonproposed_count = len(production_reviews) - reviewed_proposed_count
    proposal_conditioned = bool(production_reviews) and reviewed_nonproposed_count == 0
    production_actions = Counter(
        case.production_repair.action
        for case in production_cases
        if case.production_repair is not None
    )
    production_sources = Counter(
        case.production_repair.body_source
        for case in production_cases
        if case.production_repair is not None
    )
    production_tex_statuses = Counter(
        case.production_repair.tex_projection_status
        for case in production_cases
        if case.production_repair is not None
        and case.production_repair.tex_projection_status is not None
    )
    production_confusion = {
        "combined": _confusion(production_outcomes, label_by_id),
        "ocr": _confusion(production_outcomes, label_by_id, source="ocr"),
        "tex": _confusion(production_outcomes, label_by_id, source="tex"),
    }
    challenger_confusion = {
        "combined": _confusion(decisions, label_by_id),
        "ocr": _confusion(decisions, label_by_id, source="ocr"),
        "tex": _confusion(decisions, label_by_id, source="tex"),
    }
    aggregate: dict[str, object] = {
        "schema_version": REPAIR_EVALUATION_SCHEMA_VERSION,
        "decision_version": REPAIR_DECISION_VERSION,
        "case_count": len(cases),
        "selected_case_count": len(selected),
        "diagnostic_case_count": len(cases) - len(selected),
        "every_case_observed": len(decisions) == len(cases),
        "seed_to_decision_coverage": {
            "seed_count": seed_count,
            "case_count": len(cases),
            "decision_count": len(decisions),
            "missing_case_count": seed_count - len(cases),
            "missing_decision_count": seed_count - len(decisions),
            "complete": seed_count == len(cases) == len(decisions),
        },
        "actions": dict(sorted(action_counts.items())),
        "production_baseline": {
            "represented_decision_count": len(production_cases),
            "actions": dict(sorted(production_actions.items())),
            "body_sources": dict(sorted(production_sources.items())),
            "tex_projection_statuses": dict(sorted(production_tex_statuses.items())),
        },
        "branched_funnel": {
            "selected_identity": len(selected),
            "occurrence_anchored": len(anchored),
            "material_llm_omission": len(omitted),
            "complete_ocr_body": sum(
                row.complete_body_source == "ocr" for row in body_authorized
            ),
            "complete_tex_projection": sum(
                row.complete_body_source == "tex" for row in body_authorized
            ),
            "local_safety": len(safe),
            "repair_from_ocr": sum(row.action == "repair_from_ocr" for row in safe),
            "repair_from_tex": sum(row.action == "repair_from_tex" for row in safe),
            "proposed_whole_body_repair": sum(
                row.action in {"repair_from_ocr", "repair_from_tex"} for row in safe
            ),
        },
        "review": {
            "row_count": len(labels),
            "complete_row_count": len(complete_reviews),
            "excluded_inspected_row_count": len(excluded_inspections),
            "incomplete_row_count": len(labels)
            - len(complete_reviews)
            - len(excluded_inspections),
            "production_complete_row_count": len(production_reviews),
            "challenger_only_complete_row_count": len(complete_reviews)
            - len(production_reviews),
            "reviewed_proposed_count": reviewed_proposed_count,
            "reviewed_nonproposed_count": reviewed_nonproposed_count,
            "proposal_conditioned": proposal_conditioned,
            "selection_scope_reason": (
                "complete review labels contain only proposed decisions"
                if proposal_conditioned
                else None
            ),
            "paper_disjoint": not (
                {row.paper_id for row in labels if row.split == "development"}
                & {row.paper_id for row in labels if row.split == "confirmation"}
            ),
        },
        "confusion": production_confusion,
        "challenger_confusion": challenger_confusion,
        "limitations": [
            "This shadow experiment grants no production mutation authority.",
            "Production baseline metrics include only canonical replay decisions.",
            "Verifier-only challenger outcomes are excluded from production counts.",
            "Unreviewed rows are excluded from precision and recall.",
            "Proposal-conditioned review labels cannot estimate recall without reviewed nonproposals.",
            "Identity selection identifies the authored pair, not replacement safety.",
        ],
    }
    aggregate["semantic_sha256"] = canonical_sha256(aggregate)
    return aggregate


def assert_output_outside_inputs(output_dir: Path, input_roots: Sequence[Path]) -> None:
    output = output_dir.resolve()
    for root in input_roots:
        resolved = root.resolve()
        if output == resolved or resolved in output.parents:
            raise ValueError("research output must be outside immutable input roots")


def _write_json(path: Path, payload: object) -> None:
    path.write_bytes(_canonical_json_bytes(payload) + b"\n")


def _confusion_report_line(name: str, row: Mapping[str, object]) -> str:
    precision = row["precision"]
    recall = row["recall"]
    recall_text = (
        str(recall)
        if row["recall_available"]
        else f"unavailable ({row['recall_unavailable_reason']})"
    )
    return (
        f"- {name}: TP={row['true_positive']}, FP={row['false_positive']}, "
        f"FN={row['false_negative']}, TN={row['true_negative']}, "
        f"precision={precision}, recall={recall_text}"
    )


def write_repair_evaluation(
    *,
    output_dir: Path,
    input_roots: Sequence[Path],
    manifest: RepairEvaluationManifest,
    cases: Sequence[SelectedStatementRepairCase],
    decisions: Sequence[ResearchDecision],
    labels: Sequence[RepairReviewLabel],
    review_queue: Sequence[Mapping[str, object]],
    reproduction_command: str,
    expected_seed_count: int | None = None,
) -> dict[str, object]:
    assert_output_outside_inputs(output_dir, input_roots)
    output_dir.mkdir(parents=True, exist_ok=False)
    ordered_cases = tuple(sorted(cases, key=lambda row: (row.paper_id, row.case_id)))
    ordered_decisions = tuple(sorted(decisions, key=lambda row: row.case_id))
    ordered_labels = tuple(sorted(labels, key=lambda row: row.case_id))
    aggregate = aggregate_research_decisions(
        ordered_cases,
        ordered_decisions,
        ordered_labels,
        expected_seed_count=expected_seed_count,
    )
    _write_json(output_dir / "manifest.json", manifest.to_payload())
    _write_json(output_dir / "cases.json", [row.to_payload() for row in ordered_cases])
    _write_json(
        output_dir / "decisions.json", [row.to_payload() for row in ordered_decisions]
    )
    _write_json(
        output_dir / "labels.json", [row.to_payload() for row in ordered_labels]
    )
    _write_json(
        output_dir / "review_queue.json",
        sorted(
            (dict(row) for row in review_queue),
            key=lambda row: (str(row.get("paper_id", "")), str(row.get("case_id", ""))),
        ),
    )
    _write_json(output_dir / "aggregate.json", aggregate)
    (output_dir / "reproduce.txt").write_text(
        reproduction_command.rstrip() + "\n", encoding="utf-8"
    )
    production_baseline = aggregate["production_baseline"]
    if not isinstance(production_baseline, dict):
        raise TypeError("production baseline aggregate must be a mapping")
    confusion = aggregate["confusion"]
    if not isinstance(confusion, dict):
        raise TypeError("confusion aggregate must be a mapping")
    confusion_lines = []
    for source in ("combined", "ocr", "tex"):
        row = confusion[source]
        if not isinstance(row, dict):
            raise TypeError("confusion source aggregate must be a mapping")
        confusion_lines.append(_confusion_report_line(source, row))
    report = (
        "# Selected-identity statement-repair experiment\n\n"
        f"Cases: {aggregate['case_count']}\n\n"
        f"Selected identities: {aggregate['selected_case_count']}\n\n"
        "## Canonical production replay\n\n"
        f"Represented decisions: {production_baseline['represented_decision_count']}\n\n"
        f"Actions: {production_baseline['actions']}\n\n"
        f"Body sources: {production_baseline['body_sources']}\n\n"
        f"TeX projection statuses: {production_baseline['tex_projection_statuses']}\n\n"
        "## Production confusion\n\n" + "\n".join(confusion_lines) + "\n\n"
        "Complete faithful replacement bodies are counted before local safety.\n\n"
        "Unreviewed rows are excluded from all confusion counts.\n\n"
        "This experiment is shadow-only and does not change production authority.\n"
    )
    (output_dir / "report.md").write_text(report, encoding="utf-8")
    names = sorted(
        path.name
        for path in output_dir.iterdir()
        if path.is_file() and path.name != "SHA256SUMS"
    )
    checksum_lines = [
        f"{hashlib.sha256((output_dir / name).read_bytes()).hexdigest()}  {name}"
        for name in names
    ]
    (output_dir / "SHA256SUMS").write_text(
        "\n".join(checksum_lines) + "\n", encoding="utf-8"
    )
    return aggregate


__all__ = [
    "ArtifactDigest",
    "LocationProvenance",
    "NeighborAnchor",
    "OccurrenceAnchor",
    "OcrCandidateEvidence",
    "ProductionRepairEvidence",
    "REPAIR_CASE_SCHEMA_VERSION",
    "REPAIR_DECISION_VERSION",
    "REPAIR_EVALUATION_SCHEMA_VERSION",
    "REPAIR_LABEL_SCHEMA_VERSION",
    "RepairEvaluationManifest",
    "RepairReviewLabel",
    "ResearchDecision",
    "SelectedStatementRepairCase",
    "aggregate_research_decisions",
    "assert_output_outside_inputs",
    "build_repair_case_id",
    "canonical_sha256",
    "evaluate_selected_statement_case",
    "text_sha256",
    "write_repair_evaluation",
]
