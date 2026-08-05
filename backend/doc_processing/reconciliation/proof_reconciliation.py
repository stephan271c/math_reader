"""Proof ownership, OCR evidence, hazards, and final attachment."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from doc_processing.extraction.location_evidence import statement_location_is_canonical
from doc_processing.extraction.statement_location import (
    CanonicalStatementLocation,
    LocatedSpan,
    StatementRowLocationResult,
)
from doc_processing.extraction.proof_assignment import proof_candidate_hazard_spans
from doc_processing.extraction.statement_spans import validate_statement_span
from doc_processing.matching.content import PreparedStatementContent, score_content
from doc_processing.text_spans import TextSpan
from doc_processing.tex_source.contracts import (
    ProofOwnershipResolution,
    TexExtractionResult,
)
from doc_processing.tex_source.rendered_text import RenderedTexMatchingProjection

from ._state import _LlmRow, _TexRow
from .contracts import ProofDecision, ReconciliationPolicy, ReconciledStatementPayload
from .location import (
    OcrLocationCandidate,
    OcrLocationDecision,
    OcrLocationIndex,
    ScoredOcrLocation,
    locate_ocr_content,
)

_PROOF_UNCERTAINTY_BUFFER_CHARS = 64
_OWNER_RELATIVE_PROOF_LOOKBACK_CHARS = 20_000


@dataclass(frozen=True, slots=True)
class ProofLocationEvidence:
    ownership: ProofOwnershipResolution
    owner_tex_index: int | None
    location: OcrLocationDecision | None
    carried_result: StatementRowLocationResult | None = None
    preserved_llm_location: OcrLocationDecision | None = None
    location_reason: str | None = None


def _proof_location_decision(
    proof_location: LocatedSpan,
    *,
    proof_text: str,
    markdown_text: str,
) -> OcrLocationDecision:
    if proof_location.document_span is None:
        return OcrLocationDecision(
            accepted=None,
            best=None,
            runner_up=None,
            ambiguity_margin=None,
            reason=(
                proof_location.anomalies[0]
                if proof_location.anomalies
                else "proof_unlocated"
            ),
            evidence_grade="none",
        )
    start, end = proof_location.document_span
    candidate = OcrLocationCandidate(
        start=start,
        end=end,
        method=proof_location.location_method,
    )
    scored = ScoredOcrLocation(
        candidate=candidate,
        scores=score_content(
            PreparedStatementContent.from_text(proof_text),
            PreparedStatementContent.from_text(markdown_text[start:end]),
        ),
    )
    validation = validate_statement_span(
        document_markdown=markdown_text,
        statement_text=proof_text,
        statement_span=proof_location,
    )
    complete = statement_location_is_canonical(proof_location, validation)
    partial = proof_location.best_effort_eligible and not complete
    return OcrLocationDecision(
        accepted=scored if complete else None,
        best=scored,
        runner_up=None,
        ambiguity_margin=None,
        reason=(
            "carried_pipeline_complete"
            if complete
            else "carried_pipeline_fragment"
            if partial
            else "carried_pipeline_ineligible"
        ),
        evidence_grade="complete" if complete else "partial" if partial else "weak",
    )


def _carried_result_proof_location(
    carried: StatementRowLocationResult,
    *,
    proof_text: str,
    markdown_text: str,
) -> OcrLocationDecision | None:
    if carried.proof_text != proof_text:
        return None
    proof_location = carried.proof_location
    if proof_location is None:
        proof_location = LocatedSpan(
            source_span=None,
            document_span=None,
            structural_bounds=(
                carried.prepared_scope.document_start,
                carried.prepared_scope.document_end,
            ),
            anomalies=("proof_unlocated",),
        )
    return _proof_location_decision(
        proof_location,
        proof_text=proof_text,
        markdown_text=markdown_text,
    )


def _carried_proof_location(
    row: _LlmRow,
    *,
    proof_text: str,
    markdown_text: str,
) -> OcrLocationDecision | None:
    """Project the pipeline-owned proof decision into reconciliation evidence."""

    carried = row.location_result
    if carried is None:
        return None
    return _carried_result_proof_location(
        carried,
        proof_text=proof_text,
        markdown_text=markdown_text,
    )


def locate_proof_evidence(
    *,
    tex_result: TexExtractionResult,
    tex_rows: Sequence[_TexRow],
    llm_rows: Sequence[_LlmRow],
    markdown_text: str,
    policy: ReconciliationPolicy,
    location_index: OcrLocationIndex,
    matching_projection: RenderedTexMatchingProjection,
) -> dict[str, ProofLocationEvidence]:
    """Locate each TeX proof once, before any statement body can expand."""

    evidence: dict[str, ProofLocationEvidence] = {}
    owner_index_by_id = {row.statement.tex_id: row.position for row in tex_rows}
    llm_by_position = {row.position: row for row in llm_rows}
    for proof in sorted(
        tex_result.proof_candidates, key=lambda item: item.source_order
    ):
        proof_text = matching_projection.proof_text(proof)
        ownership = proof.ownership
        owner_index = (
            owner_index_by_id[ownership.owner_statement_id]
            if ownership.status == "resolved"
            and ownership.owner_statement_id is not None
            else None
        )
        search_start = 0
        search_end = 0
        owner_span: TextSpan | None = None
        preserved_llm_location: OcrLocationDecision | None = None
        safe_scope = None
        if owner_index is not None:
            owner = tex_rows[owner_index]
            owner_span = (
                owner.canonical_location.span
                if owner.canonical_location is not None
                else (
                    owner.accepted_recovery_evidence.span
                    if owner.accepted_recovery_evidence is not None
                    else None
                )
            )
            linked_llm = (
                llm_by_position.get(owner.decision.llm_index)
                if owner.decision.llm_index is not None
                else None
            )
            carried_result = (
                linked_llm.location_result if linked_llm is not None else None
            )
            if (
                carried_result is not None
                and carried_result.prepared_scope.scope_id.startswith("part:")
            ):
                safe_scope = carried_result.prepared_scope
                if linked_llm is not None and linked_llm.payload.proof:
                    candidate_location = _carried_proof_location(
                        linked_llm,
                        proof_text=linked_llm.payload.proof,
                        markdown_text=markdown_text,
                    )
                    accepted = (
                        candidate_location.accepted
                        if candidate_location is not None
                        and candidate_location.evidence_grade == "complete"
                        else None
                    )
                    if (
                        accepted is not None
                        and markdown_text[
                            accepted.candidate.start : accepted.candidate.end
                        ]
                        == linked_llm.payload.proof
                    ):
                        preserved_llm_location = candidate_location
            if (
                safe_scope is not None
                and carried_result is not None
                and carried_result.proof_text == proof_text
            ):
                carried_location = _carried_result_proof_location(
                    carried_result,
                    proof_text=proof_text,
                    markdown_text=markdown_text,
                )
                if carried_location is not None:
                    evidence[proof.proof_id] = ProofLocationEvidence(
                        ownership=ownership,
                        owner_tex_index=owner_index,
                        location=carried_location,
                        carried_result=carried_result,
                        preserved_llm_location=preserved_llm_location,
                    )
                    continue
            if safe_scope is not None:
                search_start = safe_scope.document_start
                search_end = safe_scope.document_end
            if owner_span is not None and safe_scope is not None:
                search_start = max(
                    safe_scope.document_start,
                    owner_span.start - _OWNER_RELATIVE_PROOF_LOOKBACK_CHARS,
                )
        if safe_scope is None:
            evidence[proof.proof_id] = ProofLocationEvidence(
                ownership=ownership,
                owner_tex_index=owner_index,
                location=None,
                preserved_llm_location=preserved_llm_location,
                location_reason="owner_part_scope_unavailable",
            )
            continue
        location = locate_ocr_content(
            markdown_text,
            proof_text,
            start=search_start,
            end=search_end,
            kind="proof",
            policy=policy,
            location_index=location_index,
        )
        evidence[proof.proof_id] = ProofLocationEvidence(
            ownership=ownership,
            owner_tex_index=owner_index,
            location=location,
            preserved_llm_location=preserved_llm_location,
            location_reason=(
                None if location.accepted is not None else location.reason
            ),
        )
    return evidence


def _proof_hazard_spans(
    location: OcrLocationDecision | None,
    *,
    document_length: int,
) -> tuple[TextSpan, ...]:
    """Project one proof decision to local hard or buffered uncertainty spans."""

    if location is None:
        return ()
    if location.accepted is not None:
        candidate = location.accepted.candidate
        return (TextSpan(candidate.start, candidate.end),)

    spans: list[TextSpan] = []
    for scored in (location.best, location.runner_up):
        if scored is None:
            continue
        candidate = scored.candidate
        spans.append(
            TextSpan(
                max(0, candidate.start - _PROOF_UNCERTAINTY_BUFFER_CHARS),
                min(
                    document_length,
                    candidate.end + _PROOF_UNCERTAINTY_BUFFER_CHARS,
                ),
            )
        )
    return tuple(spans)


def repair_proof_hazards(
    *,
    tex_proof_locations: Mapping[str, ProofLocationEvidence],
    llm_rows: Sequence[_LlmRow],
    markdown_text: str,
    policy: ReconciliationPolicy,
    location_index: OcrLocationIndex,
) -> tuple[TextSpan, ...]:
    """Collect local proof hazards before any statement body can expand."""

    spans: list[TextSpan] = []
    for evidence in tex_proof_locations.values():
        spans.extend(
            _proof_hazard_spans(
                evidence.location,
                document_length=len(markdown_text),
            )
        )
    for row in llm_rows:
        proof = row.payload.proof
        if not proof or not proof.strip():
            continue
        carried_location = _carried_proof_location(
            row,
            proof_text=proof,
            markdown_text=markdown_text,
        )
        if carried_location is not None:
            carried = row.location_result
            if (
                carried is not None
                and carried.proof_text == proof
                and carried_location.accepted is None
            ):
                spans.extend(
                    TextSpan(start, end)
                    for start, end in proof_candidate_hazard_spans(
                        carried.proof_candidate_result
                    )
                )
                continue
            spans.extend(
                _proof_hazard_spans(
                    carried_location,
                    document_length=len(markdown_text),
                )
            )
            continue
        location = locate_ocr_content(
            markdown_text,
            proof,
            start=(
                max(0, row.span.start - _OWNER_RELATIVE_PROOF_LOOKBACK_CHARS)
                if row.span is not None
                else 0
            ),
            kind="proof",
            policy=policy,
            location_index=location_index,
        )
        spans.extend(
            _proof_hazard_spans(
                location,
                document_length=len(markdown_text),
            )
        )
    return tuple(sorted(set(spans), key=lambda span: (span.start, span.end)))


def reconcile_proofs(
    *,
    tex_result: TexExtractionResult,
    tex_rows: list[_TexRow],
    statements: list[ReconciledStatementPayload],
    mapping: Mapping[int, int],
    statement_locations: Mapping[int, CanonicalStatementLocation],
    markdown_text: str,
    policy: ReconciliationPolicy,
    matching_projection: RenderedTexMatchingProjection,
    proof_locations: Mapping[str, ProofLocationEvidence],
) -> tuple[list[ProofDecision], list[ReconciledStatementPayload]]:
    """Finalize proof decisions and attach accepted OCR proof bodies."""

    decisions: list[ProofDecision] = []
    occupied_proof_owners: set[int] = set()
    owner_index_by_id = {row.statement.tex_id: row.position for row in tex_rows}
    for proof in sorted(
        tex_result.proof_candidates, key=lambda item: item.source_order
    ):
        proof_matching_text = matching_projection.proof_text(proof)
        proof_projection = tex_result.proof_display_projections.get(proof.proof_id)
        safe_tex_proof = (
            proof_projection.markdown
            if proof_projection is not None
            and proof_projection.status == "rendered"
            and proof_projection.markdown is not None
            else None
        )
        proof_evidence = proof_locations[proof.proof_id]
        ownership = proof_evidence.ownership
        if ownership.status != "resolved":
            decisions.append(
                ProofDecision(
                    proof_id=proof.proof_id,
                    ownership=ownership,
                    owner_tex_index=None,
                    decision=(
                        "ambiguous" if ownership.claim_kind != "none" else "unmatched"
                    ),
                    owner_final_index=None,
                    location_method=None,
                    reason=(
                        f"proof ownership failed: {ownership.failure}"
                        if ownership.failure is not None
                        else "proof has no proven owner"
                    ),
                )
            )
            continue
        assert ownership.owner_statement_id is not None
        owner_index = owner_index_by_id[ownership.owner_statement_id]
        final_index = mapping.get(owner_index)
        location = proof_evidence.location
        if final_index is not None and owner_index in occupied_proof_owners:
            decisions.append(
                ProofDecision(
                    proof_id=proof.proof_id,
                    ownership=ownership,
                    owner_tex_index=owner_index,
                    decision="attachment_conflict",
                    owner_final_index=final_index,
                    location_method=None,
                    reason="owner already has an accepted TeX proof",
                )
            )
            continue

        existing = (
            statements[final_index].get("proof") if final_index is not None else None
        )
        if isinstance(existing, str) and existing.strip():
            existing_score = score_content(
                PreparedStatementContent.from_text(proof_matching_text),
                PreparedStatementContent.from_text(existing),
            )
            compatible = policy.proof_gate.accepts(existing_score)
            preserved_location = proof_evidence.preserved_llm_location
            reusable_location = (
                preserved_location.accepted
                if compatible
                and preserved_location is not None
                and preserved_location.evidence_grade == "complete"
                else None
            )
            reusable_span = (
                TextSpan(
                    reusable_location.candidate.start,
                    reusable_location.candidate.end,
                )
                if reusable_location is not None
                else None
            )
            occupied_proof_owners.add(owner_index)
            decisions.append(
                ProofDecision(
                    proof_id=proof.proof_id,
                    ownership=ownership,
                    owner_tex_index=owner_index,
                    decision=(
                        "already_complete" if compatible else "attachment_conflict"
                    ),
                    owner_final_index=final_index,
                    location_method=(
                        reusable_location.candidate.method
                        if reusable_location is not None
                        else None
                    ),
                    proof_text_origin="llm",
                    markdown_start_offset=(
                        reusable_span.start if reusable_span is not None else None
                    ),
                    markdown_end_offset=(
                        reusable_span.end if reusable_span is not None else None
                    ),
                    score=existing_score.ordered_similarity,
                    reason=(
                        "existing LLM proof is complete"
                        if compatible
                        else "existing LLM proof conflicts with TeX proof"
                    ),
                )
            )
            continue
        if (
            final_index is not None
            and safe_tex_proof is not None
            and (location is None or location.accepted is None)
        ):
            statements[final_index]["proof"] = safe_tex_proof
            occupied_proof_owners.add(owner_index)
            decisions.append(
                ProofDecision(
                    proof_id=proof.proof_id,
                    ownership=ownership,
                    owner_tex_index=owner_index,
                    decision="attached",
                    owner_final_index=final_index,
                    location_method=None,
                    proof_text_origin="tex",
                    reason=(
                        "proof attached from safe rendered TeX projection; "
                        "OCR location abstained: "
                        f"{proof_evidence.location_reason or 'owner_not_located'}"
                    ),
                )
            )
            continue
        if location is None:
            decisions.append(
                ProofDecision(
                    proof_id=proof.proof_id,
                    ownership=ownership,
                    owner_tex_index=owner_index,
                    decision="unmatched",
                    owner_final_index=final_index,
                    location_method=None,
                    reason=(
                        "proof OCR location abstained: "
                        f"{proof_evidence.location_reason or 'owner_not_located'}"
                    ),
                )
            )
            continue
        best = location.best
        if location.accepted is None:
            decisions.append(
                ProofDecision(
                    proof_id=proof.proof_id,
                    ownership=ownership,
                    owner_tex_index=owner_index,
                    decision=(
                        "ambiguous"
                        if location.reason == "ambiguous_tie"
                        else "unmatched"
                    ),
                    owner_final_index=final_index,
                    location_method=best.candidate.method if best else None,
                    score=best.scores.ordered_similarity if best else None,
                    runner_up_score=(
                        location.runner_up.scores.ordered_similarity
                        if location.runner_up
                        else None
                    ),
                    reason=f"proof OCR location abstained: {location.reason}",
                )
            )
            continue
        candidate = location.accepted.candidate
        span = TextSpan(candidate.start, candidate.end)
        if final_index is None:
            decision_kind = "owner_not_represented"
            reason = "owner has a safe OCR span but is not admitted to the union"
        else:
            decision_kind = "attached"
            reason = None
            statements[final_index]["proof"] = markdown_text[span.start : span.end]
            occupied_proof_owners.add(owner_index)
        decisions.append(
            ProofDecision(
                proof_id=proof.proof_id,
                ownership=ownership,
                owner_tex_index=owner_index,
                decision=decision_kind,
                owner_final_index=final_index,
                location_method=candidate.method,
                proof_text_origin=("ocr" if decision_kind == "attached" else None),
                markdown_start_offset=span.start,
                markdown_end_offset=span.end,
                score=location.accepted.scores.ordered_similarity,
                runner_up_score=(
                    location.runner_up.scores.ordered_similarity
                    if location.runner_up
                    else None
                ),
                reason=reason,
            )
        )
    return decisions, statements


__all__ = [
    "ProofLocationEvidence",
    "locate_proof_evidence",
    "reconcile_proofs",
    "repair_proof_hazards",
]
