"""Proof ownership, OCR evidence, hazards, and final attachment."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from doc_processing.extraction.statement_location import (
    CanonicalStatementLocation,
    LocatedSpan,
    StatementRowLocationResult,
)
from doc_processing.extraction.statement_spans import (
    locate_proof_span_from_occurrences,
)
from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical,
    normalize_type,
)
from doc_processing.matching.content import (
    ContentMatchScores,
    PreparedStatementContent,
    score_content,
)
from doc_processing.text_spans import TextSpan, spans_overlap
from doc_processing.tex_source.contracts import (
    ProofOwnershipResolution,
    TexExtractionResult,
    TexProofCandidate,
    TexStatement,
    proof_owner_type_is_compatible,
)
from doc_processing.tex_source.rendered_text import RenderedTexMatchingProjection

from ._state import _LlmRow, _TexRow
from .contracts import ProofDecision, ReconciliationPolicy, ReconciledStatementPayload
from .intervals import SpanIndex
from .location import (
    OcrLocationCandidate,
    OcrLocationDecision,
    OcrLocationIndex,
    ScoredOcrLocation,
    locate_ocr_content,
)

_PROOF_UNCERTAINTY_BUFFER_CHARS = 64
_PRECEDING_PROOF_SEARCH_MAX_CHARS = 4096


@dataclass(frozen=True, slots=True)
class ProofLocationEvidence:
    ownership: ProofOwnershipResolution
    owner_tex_index: int | None
    location: OcrLocationDecision | None
    carried_result: StatementRowLocationResult | None = None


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
    candidate = OcrLocationCandidate(start=start, end=end, method="exact_tokens")
    scored = ScoredOcrLocation(
        candidate=candidate,
        scores=score_content(
            PreparedStatementContent.from_text(proof_text),
            PreparedStatementContent.from_text(markdown_text[start:end]),
        ),
    )
    return OcrLocationDecision(
        accepted=scored,
        best=scored,
        runner_up=None,
        ambiguity_margin=None,
        reason="carried_pipeline_location",
        evidence_grade="complete",
    )


def _carried_result_proof_location(
    carried: StatementRowLocationResult,
    *,
    proof_text: str,
    markdown_text: str,
    owner_span: TextSpan | None = None,
    preceding_statement_end: int | None = None,
    next_statement_start: int | None = None,
) -> OcrLocationDecision | None:
    if carried.proof_text != proof_text:
        return None
    proof_location = carried.proof_location
    if owner_span is not None or proof_location is None:
        owner_location = (
            LocatedSpan(
                source_span=(
                    owner_span.start - carried.prepared_scope.document_start,
                    owner_span.end - carried.prepared_scope.document_start,
                )
                if carried.prepared_scope.document_start
                <= owner_span.start
                < owner_span.end
                <= carried.prepared_scope.document_end
                else None,
                document_span=(owner_span.start, owner_span.end),
                location_method="exact_raw",
                start_evidence="raw_exact",
                end_evidence="raw_exact",
            )
            if owner_span is not None
            else carried.canonical_location.location
            if carried.canonical_location is not None
            else carried.location
        )
        proof_location = locate_proof_span_from_occurrences(
            prepared_scope=carried.prepared_scope,
            proof_text=proof_text,
            statement_span=owner_location,
            occurrence_spans=carried.proof_occurrence_spans,
            preceding_statement_end=(
                preceding_statement_end
                if owner_span is not None
                else carried.preceding_statement_end
            ),
            next_statement_start=(
                next_statement_start
                if owner_span is not None
                else carried.next_statement_start
            ),
            global_occurrence_count=carried.proof_global_occurrence_count,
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


def _source_precedes(statement: TexStatement, proof: TexProofCandidate) -> bool:
    if statement.document_position is not None and proof.document_position is not None:
        return statement.document_position < proof.document_position
    return statement.source_order < proof.source_order


def _proof_owner_from_visible_claim(
    proof: TexProofCandidate,
    tex_rows: Sequence[_TexRow],
    llm_rows: Sequence[_LlmRow],
) -> ProofOwnershipResolution:
    ownership = proof.ownership
    if ownership.status != "failed" or ownership.claim_kind != "visible":
        return ownership

    claim_type = normalize_type(ownership.claim_type)
    claim_number = normalize_label_canonical(ownership.claim_number)
    if claim_type is None or claim_number is None:
        return replace(ownership, failure="unresolved")
    methods_by_candidate: dict[int, str] = {}
    conflicting_evidence = False
    wrong_type_evidence = False
    llm_by_index = {row.position: row for row in llm_rows}
    for row in tex_rows:
        statement = row.statement
        evidence_methods: list[str] = []
        display_number = normalize_label_canonical(statement.display_number)
        if display_number == claim_number:
            statement_type = normalize_type(statement.canonical_type)
            if statement_type is not None and proof_owner_type_is_compatible(
                claim_type=claim_type,
                owner_type=statement_type,
            ):
                evidence_methods.append("tex_visible")
            else:
                wrong_type_evidence = True

        identity_conflict = (
            row.link_decision.identity_conflict
            if row.link_decision is not None
            else None
        )
        if (
            identity_conflict is not None
            and identity_conflict.llm_label == claim_number
            and display_number is not None
            and display_number != claim_number
        ):
            conflicting_evidence = True

        if row.decision.llm_index is not None:
            llm = llm_by_index[row.decision.llm_index]
            llm_number = normalize_label_canonical(llm.payload.author_label)
            if llm_number == claim_number:
                if display_number is not None and display_number != claim_number:
                    conflicting_evidence = True
                elif (
                    (statement_type := normalize_type(statement.canonical_type))
                    is not None
                    and llm.canonical_type is not None
                    and proof_owner_type_is_compatible(
                        claim_type=claim_type,
                        owner_type=statement_type,
                    )
                    and proof_owner_type_is_compatible(
                        claim_type=claim_type,
                        owner_type=llm.canonical_type,
                    )
                ):
                    evidence_methods.append("matched_llm_author_label")
                else:
                    wrong_type_evidence = True

        if not evidence_methods:
            continue
        methods_by_candidate[row.position] = (
            "tex_visible"
            if "tex_visible" in evidence_methods
            else "matched_llm_author_label"
        )

    if len(methods_by_candidate) == 1:
        owner_index, method = next(iter(methods_by_candidate.items()))
        return replace(
            ownership,
            status="resolved",
            owner_statement_id=tex_rows[owner_index].statement.tex_id,
            method=method,
            failure=None,
        )
    if len(methods_by_candidate) > 1:
        failure = "ambiguous"
    elif conflicting_evidence:
        failure = "conflicting"
    elif wrong_type_evidence:
        failure = "wrong_type"
    else:
        failure = ownership.failure or "unresolved"
    return replace(ownership, failure=failure)


def _proof_owner(
    proof: TexProofCandidate,
    tex_rows: Sequence[_TexRow],
    llm_rows: Sequence[_LlmRow],
    *,
    proof_text: str,
    policy: ReconciliationPolicy,
) -> ProofOwnershipResolution:
    """Resolve structure/title first, then use a strong proof-body fallback."""

    ownership = _proof_owner_from_visible_claim(proof, tex_rows, llm_rows)
    if ownership.status == "resolved" or ownership.claim_labels:
        return ownership

    source = PreparedStatementContent.from_text(proof_text)
    if len(source.tokens) < policy.fuzzy_proof_owner_min_tokens:
        return ownership
    llm_by_index = {row.position: row for row in llm_rows}
    preceding = [
        row
        for row in tex_rows
        if row.decision.llm_index is not None and _source_precedes(row.statement, proof)
    ]
    nearest_position = preceding[-1].position if preceding else None
    candidates: list[tuple[float, ContentMatchScores, _TexRow]] = []
    for row in preceding:
        assert row.decision.llm_index is not None
        llm = llm_by_index[row.decision.llm_index]
        if not llm.payload.proof or not llm.payload.proof.strip():
            continue
        candidate = PreparedStatementContent.from_text(llm.payload.proof)
        scores = score_content(source, candidate)
        if not policy.fuzzy_proof_owner_gate.accepts(scores):
            continue
        position_bonus = 0.03 if row.position == nearest_position else 0.0
        candidates.append((scores.ordered_similarity + position_bonus, scores, row))
    candidates.sort(
        key=lambda item: (
            -item[0],
            -item[1].multiset_recall,
            -item[1].multiset_precision,
            item[2].position,
        )
    )
    if not candidates:
        return ownership
    best = candidates[0]
    runner_up = candidates[1] if len(candidates) > 1 else None
    margin = best[0] - runner_up[0] if runner_up is not None else 1.0
    if margin < policy.fuzzy_proof_owner_min_margin:
        return replace(ownership, failure="ambiguous")
    return replace(
        ownership,
        status="resolved",
        claim_kind=(
            "fuzzy_body" if ownership.claim_kind == "none" else ownership.claim_kind
        ),
        owner_statement_id=best[2].statement.tex_id,
        method=(
            "fuzzy_llm_proof_monotonic"
            if best[2].position == nearest_position
            else "fuzzy_llm_proof"
        ),
        failure=None,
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
        ownership = _proof_owner(
            proof,
            tex_rows,
            llm_rows,
            proof_text=proof_text,
            policy=policy,
        )
        owner_index = (
            owner_index_by_id[ownership.owner_statement_id]
            if ownership.status == "resolved"
            and ownership.owner_statement_id is not None
            else None
        )
        search_start = 0
        owner_span: TextSpan | None = None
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
            if owner_span is None:
                evidence[proof.proof_id] = ProofLocationEvidence(
                    ownership=ownership,
                    owner_tex_index=owner_index,
                    location=None,
                )
                continue
            linked_llm = (
                llm_by_position.get(owner.decision.llm_index)
                if owner.decision.llm_index is not None
                else None
            )
            carried_result = (
                linked_llm.location_result if linked_llm is not None else None
            )
            if carried_result is not None and carried_result.proof_text == proof_text:
                accepted_spans = tuple(
                    span
                    for span in (
                        *(
                            row.canonical_location.span
                            if row.canonical_location is not None
                            else row.accepted_recovery_evidence.span
                            if row.accepted_recovery_evidence is not None
                            else row.recovery_span
                            for row in tex_rows
                        ),
                        *(row.span for row in llm_rows),
                    )
                    if span is not None
                )
                preceding_end = max(
                    (
                        span.end
                        for span in accepted_spans
                        if span.end <= owner_span.start
                    ),
                    default=None,
                )
                next_start = min(
                    (
                        span.start
                        for span in accepted_spans
                        if span.start >= owner_span.end
                    ),
                    default=None,
                )
                carried_location = _carried_result_proof_location(
                    carried_result,
                    proof_text=proof_text,
                    markdown_text=markdown_text,
                    owner_span=owner_span,
                    preceding_statement_end=preceding_end,
                    next_statement_start=next_start,
                )
                if carried_location is not None:
                    evidence[proof.proof_id] = ProofLocationEvidence(
                        ownership=ownership,
                        owner_tex_index=owner_index,
                        location=carried_location,
                        carried_result=carried_result,
                    )
                    continue
            if owner.decision.decision == "matched":
                search_start = owner_span.end
            else:
                intersecting_llm_starts = [
                    row.span.start
                    for row in llm_rows
                    if row.span is not None and spans_overlap(row.span, owner_span)
                ]
                search_start = min(intersecting_llm_starts, default=owner_span.start)
        later_statement_starts = (
            [
                span.start
                for span in (
                    *(
                        row.canonical_location.span
                        if row.canonical_location is not None
                        else row.accepted_recovery_evidence.span
                        if row.accepted_recovery_evidence is not None
                        else row.recovery_span
                        for row in tex_rows
                        if row.position > owner_index
                    ),
                    *(row.span for row in llm_rows),
                )
                if owner_span is not None
                and span is not None
                and span.start >= owner_span.end
            ]
            if owner_index is not None
            else []
        )
        search_end = min(later_statement_starts, default=len(markdown_text))
        location = locate_ocr_content(
            markdown_text,
            proof_text,
            start=search_start,
            end=search_end,
            kind="proof",
            display_number=(
                tex_rows[owner_index].statement.display_number
                if owner_index is not None
                else None
            ),
            policy=policy,
            location_index=location_index,
        )
        if (
            owner_index is not None
            and owner_span is not None
            and location.accepted is None
        ):
            preceding_boundaries = [
                span.end
                for span in (
                    *(
                        row.canonical_location.span
                        if row.canonical_location is not None
                        else row.recovery_span
                        for row in tex_rows
                        if row.position != owner_index
                    ),
                    *(row.span for row in llm_rows),
                )
                if span is not None and span.end <= owner_span.start
            ]
            preceding_start = max(
                max(0, owner_span.start - _PRECEDING_PROOF_SEARCH_MAX_CHARS),
                max(preceding_boundaries, default=0),
            )
            location = locate_ocr_content(
                markdown_text,
                proof_text,
                start=preceding_start,
                end=owner_span.start,
                kind="proof",
                display_number=tex_rows[owner_index].statement.display_number,
                policy=policy,
                location_index=location_index,
            )
        evidence[proof.proof_id] = ProofLocationEvidence(
            ownership=ownership,
            owner_tex_index=owner_index,
            location=location,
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
    for row_index, row in enumerate(llm_rows):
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
                    for start, end in carried.proof_occurrence_spans
                )
                continue
            spans.extend(
                _proof_hazard_spans(
                    carried_location,
                    document_length=len(markdown_text),
                )
            )
            continue
        following_location = locate_ocr_content(
            markdown_text,
            proof,
            start=row.span.end if row.span is not None else 0,
            kind="proof",
            policy=policy,
            location_index=location_index,
        )
        locations = [following_location]
        if following_location.geometry_candidate is None and row.span is not None:
            preceding_statement_end = max(
                (
                    prior.span.end
                    for prior in llm_rows[:row_index]
                    if prior.span is not None and prior.span.end <= row.span.start
                ),
                default=max(
                    0,
                    row.span.start - _PRECEDING_PROOF_SEARCH_MAX_CHARS,
                ),
            )
            preceding_location = locate_ocr_content(
                markdown_text,
                proof,
                start=max(
                    preceding_statement_end,
                    row.span.start - _PRECEDING_PROOF_SEARCH_MAX_CHARS,
                ),
                end=row.span.start,
                kind="proof",
                policy=policy,
                location_index=location_index,
            )
            locations.append(preceding_location)
        for location in locations:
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
    finalized_span_index = SpanIndex.build(
        [
            (location.span, final_index)
            for final_index, location in statement_locations.items()
        ]
        + [
            (row.recovery_span, len(statements) + row.position)
            for row in tex_rows
            if row.recovery_span is not None
        ]
    )
    occupied_proof_owners: set[int] = set()
    owner_index_by_id = {row.statement.tex_id: row.position for row in tex_rows}
    for proof in sorted(
        tex_result.proof_candidates, key=lambda item: item.source_order
    ):
        proof_matching_text = matching_projection.proof_text(proof)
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
        owner_location = (
            statement_locations.get(final_index) if final_index is not None else None
        )
        if owner_location is None:
            owner_location = tex_rows[owner_index].canonical_location
        owner_span = owner_location.span if owner_location is not None else None
        location = proof_evidence.location
        if proof_evidence.carried_result is not None and owner_span is not None:
            final_spans = tuple(
                location.span for location in statement_locations.values()
            )
            preceding_end = max(
                (span.end for span in final_spans if span.end <= owner_span.start),
                default=None,
            )
            next_start = min(
                (span.start for span in final_spans if span.start >= owner_span.end),
                default=None,
            )
            location = _carried_result_proof_location(
                proof_evidence.carried_result,
                proof_text=proof_matching_text,
                markdown_text=markdown_text,
                owner_span=owner_span,
                preceding_statement_end=preceding_end,
                next_statement_start=next_start,
            )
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
            reusable_location = (
                location.geometry_candidate
                if compatible and location is not None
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
            if reusable_span is not None and finalized_span_index.overlaps(
                reusable_span
            ):
                reusable_location = None
                reusable_span = None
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
        if owner_span is None:
            decisions.append(
                ProofDecision(
                    proof_id=proof.proof_id,
                    ownership=ownership,
                    owner_tex_index=owner_index,
                    decision="owner_not_represented",
                    owner_final_index=final_index,
                    location_method=None,
                    reason="owner has no admitted canonical OCR span",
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
                    reason="proof OCR location abstained: owner_not_located",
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
        if finalized_span_index.overlaps(span):
            decision_kind = "statement_overlap"
            reason = "proof OCR span overlaps finalized statement content"
        elif final_index is None:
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
