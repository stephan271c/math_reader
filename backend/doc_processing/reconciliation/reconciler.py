"""One deterministic TeX/LLM/OCR reconciliation operation."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Literal, cast

from doc_processing.extraction.contracts import FlattenedStatementPayload
from doc_processing.extraction.parts import FlattenedStatement
from doc_processing.extraction.statement_location import (
    CanonicalStatementLocation,
    LocatedSpan,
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
from doc_processing.matching.statement_alignment import InputOrderContract
from doc_processing.references.identity import StructuredTargetIdentity
from doc_processing.statement_span_validation import classify_statement_span_offsets
from doc_processing.text_spans import TextSpan, spans_overlap
from doc_processing.tex_source.contracts import (
    ProofOwnershipResolution,
    TexDocumentPosition,
    TexExtractionResult,
    TexProofCandidate,
    TexStatement,
    proof_owner_type_is_compatible,
)
from doc_processing.tex_source.rendered_text import (
    RenderedTexMatchingProjection,
    build_rendered_tex_matching_projection,
)

from .contracts import (
    ProofDecision,
    ReconciliationPolicy,
    ReconciliationResult,
    ReconciledStatementPayload,
    StatementTextOrigin,
)
from .intervals import SpanIndex, conflicting_span_indices
from .location import (
    OcrLocationDecision,
    OcrLocationIndex,
    build_ocr_location_index,
    locate_ocr_content,
)
from ._recovery_support import _monotone_statement_bounds, _template_source
from ._state import (
    _LlmRow,
    _ProofLocationEvidence,
    _RecoveryEvidence,
    _StatementState,
    _TexRow,
)
from .reference_recovery import (
    _apply_reference_type_corrections,
    _finalize_reference_recovery_decisions,
    plan_reference_recoveries,
)
from .statement_body_repair import (
    StatementBodyRepairDecision,
    StatementBodyRepairLlmRow,
    apply_statement_body_repair,
    prepare_statement_repair_projection,
    repair_linked_statement,
)
from .statement_linker import (
    StatementLinkDecision,
    StatementLinkDiagnostics,
    StatementLinkLlmRow,
    StatementLinkTexRow,
    link_statements,
)


def _canonical_llm_location(
    markdown_text: str,
    statement_text: str,
    proposed: TextSpan | None,
) -> CanonicalStatementLocation | None:
    """Accept only complete spans; prefix-only locations are order hints, not facts."""

    if proposed is None:
        return None
    validation = classify_statement_span_offsets(
        document_markdown=markdown_text,
        statement_text=statement_text,
        start=proposed.start,
        end=proposed.end,
    )
    return CanonicalStatementLocation.admit(
        location=LocatedSpan(
            source_span=None,
            document_span=(proposed.start, proposed.end),
            location_method="exact_raw",
            start_evidence="raw_exact",
            end_evidence="raw_exact",
        ),
        validation=validation,
    )


def _admit_raw_llm_locations(
    statements: Sequence[FlattenedStatement],
    *,
    markdown_text: str,
    llm_spans: Mapping[int, tuple[int, int] | None],
) -> tuple[dict[int, CanonicalStatementLocation | None], list[str]]:
    locations: dict[int, CanonicalStatementLocation | None] = {}
    diagnostics: list[str] = []
    expected_indices = set(range(len(statements)))
    unknown_span_indices = set(llm_spans) - expected_indices
    if unknown_span_indices:
        raise ValueError(
            f"LLM spans name unknown indices: {sorted(unknown_span_indices)}"
        )
    for position, source in enumerate(statements):
        source_index = source.index
        if source_index != position:
            raise ValueError("LLM statement indices must be contiguous and zero-based")
        proposed_span = llm_spans.get(source_index)
        accepted_span: TextSpan | None = None
        if proposed_span is not None:
            if not isinstance(proposed_span, tuple) or len(proposed_span) != 2:
                raise ValueError(f"invalid LLM statement span at index {source_index}")
            accepted_span = TextSpan.try_from_offsets(
                proposed_span[0], proposed_span[1], text_length=len(markdown_text)
            )
            if accepted_span is None:
                raise ValueError(f"invalid LLM statement span at index {source_index}")
        location = _canonical_llm_location(
            markdown_text, source.statement, accepted_span
        )
        if accepted_span is not None and location is None:
            diagnostics.append(
                f"LLM statement {source_index} span was not complete enough for safety"
            )
        locations[source_index] = location
    return locations, diagnostics


def _llm_rows(
    statements: Sequence[FlattenedStatement],
    *,
    locations: Mapping[int, CanonicalStatementLocation | None],
) -> list[_LlmRow]:
    rows: list[_LlmRow] = []
    for position, source in enumerate(statements):
        source_index = source.index
        text = source.statement
        if not text.strip():
            raise ValueError(f"invalid LLM statement text at position {position}")
        location = locations[source_index]
        rows.append(
            _LlmRow(
                position=len(rows),
                payload=source,
                normalized=PreparedStatementContent.from_text(text),
                canonical_type=normalize_type(source.type),
                location=location,
            )
        )
    return rows


def _base_statement_decision(
    index: int,
    statement: TexStatement,
    normalized: PreparedStatementContent,
) -> _StatementState:
    return _StatementState(
        tex_index=index,
        tex_id=statement.tex_id,
        decision="unmatched" if normalized.text else "invalid",
        final_index=None,
        llm_index=None,
        method=None,
        canonical_type=statement.canonical_type,
        reason=None if normalized.text else "TeX statement has no normalized content",
    )


_ORDER_BREAKING_TEX_DIAGNOSTICS = {
    "include_cycle",
    "include_missing_or_unsafe",
    "root_fallback",
}


def _statement_link_order_contract(
    tex_rows: Sequence[_TexRow],
    tex_result: TexExtractionResult,
) -> InputOrderContract:
    positions = [row.statement.document_position for row in tex_rows]
    if any(position is None for position in positions):
        return "untrusted"
    positioned = cast(list[TexDocumentPosition], positions)
    if any(
        right <= left for left, right in zip(positioned, positioned[1:], strict=False)
    ):
        return "untrusted"
    if any(
        diagnostic.code in _ORDER_BREAKING_TEX_DIAGNOSTICS
        for diagnostic in tex_result.diagnostics
    ):
        return "untrusted"
    return "trusted"


def _claim_links(
    tex_rows: list[_TexRow],
    llm_rows: list[_LlmRow],
    tex_result: TexExtractionResult,
    *,
    diagnostics_enabled: bool,
) -> tuple[tuple[StatementLinkDecision, ...], StatementLinkDiagnostics | None]:
    """Run the one production linker and apply only its stable row identities."""

    run = link_statements(
        tuple(
            StatementLinkTexRow(
                tex_id=row.statement.tex_id,
                content=row.normalized,
                command_content=(
                    PreparedStatementContent.from_text(projection.markdown)
                    if (
                        projection := tex_result.statement_display_projections.get(
                            row.statement.tex_id
                        )
                    )
                    is not None
                    and projection.status in {"rendered", "best_effort"}
                    and projection.markdown is not None
                    else row.normalized
                ),
                raw_command_content=PreparedStatementContent.from_text(
                    row.statement.raw_tex
                ),
                sequence_index=row.position,
            )
            for row in tex_rows
        ),
        tuple(
            StatementLinkLlmRow(
                llm_stable_id=row.stable_id,
                content=row.normalized,
                sequence_index=row.position,
            )
            for row in llm_rows
        ),
        order_contract=_statement_link_order_contract(tex_rows, tex_result),
        diagnostics_enabled=diagnostics_enabled,
    )
    decisions = run.decisions
    decision_by_tex = {row.tex_id: row for row in decisions}
    llm_by_id = {row.stable_id: row for row in llm_rows}
    for tex in tex_rows:
        link = decision_by_tex[tex.statement.tex_id]
        tex.link_decision = link
        if link.outcome != "linked":
            tex.decision = replace(tex.decision, reason=link.reason)
            continue
        assert link.llm_stable_id is not None
        assert link.scores is not None
        llm = llm_by_id[link.llm_stable_id]
        llm.tex_index = tex.position
        tex.canonical_location = llm.location
        tex.decision = replace(
            tex.decision,
            decision="matched",
            llm_index=llm.position,
            method="statement_linker",
            scores=link.scores,
            score=link.scores.ordered_similarity,
            markdown_start_offset=llm.span.start if llm.span else None,
            markdown_end_offset=llm.span.end if llm.span else None,
            reason=None,
        )
    return (
        tuple(decision_by_tex[row.statement.tex_id] for row in tex_rows),
        run.diagnostics,
    )


def _incompatible_recovery_heading(
    *,
    span: TextSpan,
    canonical_type: str,
    location_index: OcrLocationIndex,
) -> bool:
    heading = location_index.preceding_heading(span.start)
    if heading is None:
        return False
    return (
        heading.kind == "statement"
        and heading.statement_type is not None
        and normalize_type(heading.statement_type) != normalize_type(canonical_type)
    )


def _locate_statement_ocr_evidence(
    tex_rows: list[_TexRow],
    markdown_text: str,
    policy: ReconciliationPolicy,
    location_index: OcrLocationIndex,
) -> None:
    unlinked_normalized_counts = Counter(
        row.normalized.text
        for row in tex_rows
        if row.link_decision is not None
        and row.link_decision.outcome == "unlinked"
        and row.normalized.text
    )
    for row in tex_rows:
        if not row.normalized.text:
            continue
        linked = row.link_decision is not None and row.link_decision.outcome == "linked"
        if not linked and unlinked_normalized_counts[row.normalized.text] > 1:
            row.recovery_location_reason = (
                "repeated unanchored TeX content is unsafe to recover"
            )
            row.decision = replace(
                row.decision,
                decision="ambiguous",
                method="recovery",
                reason="repeated unanchored TeX content is unsafe to recover",
            )
            continue
        if _template_source(row.statement):
            row.recovery_location_reason = (
                "template-like source is not eligible for recovery"
            )
            if not linked:
                row.decision = replace(
                    row.decision,
                    method="recovery",
                    reason="template-like source is not eligible for recovery",
                )
            continue
        search_start, search_end, monotone_anchor = _monotone_statement_bounds(
            tex_rows, row.position, len(markdown_text)
        )
        decision = locate_ocr_content(
            markdown_text,
            row.matching_text,
            start=search_start,
            end=search_end,
            kind="statement",
            canonical_type=row.statement.canonical_type,
            display_number=row.statement.display_number,
            policy=policy,
            location_index=location_index,
        )
        row.location_decision = decision
        if decision.accepted is None:
            row.recovery_location_reason = f"OCR recovery abstained: {decision.reason}"
            if not linked:
                row.decision = replace(
                    row.decision,
                    decision="ambiguous"
                    if decision.reason == "ambiguous_tie"
                    else "unmatched",
                    method="recovery",
                    scores=decision.best.scores if decision.best else None,
                    score=(
                        decision.best.scores.ordered_similarity
                        if decision.best
                        else None
                    ),
                    runner_up_score=(
                        decision.runner_up.scores.ordered_similarity
                        if decision.runner_up
                        else None
                    ),
                    reason=f"OCR recovery abstained: {decision.reason}",
                )
            best = decision.best
            if best is not None:
                candidate = best.candidate
                span = TextSpan(candidate.start, candidate.end)
                preceding_heading = location_index.preceding_heading(span.start)
                structurally_bounded = (
                    linked or candidate.method == "heading" or monotone_anchor
                )
                if (
                    policy.approximate_tex_recovery_enabled
                    and decision.evidence_grade == "partial"
                    and structurally_bounded
                    and not (
                        preceding_heading is not None
                        and preceding_heading.kind == "proof"
                    )
                    and not _incompatible_recovery_heading(
                        span=span,
                        canonical_type=row.statement.canonical_type,
                        location_index=location_index,
                    )
                ):
                    row.approximate_recovery_evidence = _RecoveryEvidence(
                        span=span,
                        method=candidate.method,
                        scores=best.scores,
                        runner_up_score=(
                            decision.runner_up.scores.ordered_similarity
                            if decision.runner_up is not None
                            else None
                        ),
                        heading_label=candidate.heading_label,
                        heading_kind=(
                            preceding_heading.kind
                            if preceding_heading is not None
                            else None
                        ),
                        approximate=True,
                    )
            continue
        candidate = decision.accepted.candidate
        span = TextSpan(candidate.start, candidate.end)
        preceding_heading = location_index.preceding_heading(span.start)
        if preceding_heading is not None and preceding_heading.kind == "proof":
            row.recovery_location_reason = "OCR recovery is under a proof heading"
            if not linked:
                row.decision = replace(
                    row.decision,
                    method="recovery",
                    scores=decision.accepted.scores,
                    score=decision.accepted.scores.ordered_similarity,
                    reason="OCR recovery is under a proof heading",
                )
            continue
        if _incompatible_recovery_heading(
            span=span,
            canonical_type=row.statement.canonical_type,
            location_index=location_index,
        ):
            row.recovery_location_reason = (
                "OCR recovery is under an incompatible statement heading"
            )
            if not linked:
                row.decision = replace(
                    row.decision,
                    method="recovery",
                    scores=decision.accepted.scores,
                    score=decision.accepted.scores.ordered_similarity,
                    reason="OCR recovery is under an incompatible statement heading",
                )
            continue
        row.accepted_recovery_evidence = _RecoveryEvidence(
            span,
            candidate.method,
            decision.accepted.scores,
            (
                decision.runner_up.scores.ordered_similarity
                if decision.runner_up
                else None
            ),
            candidate.heading_label
            or (
                preceding_heading.label
                if preceding_heading is not None
                and preceding_heading.kind == "statement"
                else None
            ),
            preceding_heading.kind if preceding_heading is not None else None,
        )


def _locate_proof_evidence(
    *,
    tex_result: TexExtractionResult,
    tex_rows: Sequence[_TexRow],
    llm_rows: Sequence[_LlmRow],
    markdown_text: str,
    policy: ReconciliationPolicy,
    location_index: OcrLocationIndex,
    matching_projection: RenderedTexMatchingProjection,
) -> dict[str, _ProofLocationEvidence]:
    """Locate each TeX proof once, before any statement body can expand."""

    evidence: dict[str, _ProofLocationEvidence] = {}
    owner_index_by_id = {row.statement.tex_id: row.position for row in tex_rows}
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
            owner_index_by_id.get(ownership.owner_statement_id)
            if ownership.status == "resolved"
            and ownership.owner_statement_id is not None
            else None
        )
        search_start = 0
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
                location = None
                evidence[proof.proof_id] = _ProofLocationEvidence(
                    ownership=ownership,
                    owner_tex_index=owner_index,
                    location=location,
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
        location = locate_ocr_content(
            markdown_text,
            proof_text,
            start=search_start,
            kind="proof",
            display_number=(
                tex_rows[owner_index].statement.display_number
                if owner_index is not None
                else None
            ),
            policy=policy,
            location_index=location_index,
        )
        evidence[proof.proof_id] = _ProofLocationEvidence(
            ownership=ownership,
            owner_tex_index=owner_index,
            location=location,
        )
    return evidence


def _plan_recoveries(
    tex_rows: list[_TexRow],
    llm_rows: list[_LlmRow],
    markdown_text: str,
    policy: ReconciliationPolicy,
    location_index: OcrLocationIndex,
) -> None:
    llm_span_index = SpanIndex.build(
        [(row.span, row.position) for row in llm_rows if row.span is not None]
        + [
            (row.canonical_location.span, row.decision.llm_index)
            for row in tex_rows
            if row.decision.decision == "matched"
            and row.decision.llm_index is not None
            and row.canonical_location is not None
            and (llm_rows[row.decision.llm_index].span != row.canonical_location.span)
        ]
    )
    proposed: dict[int, _RecoveryEvidence] = {}
    for row in tex_rows:
        if row.decision.decision != "unmatched" or row.decision.method == "exact":
            continue
        evidence = row.accepted_recovery_evidence
        if (
            evidence is None
            and policy.approximate_tex_recovery_enabled
            and row.display_text is not None
        ):
            evidence = row.approximate_recovery_evidence
        if evidence is None:
            continue
        span = evidence.span
        if llm_span_index.overlaps(span):
            row.decision = replace(
                row.decision,
                decision="ambiguous",
                method="recovery",
                scores=evidence.scores,
                score=evidence.scores.ordered_similarity,
                reason="recovery span overlaps finalized statement content",
            )
            continue
        proposed[row.position] = evidence

    conflicting = conflicting_span_indices(
        {tex_index: evidence.span for tex_index, evidence in proposed.items()}
    )
    for tex_index, evidence in proposed.items():
        row = tex_rows[tex_index]
        if tex_index in conflicting:
            row.decision = replace(
                row.decision,
                decision="ambiguous",
                method="recovery",
                scores=evidence.scores,
                score=evidence.scores.ordered_similarity,
                reason="recovery claims overlap; every claimant abstained",
            )
            continue
        slot, reason = llm_span_index.insertion_slot(
            evidence.span,
            row_count=len(llm_rows),
        )
        if slot is None:
            row.decision = replace(
                row.decision,
                method="recovery",
                scores=evidence.scores,
                score=evidence.scores.ordered_similarity,
                reason=reason,
            )
            continue
        row.recovery_span = evidence.span
        row.recovery_uses_tex = evidence.approximate
        row.canonical_location = CanonicalStatementLocation.admit(
            location=LocatedSpan(
                source_span=None,
                document_span=(evidence.span.start, evidence.span.end),
                location_method="exact_raw",
                start_evidence="raw_exact",
                end_evidence="raw_exact",
                anomalies=("approximate_tex_ocr_geometry",)
                if evidence.approximate
                else (),
            ),
            validation=classify_statement_span_offsets(
                document_markdown=markdown_text,
                statement_text=markdown_text[evidence.span.start : evidence.span.end],
                start=evidence.span.start,
                end=evidence.span.end,
            ),
        )
        row.insertion_slot = slot
        row.decision = replace(
            row.decision,
            decision="recovered",
            method=(
                f"recovery:approximate:{evidence.method}"
                if evidence.approximate
                else f"recovery:{evidence.method}"
            ),
            scores=evidence.scores,
            score=evidence.scores.ordered_similarity,
            runner_up_score=evidence.runner_up_score,
            markdown_start_offset=evidence.span.start,
            markdown_end_offset=evidence.span.end,
            reason=None,
        )


_PROOF_UNCERTAINTY_BUFFER_CHARS = 64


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


def _repair_proof_hazards(
    *,
    tex_proof_locations: Mapping[str, _ProofLocationEvidence],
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
        location = locate_ocr_content(
            markdown_text,
            proof,
            start=row.span.end if row.span is not None else 0,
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


def _plan_body_repairs(
    *,
    tex_rows: list[_TexRow],
    llm_rows: list[_LlmRow],
    tex_result: TexExtractionResult,
    markdown_text: str,
    proof_spans: Sequence[TextSpan],
    policy: ReconciliationPolicy,
) -> tuple[StatementBodyRepairDecision, ...]:
    repair_llm_rows = tuple(
        StatementBodyRepairLlmRow(row.stable_id, row.payload, row.span)
        for row in llm_rows
    )
    llm_by_id = {row.stable_id: row for row in repair_llm_rows}
    decisions: list[StatementBodyRepairDecision] = []
    for tex in tex_rows:
        link = tex.link_decision
        if link is None or link.outcome != "linked":
            continue
        assert link.llm_stable_id is not None
        target = llm_by_id[link.llm_stable_id]
        projection = tex_result.statement_display_projections.get(tex.statement.tex_id)
        rendered = (
            PreparedStatementContent.from_text(
                prepare_statement_repair_projection(projection.markdown)
            )
            if projection is not None
            and projection.status in {"rendered", "best_effort"}
            and projection.markdown is not None
            else tex.normalized
        )
        accepted_span = (
            tex.accepted_recovery_evidence.span
            if tex.accepted_recovery_evidence is not None
            else None
        )
        claimed_spans = [
            row.span
            for row in repair_llm_rows
            if row.stable_id != target.stable_id and row.span is not None
        ] + [
            other.accepted_recovery_evidence.span
            for other in tex_rows
            if other.position != tex.position
            and other.accepted_recovery_evidence is not None
        ]
        decision = repair_linked_statement(
            link=link,
            tex_content=tex.normalized,
            rendered_tex_content=rendered,
            raw_tex_content=PreparedStatementContent.from_text(tex.statement.raw_tex),
            target=target,
            llm_rows=repair_llm_rows,
            markdown_text=markdown_text,
            accepted_ocr_span=accepted_span,
            claimed_statement_spans=claimed_spans,
            proof_spans=proof_spans,
            tex_replacement_body=(
                projection.markdown
                if projection is not None
                and projection.status in {"rendered", "best_effort"}
                else None
            ),
            tex_projection_status=(
                cast("Literal['rendered', 'best_effort']", projection.status)
                if projection is not None
                and projection.status in {"rendered", "best_effort"}
                else None
            ),
            allow_tex_fallback=policy.tex_body_fallback_enabled,
        )
        if (
            decision.action == "replace_from_tex"
            and accepted_span is None
            and tex.approximate_recovery_evidence is not None
            and tex.canonical_location is None
            and target.span is None
        ):
            geometry_span = tex.approximate_recovery_evidence.span
            decision = replace(
                decision,
                geometry_start_offset=geometry_span.start,
                geometry_end_offset=geometry_span.end,
            )
        tex.body_repair_decision = decision
        if decision.action == "replace_from_ocr":
            assert accepted_span is not None
            tex.canonical_location = CanonicalStatementLocation.admit(
                location=LocatedSpan(
                    source_span=None,
                    document_span=(accepted_span.start, accepted_span.end),
                    location_method="exact_raw",
                    start_evidence="raw_exact",
                    end_evidence="raw_exact",
                ),
                validation=classify_statement_span_offsets(
                    document_markdown=markdown_text,
                    statement_text=decision.final_ocr_body or "",
                    start=accepted_span.start,
                    end=accepted_span.end,
                ),
            )
            if tex.canonical_location is None:
                raise ValueError("accepted OCR repair did not produce a canonical span")
        elif decision.action == "replace_from_tex":
            approximate_span = (
                tex.approximate_recovery_evidence.span
                if accepted_span is None
                and tex.approximate_recovery_evidence is not None
                and tex.canonical_location is None
                and target.span is None
                else None
            )
            if approximate_span is None and tex.canonical_location is not None:
                tex.canonical_location = replace(
                    tex.canonical_location,
                    location=replace(
                        tex.canonical_location.location,
                        anomalies=tuple(
                            sorted(
                                {
                                    *tex.canonical_location.location.anomalies,
                                    "approximate_tex_ocr_geometry",
                                }
                            )
                        ),
                    ),
                )
            else:
                geometry_span = approximate_span or target.span
                if geometry_span is None:
                    decisions.append(decision)
                    continue
                tex.canonical_location = CanonicalStatementLocation.admit(
                    location=LocatedSpan(
                        source_span=None,
                        document_span=(geometry_span.start, geometry_span.end),
                        location_method="exact_raw",
                        start_evidence="raw_exact",
                        end_evidence="raw_exact",
                        anomalies=("approximate_tex_ocr_geometry",),
                    ),
                    validation=classify_statement_span_offsets(
                        document_markdown=markdown_text,
                        statement_text=markdown_text[
                            geometry_span.start : geometry_span.end
                        ],
                        start=geometry_span.start,
                        end=geometry_span.end,
                    ),
                )
        decisions.append(decision)
    return tuple(decisions)


def _recovery_payload(row: _TexRow, markdown_text: str) -> FlattenedStatementPayload:
    assert row.recovery_span is not None
    statement_text = (
        row.display_text
        if row.recovery_uses_tex and row.display_text is not None
        else markdown_text[row.recovery_span.start : row.recovery_span.end]
    )
    return FlattenedStatementPayload(
        type=row.statement.canonical_type.title(),
        author_label=row.statement.display_number,
        system_number=None,
        inferred=False,
        statement=statement_text,
        proof=None,
        equations=[],
        references=[],
        index=-1,
        part_file="__tex_reconciliation__.json",
        part_statement_index=row.position,
    )


def _remap_structured_reference_targets(
    *,
    statements: Sequence[ReconciledStatementPayload],
    llm_rows: Sequence[_LlmRow],
    llm_to_final: Mapping[int, int],
) -> None:
    """Translate chunk-local target numbers into final statement identities."""

    source_positions: dict[tuple[str, str], list[int]] = defaultdict(list)
    for row in llm_rows:
        source_system_number = normalize_label_canonical(row.payload.system_number)
        if source_system_number is None:
            continue
        source_positions[(row.payload.part_file, source_system_number)].append(
            row.position
        )

    for row in llm_rows:
        final_source_index = llm_to_final[row.position]
        references = statements[final_source_index]["references"]
        for reference in references:
            reference_payload = cast(dict[str, Any], reference)
            citation = reference_payload.get("citation")
            if isinstance(citation, str) and citation.strip():
                reference_payload.pop("target_identity", None)
                continue
            raw_target = reference_payload.get("target")
            normalized_target = normalize_label_canonical(raw_target)
            if normalized_target is None or not isinstance(raw_target, str):
                reference_payload.pop("target_identity", None)
                continue
            candidate_indices = tuple(
                sorted(
                    {
                        llm_to_final[position]
                        for position in source_positions.get(
                            (row.payload.part_file, normalized_target), []
                        )
                    }
                )
            )
            if len(candidate_indices) == 1:
                identity = StructuredTargetIdentity(
                    source_part=row.payload.part_file,
                    source_statement_index=row.payload.part_statement_index,
                    source_system_number=raw_target.strip(),
                    status="resolved",
                    statement_index=candidate_indices[0],
                )
            elif candidate_indices:
                identity = StructuredTargetIdentity(
                    source_part=row.payload.part_file,
                    source_statement_index=row.payload.part_statement_index,
                    source_system_number=raw_target.strip(),
                    status="ambiguous",
                    candidate_statement_indices=candidate_indices,
                )
            else:
                identity = StructuredTargetIdentity(
                    source_part=row.payload.part_file,
                    source_statement_index=row.payload.part_statement_index,
                    source_system_number=raw_target.strip(),
                    status="not_found",
                )
            reference_payload["target_identity"] = identity.to_dict()


def _build_union(
    tex_rows: list[_TexRow],
    llm_rows: list[_LlmRow],
    markdown_text: str,
    include_recoveries: bool,
    location_index: OcrLocationIndex,
) -> tuple[
    list[ReconciledStatementPayload],
    list[StatementTextOrigin],
    dict[int, int],
    dict[int, CanonicalStatementLocation],
    dict[int, int],
]:
    by_slot: dict[int, list[_TexRow]] = defaultdict(list)
    if include_recoveries:
        for row in tex_rows:
            if row.recovery_span is not None and row.insertion_slot is not None:
                by_slot[row.insertion_slot].append(row)
    statements: list[FlattenedStatementPayload] = []
    origins: list[StatementTextOrigin] = []
    mapping: dict[int, int] = {}
    llm_to_final: dict[int, int] = {}
    locations: dict[int, CanonicalStatementLocation] = {}
    for slot in range(len(llm_rows) + 1):
        for row in sorted(
            by_slot[slot],
            key=lambda item: (
                item.recovery_span.start if item.recovery_span else 0,
                item.recovery_span.end if item.recovery_span else 0,
                item.position,
            ),
        ):
            payload = _recovery_payload(row, markdown_text)
            payload["index"] = len(statements)
            mapping[row.position] = len(statements)
            if row.canonical_location is not None:
                locations[len(statements)] = row.canonical_location
            statements.append(payload)
            origins.append("tex" if row.recovery_uses_tex else "ocr")
        if slot < len(llm_rows):
            llm = llm_rows[slot]
            payload = llm.payload.to_payload()
            payload["index"] = len(statements)
            llm_to_final[llm.position] = len(statements)
            if llm.tex_index is not None:
                tex_row = tex_rows[llm.tex_index]
                mapping[llm.tex_index] = len(statements)
                repair = tex_row.body_repair_decision
                if repair is None:
                    raise ValueError("linked statement has no body repair decision")
                payload = apply_statement_body_repair(llm.payload, repair)
                payload["index"] = len(statements)
                if tex_row.canonical_location is not None:
                    locations[len(statements)] = tex_row.canonical_location
                origin = (
                    "ocr"
                    if repair.action == "replace_from_ocr"
                    else "tex"
                    if repair.action == "replace_from_tex"
                    else "llm"
                )
            elif llm.location is not None:
                locations[len(statements)] = llm.location
                origin = "llm"
            else:
                origin = "llm"
            statements.append(payload)
            origins.append(origin)
    for final_index, payload in enumerate(statements):
        payload["index"] = final_index
        payload["system_number"] = str(final_index + 1)
    finalized = cast(list[ReconciledStatementPayload], statements)
    _remap_structured_reference_targets(
        statements=finalized,
        llm_rows=llm_rows,
        llm_to_final=llm_to_final,
    )
    return finalized, origins, mapping, locations, llm_to_final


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
    forward_evidence = False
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
        if not _source_precedes(statement, proof):
            forward_evidence = True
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
    elif forward_evidence:
        failure = "forward_owner"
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


def _proof_decisions(
    *,
    tex_result: TexExtractionResult,
    tex_rows: list[_TexRow],
    llm_rows: Sequence[_LlmRow],
    statements: list[ReconciledStatementPayload],
    mapping: Mapping[int, int],
    statement_locations: Mapping[int, CanonicalStatementLocation],
    markdown_text: str,
    policy: ReconciliationPolicy,
    location_index: OcrLocationIndex,
    matching_projection: RenderedTexMatchingProjection,
    proof_locations: Mapping[str, _ProofLocationEvidence],
) -> tuple[list[ProofDecision], list[ReconciledStatementPayload]]:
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
        owner = tex_rows[owner_index].statement
        final_index = mapping.get(owner_index)
        owner_location = (
            statement_locations.get(final_index) if final_index is not None else None
        )
        if owner_location is None:
            owner_location = tex_rows[owner_index].canonical_location
        owner_span = owner_location.span if owner_location is not None else None
        if not _source_precedes(owner, proof):
            failed_ownership = replace(
                ownership,
                status="failed",
                owner_statement_id=None,
                method=None,
                failure="forward_owner",
            )
            decisions.append(
                ProofDecision(
                    proof_id=proof.proof_id,
                    ownership=failed_ownership,
                    owner_tex_index=None,
                    decision="ambiguous",
                    owner_final_index=None,
                    location_method=None,
                    reason="proof does not follow its owner in TeX source",
                )
            )
            continue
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
            occupied_proof_owners.add(owner_index)
            decisions.append(
                ProofDecision(
                    proof_id=proof.proof_id,
                    ownership=ownership,
                    owner_tex_index=owner_index,
                    decision="already_complete"
                    if compatible
                    else "attachment_conflict",
                    owner_final_index=final_index,
                    location_method=None,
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
        location = proof_evidence.location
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
                    decision="ambiguous"
                    if location.reason == "ambiguous_tie"
                    else "unmatched",
                    owner_final_index=final_index,
                    location_method=best.candidate.method if best else None,
                    score=best.scores.ordered_similarity if best else None,
                    runner_up_score=location.runner_up.scores.ordered_similarity
                    if location.runner_up
                    else None,
                    reason=f"proof OCR location abstained: {location.reason}",
                )
            )
            continue
        candidate = location.accepted.candidate
        span = TextSpan(candidate.start, candidate.end)
        if span.start < owner_span.end:
            decision_kind = "before_owner"
            reason = "proof OCR span is not strictly after its owner"
        elif finalized_span_index.overlaps(span):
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


def _reconcile_statements(
    statements: Sequence[FlattenedStatement],
    *,
    markdown_text: str,
    tex_result: TexExtractionResult | None,
    llm_locations: Mapping[int, CanonicalStatementLocation | None],
    diagnostics: Sequence[str],
    policy: ReconciliationPolicy | None = None,
    statement_matcher_diagnostics_enabled: bool = False,
) -> ReconciliationResult:
    """Match admitted LLM locations, recover TeX, and attach proofs."""

    selected_policy = policy or ReconciliationPolicy()
    llm_rows = _llm_rows(
        statements,
        locations=llm_locations,
    )
    location_index = build_ocr_location_index(markdown_text)
    if tex_result is None or tex_result.status not in {"available", "partial"}:
        union, origins, _, statement_locations, _ = _build_union(
            [], llm_rows, markdown_text, False, location_index
        )
        return ReconciliationResult(
            statements=tuple(union),
            statement_text_origins=tuple(origins),
            tex_to_final_index=(),
            link_decisions=(),
            body_repair_decisions=(),
            proof_decisions=(),
            diagnostics=tuple(diagnostics),
            statement_locations=tuple(sorted(statement_locations.items())),
        )

    matching_projection = build_rendered_tex_matching_projection(tex_result)
    tex_rows: list[_TexRow] = []
    for index, statement in enumerate(tex_result.statements):
        matching_text = matching_projection.statement_text(statement)
        normalized = PreparedStatementContent.from_text(matching_text)
        projection = tex_result.statement_display_projections.get(statement.tex_id)
        tex_rows.append(
            _TexRow(
                position=index,
                statement=statement,
                matching_text=matching_text,
                display_text=(
                    projection.markdown
                    if projection is not None
                    and projection.status in {"rendered", "best_effort"}
                    else None
                ),
                display_status=projection.status if projection is not None else None,
                normalized=normalized,
                decision=_base_statement_decision(index, statement, normalized),
            )
        )
    link_decisions, statement_link_diagnostics = _claim_links(
        tex_rows,
        llm_rows,
        tex_result,
        diagnostics_enabled=statement_matcher_diagnostics_enabled,
    )
    _locate_statement_ocr_evidence(
        tex_rows,
        markdown_text,
        selected_policy,
        location_index,
    )
    proof_locations = _locate_proof_evidence(
        tex_result=tex_result,
        tex_rows=tex_rows,
        llm_rows=llm_rows,
        markdown_text=markdown_text,
        policy=selected_policy,
        location_index=location_index,
        matching_projection=matching_projection,
    )
    proof_spans = _repair_proof_hazards(
        tex_proof_locations=proof_locations,
        llm_rows=llm_rows,
        markdown_text=markdown_text,
        policy=selected_policy,
        location_index=location_index,
    )
    _plan_recoveries(tex_rows, llm_rows, markdown_text, selected_policy, location_index)
    pending_reference_recoveries = plan_reference_recoveries(
        tex_result=tex_result,
        tex_rows=tex_rows,
        llm_rows=llm_rows,
        markdown_text=markdown_text,
        proof_spans=proof_spans,
        proof_locations=proof_locations,
        policy=selected_policy,
        location_index=location_index,
        matching_projection=matching_projection,
    )
    link_decisions = tuple(
        cast(StatementLinkDecision, row.link_decision) for row in tex_rows
    )
    body_repair_decisions = _plan_body_repairs(
        tex_rows=tex_rows,
        llm_rows=llm_rows,
        tex_result=tex_result,
        markdown_text=markdown_text,
        proof_spans=proof_spans,
        policy=selected_policy,
    )
    union, origins, mapping, statement_locations, _ = _build_union(
        tex_rows,
        llm_rows,
        markdown_text,
        selected_policy.automatic_recovery_enabled,
        location_index,
    )
    proof_decisions, union = _proof_decisions(
        tex_result=tex_result,
        tex_rows=tex_rows,
        llm_rows=llm_rows,
        statements=union,
        mapping=mapping,
        statement_locations=statement_locations,
        markdown_text=markdown_text,
        policy=selected_policy,
        location_index=location_index,
        matching_projection=matching_projection,
        proof_locations=proof_locations,
    )
    _apply_reference_type_corrections(
        tex_result=tex_result,
        tex_rows=tex_rows,
        llm_rows=llm_rows,
        statements=union,
        mapping=mapping,
        pending=pending_reference_recoveries,
        accepted_proof_owners={
            row.proof_id: cast(int, row.owner_tex_index)
            for row in proof_decisions
            if row.accepted and row.owner_tex_index is not None
        },
    )
    reference_recovery_decisions = _finalize_reference_recovery_decisions(
        pending=pending_reference_recoveries,
        tex_rows=tex_rows,
        mapping=mapping,
    )
    return ReconciliationResult(
        statements=tuple(union),
        statement_text_origins=tuple(origins),
        tex_to_final_index=tuple(sorted(mapping.items())),
        link_decisions=link_decisions,
        body_repair_decisions=body_repair_decisions,
        proof_decisions=tuple(proof_decisions),
        statement_link_diagnostics=statement_link_diagnostics,
        reference_recovery_decisions=reference_recovery_decisions,
        diagnostics=tuple(diagnostics),
        statement_locations=tuple(sorted(statement_locations.items())),
    )


def reconcile_statements(
    statements: Sequence[FlattenedStatement],
    *,
    markdown_text: str,
    tex_result: TexExtractionResult | None,
    llm_spans: Mapping[int, tuple[int, int] | None] | None = None,
    policy: ReconciliationPolicy | None = None,
    statement_matcher_diagnostics_enabled: bool = False,
) -> ReconciliationResult:
    """Validate raw caller offsets, then reconcile in one deterministic pass."""

    locations, diagnostics = _admit_raw_llm_locations(
        statements,
        markdown_text=markdown_text,
        llm_spans=llm_spans or {},
    )
    return _reconcile_statements(
        statements,
        markdown_text=markdown_text,
        tex_result=tex_result,
        llm_locations=locations,
        diagnostics=diagnostics,
        policy=policy,
        statement_matcher_diagnostics_enabled=statement_matcher_diagnostics_enabled,
    )


def _reconcile_admitted_statements(
    statements: Sequence[FlattenedStatement],
    *,
    markdown_text: str,
    tex_result: TexExtractionResult | None,
    llm_locations: Mapping[int, CanonicalStatementLocation | None],
    policy: ReconciliationPolicy | None = None,
    statement_matcher_diagnostics_enabled: bool = False,
) -> ReconciliationResult:
    """Reconcile locations already admitted by the live extraction boundary."""

    return _reconcile_statements(
        statements,
        markdown_text=markdown_text,
        tex_result=tex_result,
        llm_locations=llm_locations,
        diagnostics=(),
        policy=policy,
        statement_matcher_diagnostics_enabled=statement_matcher_diagnostics_enabled,
    )


__all__ = ["reconcile_statements"]
