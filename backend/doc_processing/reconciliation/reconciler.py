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
    StatementRowLocationResult,
)
from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical,
    normalize_type,
)
from doc_processing.matching.content import (
    PreparedStatementContent,
)
from doc_processing.matching.statement_alignment import InputOrderContract
from doc_processing.references.identity import StructuredTargetIdentity
from doc_processing.statement_span_validation import classify_statement_span_offsets
from doc_processing.text_spans import TextSpan
from doc_processing.tex_source.contracts import (
    TexDocumentPosition,
    TexExtractionResult,
    TexStatement,
)
from doc_processing.tex_source.rendered_text import (
    build_rendered_tex_matching_projection,
)

from .contracts import (
    ReconciliationPolicy,
    ReconciliationResult,
    ReconciledStatementPayload,
    StatementTextOrigin,
)
from .intervals import SpanIndex, conflicting_span_indices
from .location import (
    OcrLocationIndex,
    build_ocr_location_index,
    locate_ocr_content,
)
from .merged_row_recovery import recover_merged_llm_rows
from ._recovery_support import _monotone_statement_bounds, _template_source
from ._state import (
    _LlmRow,
    _RecoveryEvidence,
    _StatementState,
    _TexRow,
    _require_link_decision,
)
from .proof_reconciliation import (
    locate_proof_evidence,
    reconcile_proofs,
    repair_proof_hazards,
)
from .reference_recovery import (
    finalize_reference_recoveries,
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
    StatementLinkIdentityConflict,
    StatementLinkLlmRow,
    StatementLinkTexRow,
    link_statements,
)
from .statement_identity import (
    StatementIdentityDecision,
    resolve_statement_identity,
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
    location_results: Mapping[int, StatementRowLocationResult] | None = None,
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
                location_result=(
                    location_results.get(source_index)
                    if location_results is not None
                    else None
                ),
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


def _statement_link_llm_row(
    row: _LlmRow,
    location_index: OcrLocationIndex,
    policy: ReconciliationPolicy,
) -> StatementLinkLlmRow:
    heading_type, heading_label = _localized_llm_heading(row, location_index)
    if row.location is None:
        recovery = locate_ocr_content(
            location_index.markdown_text,
            row.payload.statement,
            start=0,
            end=len(location_index.markdown_text),
            kind="statement",
            canonical_type=None,
            display_number=None,
            policy=policy,
            location_index=location_index,
        )
        accepted = recovery.accepted
        if accepted is not None:
            candidate = accepted.candidate
            heading = location_index.enclosing_statement_heading(
                candidate.start, candidate.end
            )
            if heading is not None:
                heading_type = heading.statement_type
                heading_label = heading.label
    return StatementLinkLlmRow(
        llm_stable_id=row.stable_id,
        content=row.normalized,
        sequence_index=row.position,
        author_label=row.payload.author_label,
        canonical_type=row.canonical_type,
        start_offset=row.span.start if row.span is not None else None,
        end_offset=row.span.end if row.span is not None else None,
        ocr_heading_type=heading_type,
        ocr_heading_label=heading_label,
    )


def _claim_links(
    tex_rows: list[_TexRow],
    llm_rows: list[_LlmRow],
    tex_result: TexExtractionResult,
    location_index: OcrLocationIndex,
    policy: ReconciliationPolicy,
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
                    PreparedStatementContent.from_text(cast(str, projection.markdown))
                    if (
                        projection := tex_result.statement_display_projections.get(
                            row.statement.tex_id
                        )
                    )
                    is not None
                    and projection.status in {"rendered", "best_effort"}
                    else row.normalized
                ),
                raw_command_content=PreparedStatementContent.from_text(
                    row.statement.raw_tex
                ),
                sequence_index=row.position,
                author_label=row.statement.display_number,
                canonical_type=row.statement.canonical_type,
                number_authority=row.statement.number_authority,
            )
            for row in tex_rows
        ),
        tuple(_statement_link_llm_row(row, location_index, policy) for row in llm_rows),
        order_contract=_statement_link_order_contract(tex_rows, tex_result),
        diagnostics_enabled=diagnostics_enabled,
    )
    decisions = run.decisions
    decision_by_tex = {row.tex_id: row for row in decisions}
    conflicts_by_tex: dict[str, list[StatementLinkIdentityConflict]] = defaultdict(list)
    for conflict in run.identity_conflicts:
        conflicts_by_tex[conflict.tex_id].append(conflict)
    llm_by_id = {row.stable_id: row for row in llm_rows}
    for tex in tex_rows:
        link = decision_by_tex[tex.statement.tex_id]
        tex.link_decision = link
        tex.rejected_identity_conflicts = tuple(conflicts_by_tex[tex.statement.tex_id])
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
    for tex in tex_rows:
        _require_link_decision(tex, phase="statement linking")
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
        if _require_link_decision(row, phase="OCR evidence location").outcome
        == "unlinked"
        and row.normalized.text
    )
    for row in tex_rows:
        if not row.normalized.text:
            continue
        linked = (
            _require_link_decision(row, phase="OCR evidence location").outcome
            == "linked"
        )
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
            canonical_type=None,
            display_number=None,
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
        complete_evidence = _RecoveryEvidence(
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
        row.complete_ocr_evidence = complete_evidence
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
        row.accepted_recovery_evidence = complete_evidence


def _localized_statement_heading(
    row: _TexRow,
    location_index: OcrLocationIndex | None = None,
    linked_llm: _LlmRow | None = None,
) -> tuple[str | None, str | None]:
    if linked_llm is not None:
        return _localized_llm_heading(linked_llm, location_index)
    if location_index is None:
        return row.ocr_heading_type, row.ocr_heading_label
    decision = row.location_decision
    accepted = decision.accepted if decision is not None else None
    if accepted is None:
        return None, None
    candidate = accepted.candidate
    heading = location_index.enclosing_statement_heading(candidate.start, candidate.end)
    if heading is None:
        return None, None
    return heading.statement_type, heading.label


def _localized_llm_heading(
    row: _LlmRow,
    location_index: OcrLocationIndex | None,
) -> tuple[str | None, str | None]:
    """Read exact heading evidence only from the accepted linked OCR location."""

    if location_index is None or row.location is None:
        return None, None
    span = row.location.span
    carried = row.location_result
    if carried is not None:
        scope = carried.prepared_scope
        if not (scope.document_start <= span.start and span.end <= scope.document_end):
            return None, None
    heading = location_index.enclosing_statement_heading(span.start, span.end)
    if heading is None:
        return None, None
    if carried is not None and not (
        carried.prepared_scope.document_start
        <= heading.start
        < carried.prepared_scope.document_end
    ):
        return None, None
    return heading.statement_type, heading.label


def _resolve_linked_identities(
    tex_rows: Sequence[_TexRow],
    llm_rows: Sequence[_LlmRow],
    location_index: OcrLocationIndex,
) -> None:
    llm_by_position = {row.position: row for row in llm_rows}
    for row in tex_rows:
        link = _require_link_decision(row, phase="statement identity resolution")
        if link.outcome != "linked":
            heading_type, heading_label = _localized_statement_heading(
                row, location_index
            )
            row.ocr_heading_type = heading_type
            row.ocr_heading_label = heading_label
            row.identity_decision = resolve_statement_identity(
                statement=row.statement,
                link=None,
                llm_stable_id=None,
                original_llm_type=None,
                original_llm_author_label=None,
                ocr_heading_type=heading_type,
                ocr_heading_label=heading_label,
            )
            continue
        llm_index = row.decision.llm_index
        if llm_index is None:
            raise RuntimeError("linked statement identity has no LLM owner")
        llm = llm_by_position[llm_index]
        eligibility = link.correction_eligibility
        if eligibility is None:
            raise RuntimeError("linked statement has no correction eligibility")
        heading_type = eligibility.ocr_heading_type
        heading_label = eligibility.ocr_heading_label
        row.ocr_heading_type = heading_type
        row.ocr_heading_label = heading_label
        row.identity_decision = resolve_statement_identity(
            statement=row.statement,
            link=link,
            llm_stable_id=llm.stable_id,
            original_llm_type=llm.payload.type,
            original_llm_author_label=llm.payload.author_label,
            ocr_heading_type=heading_type,
            ocr_heading_label=heading_label,
        )


def _plan_recoveries(
    tex_rows: list[_TexRow],
    llm_rows: list[_LlmRow],
    markdown_text: str,
    policy: ReconciliationPolicy,
) -> None:
    for row in tex_rows:
        _require_link_decision(row, phase="statement recovery planning")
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
        row.canonical_location = CanonicalStatementLocation.from_exact_document_span(
            markdown_text,
            evidence.span,
            anomalies=("approximate_tex_ocr_geometry",) if evidence.approximate else (),
        )
        row.insertion_slot = slot
        row.decision = replace(
            row.decision,
            decision="recovered",
            method=(
                f"merged_row_recovery:{evidence.method}"
                if row.merged_recovery_llm_id is not None
                else f"recovery:approximate:{evidence.method}"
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
        link = _require_link_decision(tex, phase="statement body repair")
        if link.outcome != "linked":
            continue
        assert link.llm_stable_id is not None
        target = llm_by_id[link.llm_stable_id]
        projection = tex_result.statement_display_projections.get(tex.statement.tex_id)
        rendered = (
            PreparedStatementContent.from_text(
                prepare_statement_repair_projection(cast(str, projection.markdown))
            )
            if projection is not None
            and projection.status in {"rendered", "best_effort"}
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
                cast(str, projection.markdown)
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
            tex.canonical_location = (
                CanonicalStatementLocation.from_exact_document_span(
                    markdown_text,
                    accepted_span,
                )
            )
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
                tex.canonical_location = (
                    CanonicalStatementLocation.from_exact_document_span(
                        markdown_text,
                        geometry_span,
                        anomalies=("approximate_tex_ocr_geometry",),
                    )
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
    heading_type, heading_label = _localized_statement_heading(row)
    identity = row.identity_decision or resolve_statement_identity(
        statement=row.statement,
        link=None,
        llm_stable_id=None,
        original_llm_type=None,
        original_llm_author_label=None,
        ocr_heading_type=heading_type,
        ocr_heading_label=heading_label,
    )
    row.identity_decision = identity
    return FlattenedStatementPayload(
        type=identity.canonical_type.title(),
        author_label=identity.canonical_author_label,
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
) -> tuple[
    list[ReconciledStatementPayload],
    list[StatementTextOrigin],
    list[StatementIdentityDecision],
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
    identities: list[StatementIdentityDecision] = []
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
            if row.identity_decision is None:
                raise RuntimeError("recovered statement has no reconciled identity")
            identities.append(row.identity_decision)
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
                identity = tex_row.identity_decision
                if identity is None:
                    heading_type, heading_label = _localized_statement_heading(tex_row)
                    identity = resolve_statement_identity(
                        statement=tex_row.statement,
                        link=_require_link_decision(
                            tex_row, phase="statement union identity"
                        ),
                        llm_stable_id=llm.stable_id,
                        original_llm_type=llm.payload.type,
                        original_llm_author_label=llm.payload.author_label,
                        ocr_heading_type=heading_type,
                        ocr_heading_label=heading_label,
                    )
                    tex_row.identity_decision = identity
                payload["type"] = identity.canonical_type.title()
                payload["author_label"] = identity.canonical_author_label
                if tex_row.canonical_location is not None:
                    locations[len(statements)] = tex_row.canonical_location
                elif llm.location is not None:
                    locations[len(statements)] = llm.location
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
                identity = resolve_statement_identity(
                    statement=None,
                    link=None,
                    llm_stable_id=llm.stable_id,
                    original_llm_type=llm.payload.type,
                    original_llm_author_label=llm.payload.author_label,
                )
            else:
                origin = "llm"
                identity = resolve_statement_identity(
                    statement=None,
                    link=None,
                    llm_stable_id=llm.stable_id,
                    original_llm_type=llm.payload.type,
                    original_llm_author_label=llm.payload.author_label,
                )
            statements.append(payload)
            origins.append(origin)
            identities.append(identity)
    for final_index, payload in enumerate(statements):
        payload["index"] = final_index
        payload["system_number"] = str(final_index + 1)
    finalized = cast(list[ReconciledStatementPayload], statements)
    _remap_structured_reference_targets(
        statements=finalized,
        llm_rows=llm_rows,
        llm_to_final=llm_to_final,
    )
    return finalized, origins, identities, mapping, locations, llm_to_final


def _reconcile_statements(
    statements: Sequence[FlattenedStatement],
    *,
    markdown_text: str,
    tex_result: TexExtractionResult | None,
    llm_locations: Mapping[int, CanonicalStatementLocation | None],
    diagnostics: Sequence[str],
    llm_location_results: Mapping[int, StatementRowLocationResult] | None = None,
    policy: ReconciliationPolicy | None = None,
    collect_matcher_diagnostics: bool = False,
) -> ReconciliationResult:
    """Match admitted LLM locations, recover TeX, and attach proofs."""

    selected_policy = policy or ReconciliationPolicy()
    llm_rows = _llm_rows(
        statements,
        locations=llm_locations,
        location_results=llm_location_results,
    )
    if tex_result is None or tex_result.status not in {"available", "partial"}:
        union, origins, identities, _, statement_locations, _ = _build_union(
            [], llm_rows, markdown_text, False
        )
        return ReconciliationResult(
            statements=tuple(union),
            statement_text_origins=tuple(origins),
            statement_identity_decisions=tuple(identities),
            tex_to_final_index=(),
            link_decisions=(),
            body_repair_decisions=(),
            proof_decisions=(),
            diagnostics=tuple(diagnostics),
            statement_locations=tuple(sorted(statement_locations.items())),
        )

    location_index = build_ocr_location_index(markdown_text)
    matching_projection = (
        tex_result.rendered_matching_projection
        or build_rendered_tex_matching_projection(tex_result)
    )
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
                    cast(str, projection.markdown)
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
        location_index,
        selected_policy,
        diagnostics_enabled=collect_matcher_diagnostics,
    )
    _locate_statement_ocr_evidence(
        tex_rows,
        markdown_text,
        selected_policy,
        location_index,
    )
    _resolve_linked_identities(tex_rows, llm_rows, location_index)
    proof_locations = locate_proof_evidence(
        tex_result=tex_result,
        tex_rows=tex_rows,
        llm_rows=llm_rows,
        markdown_text=markdown_text,
        policy=selected_policy,
        location_index=location_index,
        matching_projection=matching_projection,
    )
    proof_spans = repair_proof_hazards(
        tex_proof_locations=proof_locations,
        llm_rows=llm_rows,
        markdown_text=markdown_text,
        policy=selected_policy,
        location_index=location_index,
    )
    merged_row_recovery_decisions = recover_merged_llm_rows(
        tex_rows=tex_rows,
        llm_rows=llm_rows,
        markdown_text=markdown_text,
        location_index=location_index,
        proof_spans=proof_spans,
        automatic_recovery_enabled=selected_policy.automatic_recovery_enabled,
    )
    _plan_recoveries(tex_rows, llm_rows, markdown_text, selected_policy)
    pending_reference_recoveries = plan_reference_recoveries(
        tex_result=tex_result,
        tex_rows=tex_rows,
        llm_rows=llm_rows,
        markdown_text=markdown_text,
        proof_spans=proof_spans,
        proof_locations=proof_locations,
        policy=selected_policy,
        location_index=location_index,
    )
    link_decisions = tuple(
        _require_link_decision(row, phase="reconciliation result assembly")
        for row in tex_rows
    )
    statement_link_identity_conflicts = tuple(
        conflict for row in tex_rows for conflict in row.rejected_identity_conflicts
    )
    body_repair_decisions = _plan_body_repairs(
        tex_rows=tex_rows,
        llm_rows=llm_rows,
        tex_result=tex_result,
        markdown_text=markdown_text,
        proof_spans=proof_spans,
        policy=selected_policy,
    )
    union, origins, identities, mapping, statement_locations, _ = _build_union(
        tex_rows,
        llm_rows,
        markdown_text,
        selected_policy.automatic_recovery_enabled,
    )
    proof_decisions, union = reconcile_proofs(
        tex_result=tex_result,
        tex_rows=tex_rows,
        statements=union,
        mapping=mapping,
        statement_locations=statement_locations,
        markdown_text=markdown_text,
        policy=selected_policy,
        matching_projection=matching_projection,
        proof_locations=proof_locations,
    )
    reference_recovery_decisions = finalize_reference_recoveries(
        tex_result=tex_result,
        tex_rows=tex_rows,
        llm_rows=llm_rows,
        statements=union,
        mapping=mapping,
        plan=pending_reference_recoveries,
        resolved_proof_owners={
            row.proof_id: cast(int, row.owner_tex_index)
            for row in proof_decisions
            if row.semantic_owner_resolved
        },
    )
    return ReconciliationResult(
        statements=tuple(union),
        statement_text_origins=tuple(origins),
        statement_identity_decisions=tuple(identities),
        tex_to_final_index=tuple(sorted(mapping.items())),
        link_decisions=link_decisions,
        statement_link_identity_conflicts=statement_link_identity_conflicts,
        body_repair_decisions=body_repair_decisions,
        proof_decisions=tuple(proof_decisions),
        merged_row_recovery_decisions=merged_row_recovery_decisions,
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
    collect_matcher_diagnostics: bool = False,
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
        collect_matcher_diagnostics=collect_matcher_diagnostics,
    )


def _reconcile_admitted_statements(
    statements: Sequence[FlattenedStatement],
    *,
    markdown_text: str,
    tex_result: TexExtractionResult | None,
    llm_locations: Mapping[int, CanonicalStatementLocation | None],
    llm_location_results: Mapping[int, StatementRowLocationResult] | None = None,
    policy: ReconciliationPolicy | None = None,
    collect_matcher_diagnostics: bool = False,
) -> ReconciliationResult:
    """Reconcile locations already admitted by the live extraction boundary."""

    return _reconcile_statements(
        statements,
        markdown_text=markdown_text,
        tex_result=tex_result,
        llm_locations=llm_locations,
        llm_location_results=llm_location_results,
        diagnostics=(),
        policy=policy,
        collect_matcher_diagnostics=collect_matcher_diagnostics,
    )


__all__ = ["reconcile_statements"]
