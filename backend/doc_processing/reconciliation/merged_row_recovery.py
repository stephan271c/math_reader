"""Conservative recovery of TeX statements merged into one located LLM row."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from doc_processing.extraction.parts import FlattenedStatement
from doc_processing.extraction.statement_location import CanonicalStatementLocation
from doc_processing.latex_utils.references.normalization import normalize_type
from doc_processing.matching.content import (
    ContentGateThresholds,
    PreparedStatementContent,
)
from doc_processing.matching.statement_identity import collect_statement_pair_evidence
from doc_processing.text_spans import TextSpan, spans_overlap, trim_text_span

from ._state import _LlmRow, _TexRow, _require_link_decision
from .contracts import (
    MergedRowRecoveryAction,
    MergedRowRecoveryDecision,
    MergedRowSegmentEvidence,
    MergedRowSegmentRole,
)
from .location import OcrLocationIndex
from .statement_linker import (
    StatementLinkDecision,
    _bounded_command_evidence,
    canonical_author_label,
    statement_correction_eligibility,
)
from .statement_identity import resolve_statement_identity


_MERGED_SEGMENT_GATE = ContentGateThresholds(6, 0.97, 0.97, 0.95)
_MERGED_SEGMENT_MIN_MARGIN = 0.08
_MERGED_OWNER_MIN_TOKENS = 4


def _strictly_contains(outer: TextSpan, inner: TextSpan) -> bool:
    return (
        outer.start <= inner.start
        and inner.end <= outer.end
        and (outer.start < inner.start or inner.end < outer.end)
    )


def _segment_span(row: _TexRow, llm_span: TextSpan) -> TextSpan | None:
    evidence = row.complete_ocr_evidence
    decision = row.location_decision
    if (
        evidence is None
        or evidence.approximate
        or decision is None
        or decision.accepted is None
        or decision.evidence_grade != "complete"
        or not _MERGED_SEGMENT_GATE.accepts(evidence.scores)
        or (
            decision.ambiguity_margin is not None
            and decision.ambiguity_margin < _MERGED_SEGMENT_MIN_MARGIN
        )
        or not _strictly_contains(llm_span, evidence.span)
    ):
        return None
    return evidence.span


def _potential_span(row: _TexRow, llm_span: TextSpan) -> TextSpan | None:
    accepted = _segment_span(row, llm_span)
    if accepted is not None:
        return accepted
    decision = row.location_decision
    best = decision.best if decision is not None else None
    if best is None:
        return None
    span = TextSpan(best.candidate.start, best.candidate.end)
    return span if _strictly_contains(llm_span, span) else None


def _segment_evidence(
    row: _TexRow,
    span: TextSpan,
    *,
    role: MergedRowSegmentRole,
) -> MergedRowSegmentEvidence:
    return MergedRowSegmentEvidence(
        tex_id=row.statement.tex_id,
        tex_label=canonical_author_label(row.statement.display_number),
        tex_type=normalize_type(row.statement.canonical_type),
        start_offset=span.start,
        end_offset=span.end,
        role=role,
    )


def _decision(
    *,
    llm: _LlmRow,
    original_span: TextSpan,
    rows: Sequence[tuple[_TexRow, TextSpan]],
    action: MergedRowRecoveryAction,
    evidence: str,
    reason: str,
    owner: _TexRow | None = None,
    remaining_owner_span: TextSpan | None = None,
) -> MergedRowRecoveryDecision:
    return MergedRowRecoveryDecision(
        llm_stable_id=llm.stable_id,
        llm_label=canonical_author_label(llm.payload.author_label),
        llm_type=normalize_type(llm.payload.type),
        llm_start_offset=original_span.start,
        llm_end_offset=original_span.end,
        action=action,
        evidence=evidence,
        reason=reason,
        segments=tuple(
            _segment_evidence(
                row,
                span,
                role=(
                    "owner"
                    if owner is row
                    else "recovered"
                    if action == "split_recovered"
                    else "candidate"
                ),
            )
            for row, span in sorted(rows, key=lambda item: item[0].position)
        ),
        owner_start_offset=(
            remaining_owner_span.start if remaining_owner_span is not None else None
        ),
        owner_end_offset=(
            remaining_owner_span.end if remaining_owner_span is not None else None
        ),
    )


def _only_ignorable_gaps(
    markdown_text: str,
    llm_span: TextSpan,
    ordered_spans: Sequence[TextSpan],
) -> bool:
    bounds = [llm_span.start]
    for span in ordered_spans:
        bounds.extend((span.start, span.end))
    bounds.append(llm_span.end)
    return all(
        not PreparedStatementContent.from_text(markdown_text[start:end]).text
        for start, end in zip(bounds[::2], bounds[1::2], strict=True)
    )


def _apply_split(
    *,
    llm: _LlmRow,
    owner: _TexRow,
    recoveries: Sequence[tuple[_TexRow, TextSpan]],
    owner_span: TextSpan,
    markdown_text: str,
    location_index: OcrLocationIndex,
) -> None:
    owner_payload = dict(llm.payload.to_payload())
    owner_payload["statement"] = markdown_text[owner_span.start : owner_span.end]
    shortened = FlattenedStatement.from_payload(owner_payload)
    shortened_content = PreparedStatementContent.from_text(shortened.statement)
    pair = collect_statement_pair_evidence(
        owner.normalized,
        shortened_content,
        command_source=owner.normalized,
        raw_command_source=PreparedStatementContent.from_text(owner.statement.raw_tex),
    )
    command_evidence = _bounded_command_evidence(pair.command_evidence)
    heading = location_index.enclosing_statement_heading(
        owner_span.start, owner_span.end
    )
    scope = (
        llm.location_result.prepared_scope if llm.location_result is not None else None
    )
    if heading is not None and (
        scope is None
        or (
            scope.document_start <= owner_span.start
            and owner_span.end <= scope.document_end
            and scope.document_start <= heading.start < scope.document_end
        )
    ):
        heading_type = heading.statement_type
        heading_label = heading.label
    else:
        heading_type = None
        heading_label = None
    eligibility = statement_correction_eligibility(
        tex_id=owner.statement.tex_id,
        llm_stable_id=llm.stable_id,
        link_method="merged_row_recovery",
        assignment_method=None,
        order_disposition=None,
        exact_safe=pair.exact_safe_equal,
        scores=pair.scores,
        command_evidence=command_evidence,
        correction_margin=None,
        number_authority=owner.statement.number_authority,
        tex_canonical_type=owner.statement.canonical_type,
        ocr_heading_type=heading_type,
        ocr_heading_label=heading_label,
    )
    link = StatementLinkDecision(
        tex_id=owner.statement.tex_id,
        outcome="linked",
        llm_stable_id=llm.stable_id,
        exact_safe=pair.exact_safe_equal,
        scores=pair.scores,
        tie_break_id=f"{owner.statement.tex_id}|{llm.stable_id}",
        command_evidence=command_evidence,
        reason=None,
        correction_eligibility=eligibility,
        link_method="merged_row_recovery",
    )
    location = CanonicalStatementLocation.from_exact_document_span(
        markdown_text, owner_span
    )
    llm.payload = shortened
    llm.normalized = shortened_content
    llm.canonical_type = normalize_type(shortened.type)
    llm.location = location
    llm.tex_index = owner.position
    owner.link_decision = link
    owner.identity_decision = resolve_statement_identity(
        statement=owner.statement,
        link=link,
        llm_stable_id=llm.stable_id,
        original_llm_type=shortened.type,
        original_llm_author_label=shortened.author_label,
        ocr_heading_type=heading_type,
        ocr_heading_label=heading_label,
    )
    owner.ocr_heading_type = heading_type
    owner.ocr_heading_label = heading_label
    owner.canonical_location = location
    owner.decision = replace(
        owner.decision,
        decision="matched",
        llm_index=llm.position,
        method="merged_row_recovery:owner",
        scores=pair.scores,
        score=pair.scores.ordered_similarity,
        markdown_start_offset=owner_span.start,
        markdown_end_offset=owner_span.end,
        reason=None,
    )
    for row, _ in recoveries:
        if row.complete_ocr_evidence is None:
            raise RuntimeError("merged-row split lost complete OCR evidence")
        row.accepted_recovery_evidence = row.complete_ocr_evidence
        row.merged_recovery_llm_id = llm.stable_id


def _single_owner_remainder(
    markdown_text: str,
    llm_span: TextSpan,
    recovered_span: TextSpan,
) -> tuple[TextSpan | None, str | None]:
    left = trim_text_span(markdown_text, llm_span.start, recovered_span.start)
    right = trim_text_span(markdown_text, recovered_span.end, llm_span.end)
    if left is not None and right is not None:
        return None, "owner_remainder_discontiguous"
    remaining = left or right
    if remaining is None:
        return None, "owner_remainder_empty"
    owner_span, owner_text = remaining
    if (
        len(PreparedStatementContent.from_text(owner_text).tokens)
        < _MERGED_OWNER_MIN_TOKENS
    ):
        return None, "owner_remainder_too_short"
    return owner_span, None


def _apply_single_split(
    *,
    llm: _LlmRow,
    recovered: _TexRow,
    owner_span: TextSpan,
    markdown_text: str,
) -> None:
    owner_payload = dict(llm.payload.to_payload())
    owner_payload["statement"] = markdown_text[owner_span.start : owner_span.end]
    shortened = FlattenedStatement.from_payload(owner_payload)
    llm.payload = shortened
    llm.normalized = PreparedStatementContent.from_text(shortened.statement)
    llm.canonical_type = normalize_type(shortened.type)
    llm.location = CanonicalStatementLocation.from_exact_document_span(
        markdown_text, owner_span
    )
    if recovered.complete_ocr_evidence is None:
        raise RuntimeError("merged-row split lost complete OCR evidence")
    recovered.accepted_recovery_evidence = recovered.complete_ocr_evidence
    recovered.merged_recovery_llm_id = llm.stable_id


def _single_subspan_decision(
    *,
    llm: _LlmRow,
    original_span: TextSpan,
    row: _TexRow,
    potential_span: TextSpan,
    llm_rows: Sequence[_LlmRow],
    markdown_text: str,
    proof_spans: Sequence[TextSpan],
) -> MergedRowRecoveryDecision | None:
    link = _require_link_decision(row, phase="single-subspan merged-row recovery")
    conflict = link.identity_conflict
    if (
        link.reason != "label_identity_conflict"
        or conflict is None
        or conflict.llm_stable_id != llm.stable_id
    ):
        return None
    accepted_span = _segment_span(row, original_span)
    if accepted_span is None:
        return _decision(
            llm=llm,
            original_span=original_span,
            rows=((row, potential_span),),
            action="abstained",
            evidence="strict_differently_labeled_subspan",
            reason="ambiguous_segment_boundary",
        )
    owner_span, owner_reason = _single_owner_remainder(
        markdown_text, original_span, accepted_span
    )
    if owner_span is None:
        return _decision(
            llm=llm,
            original_span=original_span,
            rows=((row, accepted_span),),
            action="abstained",
            evidence="strict_differently_labeled_subspan",
            reason=owner_reason or "owner_remainder_ambiguous",
        )
    auxiliary_payload_is_ambiguous = bool(
        llm.payload.proof or llm.payload.equations or llm.payload.references
    )
    other_llm_overlap = any(
        other is not llm
        and other.span is not None
        and spans_overlap(original_span, other.span)
        for other in llm_rows
    )
    proof_overlap = any(
        spans_overlap(span, proof_span)
        for span in (accepted_span, owner_span)
        for proof_span in proof_spans
    )
    if (
        llm.tex_index is not None
        or llm.canonical_type is None
        or auxiliary_payload_is_ambiguous
        or other_llm_overlap
        or proof_overlap
    ):
        return _decision(
            llm=llm,
            original_span=original_span,
            rows=((row, accepted_span),),
            action="abstained",
            evidence="strict_differently_labeled_subspan",
            reason=(
                "existing_link_conflict"
                if llm.tex_index is not None
                else "incompatible_owner_identity"
                if llm.canonical_type is None
                else "ambiguous_auxiliary_payload"
                if auxiliary_payload_is_ambiguous
                else "overlapping_llm_geometry"
                if other_llm_overlap
                else "proof_overlap"
            ),
            remaining_owner_span=owner_span,
        )
    _apply_single_split(
        llm=llm,
        recovered=row,
        owner_span=owner_span,
        markdown_text=markdown_text,
    )
    return _decision(
        llm=llm,
        original_span=original_span,
        rows=((row, accepted_span),),
        action="split_recovered",
        evidence="strict_differently_labeled_subspan",
        reason="unique_contiguous_owner_remainder",
        remaining_owner_span=owner_span,
    )


def recover_merged_llm_rows(
    *,
    tex_rows: list[_TexRow],
    llm_rows: list[_LlmRow],
    markdown_text: str,
    location_index: OcrLocationIndex,
    proof_spans: Sequence[TextSpan],
    automatic_recovery_enabled: bool,
) -> tuple[MergedRowRecoveryDecision, ...]:
    """Split only uniquely ordered, proof-safe, high-confidence OCR segments."""

    if not automatic_recovery_enabled:
        return ()

    decisions: list[MergedRowRecoveryDecision] = []
    for llm in llm_rows:
        original_span = llm.span
        llm_label = canonical_author_label(llm.payload.author_label)
        if original_span is None or llm_label is None:
            continue
        potential = [
            (row, span)
            for row in tex_rows
            if (span := _potential_span(row, original_span)) is not None
        ]
        if len(potential) == 1:
            row, potential_span = potential[0]
            single = _single_subspan_decision(
                llm=llm,
                original_span=original_span,
                row=row,
                potential_span=potential_span,
                llm_rows=llm_rows,
                markdown_text=markdown_text,
                proof_spans=proof_spans,
            )
            if single is not None:
                decisions.append(single)
            continue
        if not potential:
            continue
        accepted = [
            (row, span)
            for row, _ in potential
            if (span := _segment_span(row, original_span)) is not None
        ]
        evidence = "ordered_complete_ocr_subspans"
        if len(accepted) != len(potential):
            decisions.append(
                _decision(
                    llm=llm,
                    original_span=original_span,
                    rows=potential,
                    action="abstained",
                    evidence=evidence,
                    reason="ambiguous_segment_boundary",
                )
            )
            continue
        owners = [
            (row, span)
            for row, span in accepted
            if canonical_author_label(row.statement.display_number) == llm_label
        ]
        if len(owners) != 1:
            decisions.append(
                _decision(
                    llm=llm,
                    original_span=original_span,
                    rows=accepted,
                    action="abstained",
                    evidence=evidence,
                    reason="owner_label_not_unique",
                )
            )
            continue
        owner, owner_span = owners[0]
        ordered = sorted(accepted, key=lambda item: (item[1].start, item[1].end))
        positions = [row.position for row, _ in ordered]
        spans = [span for _, span in ordered]
        partition_reason = (
            "owner_segment_internal"
            if ordered[0][0] is not owner and ordered[-1][0] is not owner
            else "crossing_tex_order"
            if positions != list(range(positions[0], positions[0] + len(positions)))
            else "overlapping_segment_boundaries"
            if any(
                left.end > right.start
                for left, right in zip(spans, spans[1:], strict=False)
            )
            else "proof_overlap"
            if any(
                spans_overlap(span, proof_span)
                for span in spans
                for proof_span in proof_spans
            )
            else "unexplained_partition_content"
            if not _only_ignorable_gaps(markdown_text, original_span, spans)
            else None
        )
        if partition_reason is not None:
            decisions.append(
                _decision(
                    llm=llm,
                    original_span=original_span,
                    rows=accepted,
                    action="abstained",
                    evidence=evidence,
                    reason=partition_reason,
                    owner=owner,
                )
            )
            continue
        recoveries = [(row, span) for row, span in ordered if row is not owner]
        recovery_labels = [
            canonical_author_label(row.statement.display_number)
            for row, _ in recoveries
        ]
        other_llm_overlap = any(
            other is not llm
            and other.span is not None
            and spans_overlap(original_span, other.span)
            for other in llm_rows
        )
        auxiliary_payload_is_ambiguous = bool(
            llm.payload.proof or llm.payload.equations or llm.payload.references
        )
        if (
            any(label is None or label == llm_label for label in recovery_labels)
            or other_llm_overlap
            or auxiliary_payload_is_ambiguous
        ):
            decisions.append(
                _decision(
                    llm=llm,
                    original_span=original_span,
                    rows=accepted,
                    action="abstained",
                    evidence=evidence,
                    reason=(
                        "ambiguous_auxiliary_payload"
                        if auxiliary_payload_is_ambiguous
                        else "overlapping_llm_geometry"
                        if other_llm_overlap
                        else "noncanonical_recovered_label"
                    ),
                    owner=owner,
                )
            )
            continue
        owner_link = _require_link_decision(owner, phase="merged-row owner recovery")
        owner_link_conflict = (
            owner_link.outcome == "linked" and owner_link.llm_stable_id != llm.stable_id
        )
        if (
            owner_link_conflict
            or any(
                _require_link_decision(row, phase="merged-row recovery").outcome
                == "linked"
                for row, _ in recoveries
            )
            or (llm.tex_index is not None and llm.tex_index != owner.position)
        ):
            decisions.append(
                _decision(
                    llm=llm,
                    original_span=original_span,
                    rows=accepted,
                    action="abstained",
                    evidence=evidence,
                    reason="existing_link_conflict",
                    owner=owner,
                )
            )
            continue
        _apply_split(
            llm=llm,
            owner=owner,
            recoveries=recoveries,
            owner_span=owner_span,
            markdown_text=markdown_text,
            location_index=location_index,
        )
        decisions.append(
            _decision(
                llm=llm,
                original_span=original_span,
                rows=accepted,
                action="split_recovered",
                evidence=evidence,
                reason="unique_ordered_partition",
                owner=owner,
            )
        )
    return tuple(decisions)


__all__ = ["recover_merged_llm_rows"]
