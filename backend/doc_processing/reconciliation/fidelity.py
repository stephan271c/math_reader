"""Conservative fidelity classification and whole-body repair planning."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from doc_processing.extraction.parts import FlattenedStatement
from doc_processing.extraction.statement_location import (
    CanonicalStatementLocation,
    LocatedSpan,
)
from doc_processing.matching.content import (
    ContentMatchScores,
    PreparedStatementContent,
    score_content,
)
from doc_processing.statement_span_validation import classify_statement_span_offsets
from doc_processing.text_spans import TextSpan, spans_overlap
from doc_processing.tex_source.contracts import (
    TexStatement,
    TexStatementDisplayProjection,
)
from doc_processing.tex_source.display_projection import TEX_DISPLAY_PROJECTOR_VERSION

from .contracts import (
    FidelityAction,
    FidelityOutcome,
    ReconciliationPolicy,
    StatementFidelityDecision,
    StatementTextOrigin,
)
from .location import OcrLocationIndex, locate_ocr_content
from .scoring import has_conflicting_command_evidence


@dataclass(frozen=True, slots=True)
class FidelityProposal:
    """One matched identity's decision and optional atomic replacement."""

    decision: StatementFidelityDecision
    replacement_text: str | None = None
    canonical_location: CanonicalStatementLocation | None = None


def _ordered_subsequence(
    shorter: tuple[str, ...],
    longer: tuple[str, ...],
) -> bool:
    if not shorter:
        return False
    cursor = iter(longer)
    return all(any(candidate == token for candidate in cursor) for token in shorter)


def _missing_tokens(
    complete: tuple[str, ...],
    partial: tuple[str, ...],
) -> Counter[str]:
    return Counter(complete) - Counter(partial)


def _missing_token_segments(
    complete: tuple[str, ...],
    partial: tuple[str, ...],
) -> tuple[tuple[str, ...], ...]:
    """Return ordered gaps after the caller has proven subsequence containment."""

    segments: list[tuple[str, ...]] = []
    complete_index = 0
    gap_start = 0
    for token in partial:
        while complete[complete_index] != token:
            complete_index += 1
        if gap_start < complete_index:
            segments.append(complete[gap_start:complete_index])
        complete_index += 1
        gap_start = complete_index
    if gap_start < len(complete):
        segments.append(complete[gap_start:])
    return tuple(segment for segment in segments if segment)


def _contains_counter(text: str | None, required: Counter[str]) -> bool:
    if not text or not required:
        return False
    available = Counter(PreparedStatementContent.from_text(text).tokens)
    return not (required - available)


def _contains_meaningful_missing_segment(
    text: str | None,
    segments: tuple[tuple[str, ...], ...],
) -> bool:
    if not text:
        return False
    tokens = PreparedStatementContent.from_text(text).tokens
    for segment in segments:
        if len(segment) < 3:
            continue
        phrase_length = min(4, len(segment))
        phrases = {
            segment[start : start + phrase_length]
            for start in range(len(segment) - phrase_length + 1)
        }
        if any(
            tokens[start : start + phrase_length] in phrases
            for start in range(len(tokens) - phrase_length + 1)
        ):
            return True
    return False


def _related_field_contains_missing_content(
    llm: FlattenedStatement,
    required: Counter[str],
    segments: tuple[tuple[str, ...], ...],
) -> bool:
    if _contains_counter(llm.proof, required) or _contains_meaningful_missing_segment(
        llm.proof,
        segments,
    ):
        return True
    equations = "\n".join(llm.equations)
    return _contains_counter(
        equations,
        required,
    ) or _contains_meaningful_missing_segment(equations, segments)


def _other_record_contains_missing_content(
    other_record_texts: Sequence[str],
    required: Counter[str],
    segments: tuple[tuple[str, ...], ...],
) -> bool:
    return any(
        _contains_counter(text, required)
        or _contains_meaningful_missing_segment(text, segments)
        for text in other_record_texts
    )


def _runner_up_is_complete(
    scores: ContentMatchScores | None,
    policy: ReconciliationPolicy,
) -> bool:
    return scores is not None and policy.statement_location_gate.accepts(scores)


def _specialized_ocr_markup(text: str) -> bool:
    lowered = text.casefold()
    return any(token in lowered for token in ("<table", "<img", "!["))


def _decision(
    *,
    tex_index: int,
    statement: TexStatement,
    llm: FlattenedStatement,
    outcome: FidelityOutcome,
    action: FidelityAction,
    origin: StatementTextOrigin,
    reason_codes: tuple[str, ...],
    tex_llm_scores: ContentMatchScores,
    source_tree_hash: str,
    final_text: str,
    tex_ocr_scores: ContentMatchScores | None = None,
    visible_span: TextSpan | None = None,
    renderer_used: bool = False,
) -> StatementFidelityDecision:
    changed = final_text != llm.statement
    return StatementFidelityDecision(
        tex_index=tex_index,
        tex_id=statement.tex_id,
        llm_index=llm.index,
        final_index=None,
        outcome=outcome,
        action=action,
        final_text_origin=origin,
        reason_codes=reason_codes,
        tex_llm_scores=tex_llm_scores,
        tex_source_tree_hash=source_tree_hash,
        renderer_version=(TEX_DISPLAY_PROJECTOR_VERSION if renderer_used else None),
        tex_ocr_scores=tex_ocr_scores,
        visible_ocr_start_offset=visible_span.start if visible_span else None,
        visible_ocr_end_offset=visible_span.end if visible_span else None,
        original_statement_text=llm.statement if changed else None,
    )


def plan_statement_fidelity(
    *,
    tex_index: int,
    statement: TexStatement,
    identity_text: str,
    projection: TexStatementDisplayProjection | None,
    llm: FlattenedStatement,
    llm_location: CanonicalStatementLocation | None,
    other_llm_spans: Sequence[TextSpan],
    other_record_texts: Sequence[str],
    markdown_text: str,
    search_start: int,
    search_end: int,
    source_tree_hash: str,
    source_trusted: bool,
    repair_enabled: bool,
    policy: ReconciliationPolicy,
    location_index: OcrLocationIndex,
) -> FidelityProposal:
    """Classify fidelity, replacing only from complete and attributable sources."""

    llm_normalized = PreparedStatementContent.from_text(llm.statement)
    identity_normalized = PreparedStatementContent.from_text(identity_text)
    identity_scores = score_content(identity_normalized, llm_normalized)
    current_span = llm_location.span if llm_location is not None else None

    if projection is None:
        decision = _decision(
            tex_index=tex_index,
            statement=statement,
            llm=llm,
            outcome="not_evaluable",
            action="abstain",
            origin="llm",
            reason_codes=("display_projection_unavailable",),
            tex_llm_scores=identity_scores,
            source_tree_hash=source_tree_hash,
            final_text=llm.statement,
        )
        return FidelityProposal(decision)
    if projection.status != "rendered" or projection.markdown is None:
        codes = tuple(
            f"display_projection:{diagnostic.code}"
            for diagnostic in projection.diagnostics
        ) or ("display_projection_abstained",)
        decision = _decision(
            tex_index=tex_index,
            statement=statement,
            llm=llm,
            outcome="not_evaluable",
            action="abstain",
            origin="llm",
            reason_codes=codes,
            tex_llm_scores=identity_scores,
            source_tree_hash=source_tree_hash,
            final_text=llm.statement,
            renderer_used=True,
        )
        return FidelityProposal(decision)

    display_text = projection.markdown
    tex_normalized = PreparedStatementContent.from_text(display_text)
    tex_llm_scores = score_content(tex_normalized, llm_normalized)
    if (
        tex_normalized.tokens == llm_normalized.tokens
        and not has_conflicting_command_evidence(tex_normalized, llm_normalized)
    ):
        decision = _decision(
            tex_index=tex_index,
            statement=statement,
            llm=llm,
            outcome="equivalent",
            action="keep_llm",
            origin="llm",
            reason_codes=("normalized_content_equivalent",),
            tex_llm_scores=tex_llm_scores,
            source_tree_hash=source_tree_hash,
            final_text=llm.statement,
            visible_span=current_span,
            renderer_used=True,
        )
        return FidelityProposal(decision)

    is_strict_containment = (
        len(tex_normalized.tokens) > len(llm_normalized.tokens)
        and _ordered_subsequence(llm_normalized.tokens, tex_normalized.tokens)
        and not has_conflicting_command_evidence(tex_normalized, llm_normalized)
    )
    if not is_strict_containment:
        decision = _decision(
            tex_index=tex_index,
            statement=statement,
            llm=llm,
            outcome="local_content_conflict",
            action="abstain",
            origin="llm",
            reason_codes=("llm_is_not_an_ordered_subset_of_tex",),
            tex_llm_scores=tex_llm_scores,
            source_tree_hash=source_tree_hash,
            final_text=llm.statement,
            visible_span=current_span,
            renderer_used=True,
        )
        return FidelityProposal(decision)

    missing = _missing_tokens(tex_normalized.tokens, llm_normalized.tokens)
    missing_segments = _missing_token_segments(
        tex_normalized.tokens,
        llm_normalized.tokens,
    )
    if _related_field_contains_missing_content(llm, missing, missing_segments):
        decision = _decision(
            tex_index=tex_index,
            statement=statement,
            llm=llm,
            outcome="local_content_conflict",
            action="abstain",
            origin="llm",
            reason_codes=("missing_content_is_in_llm_related_field",),
            tex_llm_scores=tex_llm_scores,
            source_tree_hash=source_tree_hash,
            final_text=llm.statement,
            visible_span=current_span,
            renderer_used=True,
        )
        return FidelityProposal(decision)
    if _other_record_contains_missing_content(
        other_record_texts,
        missing,
        missing_segments,
    ):
        decision = _decision(
            tex_index=tex_index,
            statement=statement,
            llm=llm,
            outcome="local_content_conflict",
            action="abstain",
            origin="llm",
            reason_codes=("missing_content_is_in_separate_llm_record",),
            tex_llm_scores=tex_llm_scores,
            source_tree_hash=source_tree_hash,
            final_text=llm.statement,
            visible_span=current_span,
            renderer_used=True,
        )
        return FidelityProposal(decision)

    location = locate_ocr_content(
        markdown_text,
        display_text,
        start=search_start,
        end=search_end,
        kind="statement",
        canonical_type=statement.canonical_type,
        display_number=statement.display_number,
        policy=policy,
        location_index=location_index,
    )
    tex_fallback_reasons: list[str] | None = None
    tex_fallback_scores: ContentMatchScores | None = None
    tex_fallback_span = current_span
    if location.accepted is not None:
        candidate = location.accepted.candidate
        candidate_span = TextSpan(candidate.start, candidate.end)
        candidate_text = markdown_text[candidate_span.start : candidate_span.end]
        candidate_normalized = PreparedStatementContent.from_text(candidate_text)
        candidate_contains_llm = (
            candidate_span.start <= current_span.start
            and candidate_span.end >= current_span.end
            if current_span is not None
            else _ordered_subsequence(
                llm_normalized.tokens,
                candidate_normalized.tokens,
            )
        )
        overlaps_other = any(
            spans_overlap(span, candidate_span) for span in other_llm_spans
        )
        ambiguous = _runner_up_is_complete(
            location.runner_up.scores if location.runner_up else None,
            policy,
        )
        candidate_contains_complete_tex = _ordered_subsequence(
            tex_normalized.tokens,
            candidate_normalized.tokens,
        )
        unsafe_reason: str | None = None
        if ambiguous:
            unsafe_reason = "multiple_complete_ocr_candidates"
        elif overlaps_other:
            unsafe_reason = "ocr_candidate_overlaps_other_statement"
        elif not candidate_contains_llm:
            unsafe_reason = "ocr_candidate_does_not_contain_llm_content"
        elif not candidate_contains_complete_tex:
            unsafe_reason = "ocr_candidate_incomplete_against_tex"
        elif has_conflicting_command_evidence(tex_normalized, candidate_normalized):
            unsafe_reason = "ocr_candidate_has_conflicting_math_commands"
        elif _specialized_ocr_markup(candidate_text):
            unsafe_reason = "ocr_candidate_requires_specialized_markup_policy"
        if unsafe_reason is None:
            action = (
                "replace_from_ocr" if source_trusted and repair_enabled else "abstain"
            )
            origin = "ocr" if action == "replace_from_ocr" else "llm"
            reasons = ["unique_complete_ocr_body"]
            if not source_trusted:
                reasons.append("tex_source_not_trusted_for_repair")
            elif not repair_enabled:
                reasons.append("automatic_fidelity_repair_disabled")
            final_text = (
                candidate_text if action == "replace_from_ocr" else llm.statement
            )
            decision = _decision(
                tex_index=tex_index,
                statement=statement,
                llm=llm,
                outcome="llm_incomplete_ocr_complete",
                action=action,
                origin=origin,
                reason_codes=tuple(reasons),
                tex_llm_scores=tex_llm_scores,
                source_tree_hash=source_tree_hash,
                final_text=final_text,
                tex_ocr_scores=location.accepted.scores,
                visible_span=candidate_span,
                renderer_used=True,
            )
            return FidelityProposal(
                decision,
                replacement_text=(
                    candidate_text if action == "replace_from_ocr" else None
                ),
                canonical_location=(
                    CanonicalStatementLocation.admit(
                        location=LocatedSpan(
                            source_span=None,
                            document_span=(candidate_span.start, candidate_span.end),
                            location_method="exact_raw",
                            start_evidence="raw_exact",
                            end_evidence="raw_exact",
                        ),
                        validation=classify_statement_span_offsets(
                            document_markdown=markdown_text,
                            statement_text=candidate_text,
                            start=candidate_span.start,
                            end=candidate_span.end,
                        ),
                    )
                    if action == "replace_from_ocr"
                    else None
                ),
            )
        outcome: FidelityOutcome = "local_content_conflict"
        if unsafe_reason == "ocr_candidate_incomplete_against_tex":
            tex_fallback_reasons = [
                "complete_ocr_body_not_established",
                unsafe_reason,
            ]
            tex_fallback_scores = location.accepted.scores
            tex_fallback_span = candidate_span
        elif unsafe_reason.startswith("multiple"):
            outcome = "ambiguous"
        if tex_fallback_reasons is None:
            decision = _decision(
                tex_index=tex_index,
                statement=statement,
                llm=llm,
                outcome=outcome,
                action="abstain",
                origin="llm",
                reason_codes=(unsafe_reason,),
                tex_llm_scores=tex_llm_scores,
                source_tree_hash=source_tree_hash,
                final_text=llm.statement,
                tex_ocr_scores=location.accepted.scores,
                visible_span=current_span,
                renderer_used=True,
            )
            return FidelityProposal(decision)

    action = "replace_from_tex" if source_trusted and repair_enabled else "abstain"
    origin = "tex" if action == "replace_from_tex" else "llm"
    reasons = tex_fallback_reasons or [
        "complete_ocr_body_not_established",
        f"ocr_locator:{location.reason}",
    ]
    if tex_fallback_reasons is None and location.reason == "ambiguous_tie":
        action = "abstain"
        origin = "llm"
        reasons = ["ambiguous_ocr_body"]
        outcome = "ambiguous"
    else:
        outcome = "ocr_incomplete_tex_complete"
        if not source_trusted:
            reasons.append("tex_source_not_trusted_for_repair")
        elif not repair_enabled:
            reasons.append("automatic_fidelity_repair_disabled")
    final_text = display_text if action == "replace_from_tex" else llm.statement
    decision = _decision(
        tex_index=tex_index,
        statement=statement,
        llm=llm,
        outcome=outcome,
        action=action,
        origin=origin,
        reason_codes=tuple(reasons),
        tex_llm_scores=tex_llm_scores,
        source_tree_hash=source_tree_hash,
        final_text=final_text,
        tex_ocr_scores=(
            tex_fallback_scores
            if tex_fallback_scores is not None
            else location.best.scores
            if location.best
            else None
        ),
        visible_span=tex_fallback_span,
        renderer_used=True,
    )
    return FidelityProposal(
        decision,
        replacement_text=display_text if action == "replace_from_tex" else None,
    )


__all__ = ["FidelityProposal", "plan_statement_fidelity"]
