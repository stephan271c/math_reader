"""Conservative statement recovery backed by exact TeX references."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal

from doc_processing.extraction.statement_location import (
    CanonicalStatementLocation,
    LocatedSpan,
)
from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical,
    normalize_type,
)
from doc_processing.matching.command_evidence import classify_command_evidence
from doc_processing.matching.content import (
    ContentGateThresholds,
    ContentMatchScores,
    PreparedStatementContent,
    score_content,
)
from doc_processing.statement_span_validation import classify_statement_span_offsets
from doc_processing.text_spans import TextSpan, spans_overlap
from doc_processing.tex_source.contracts import TexExtractionResult
from doc_processing.tex_source.rendered_text import RenderedTexMatchingProjection

from ._recovery_support import _monotone_statement_bounds, _template_source
from ._state import (
    _LlmRow,
    _ProofLocationEvidence,
    _RecoveryEvidence,
    _TexRow,
)
from .contracts import (
    ReferenceRecoveryDecision,
    ReconciliationPolicy,
    ReconciledStatementPayload,
)
from .intervals import SpanIndex, conflicting_span_indices
from .location import OcrLocationIndex, structured_location_candidates
from .statement_linker import StatementLinkDecision


_REFERENCE_RECOVERY_LOCATION_GATE = ContentGateThresholds(6, 0.15, 0.75, 0.45)
_REFERENCE_TYPE_REPAIR_GATE = ContentGateThresholds(6, 0.95, 0.95, 0.92)
_REFERENCE_ALIAS_GENERAL_GATE = ContentGateThresholds(6, 0.97, 0.50, 0.60)
_REFERENCE_ALIAS_CONTAINMENT_GATE = ContentGateThresholds(6, 0.99, 0.25, 0.45)
_REFERENCE_ALIAS_TRUNCATED_GATE = ContentGateThresholds(6, 0.30, 0.97, 0.45)
_REFERENCE_RECOVERY_MIN_MARGIN = 0.10


@dataclass(frozen=True, slots=True)
class _ReferenceSupport:
    mention_ids: tuple[str, ...]
    source_tex_indices: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _PendingReferenceRecovery:
    target_tex_index: int
    action: Literal["aliased", "admitted", "type_corrected", "abstained"]
    support: _ReferenceSupport
    reason: str
    llm_index: int | None = None
    original_type: str | None = None
    final_type: str | None = None


def _reference_backed_target_support(
    tex_result: TexExtractionResult,
    tex_rows: Sequence[_TexRow],
    *,
    represented_tex_indices: set[int],
    accepted_proof_owners: Mapping[str, int],
) -> dict[int, _ReferenceSupport]:
    """Collect exact TeX reference edges whose source is already represented."""

    statement_index_by_id = {row.statement.tex_id: row.position for row in tex_rows}
    target_by_id = {target.target_id: target for target in tex_result.reference_targets}
    mention_ids: dict[int, set[str]] = defaultdict(set)
    source_indices: dict[int, set[int]] = defaultdict(set)
    for mention in sorted(
        tex_result.reference_mentions, key=lambda item: item.mention_id
    ):
        if mention.resolution_status != "linked" or len(mention.target_ids) != 1:
            continue
        if mention.owner_kind == "statement":
            source_index = statement_index_by_id.get(mention.owner_id)
        elif mention.owner_kind == "proof":
            source_index = accepted_proof_owners.get(mention.owner_id)
        else:
            continue
        if (
            source_index is None
            or source_index not in represented_tex_indices
            or _template_source(tex_rows[source_index].statement)
        ):
            continue
        target = target_by_id.get(mention.target_ids[0])
        if (
            target is None
            or target.target_kind != "statement"
            or target.statement_id is None
        ):
            continue
        target_index = statement_index_by_id.get(target.statement_id)
        if (
            target_index is None
            or target_index == source_index
            or _template_source(tex_rows[target_index].statement)
        ):
            continue
        mention_ids[target_index].add(mention.mention_id)
        source_indices[target_index].add(source_index)
    return {
        target_index: _ReferenceSupport(
            mention_ids=tuple(sorted(mention_ids[target_index])),
            source_tex_indices=tuple(sorted(source_indices[target_index])),
        )
        for target_index in sorted(mention_ids)
    }


def _accepted_reference_proof_owners(
    *,
    tex_result: TexExtractionResult,
    tex_rows: Sequence[_TexRow],
    llm_rows: Sequence[_LlmRow],
    proof_locations: Mapping[str, _ProofLocationEvidence],
    policy: ReconciliationPolicy,
    matching_projection: RenderedTexMatchingProjection,
) -> dict[str, int]:
    """Identify proof owners that already meet attachment or completeness gates."""

    statement_spans = SpanIndex.build(
        [(row.span, row.position) for row in llm_rows if row.span is not None]
        + [
            (row.recovery_span, len(llm_rows) + row.position)
            for row in tex_rows
            if row.recovery_span is not None
        ]
    )
    accepted: dict[str, int] = {}
    occupied_owners: set[int] = set()
    for proof in sorted(
        tex_result.proof_candidates, key=lambda item: item.source_order
    ):
        evidence = proof_locations[proof.proof_id]
        owner_index = evidence.owner_tex_index
        if owner_index is None or owner_index in occupied_owners:
            continue
        owner = tex_rows[owner_index]
        llm_index = owner.decision.llm_index
        existing_proof = (
            llm_rows[llm_index].payload.proof if llm_index is not None else None
        )
        proof_content = PreparedStatementContent.from_text(
            matching_projection.proof_text(proof)
        )
        if existing_proof and existing_proof.strip():
            if policy.proof_gate.accepts(
                score_content(
                    proof_content,
                    PreparedStatementContent.from_text(existing_proof),
                )
            ):
                accepted[proof.proof_id] = owner_index
                occupied_owners.add(owner_index)
            continue
        location = evidence.location
        owner_span = (
            owner.canonical_location.span
            if owner.canonical_location is not None
            else owner.recovery_span
        )
        if location is None or location.accepted is None or owner_span is None:
            continue
        candidate = location.accepted.candidate
        proof_span = TextSpan(candidate.start, candidate.end)
        if proof_span.start < owner_span.end or statement_spans.overlaps(proof_span):
            continue
        accepted[proof.proof_id] = owner_index
        occupied_owners.add(owner_index)
    return accepted


def _labels_are_compatible(tex: _TexRow, llm: _LlmRow) -> bool:
    tex_label = normalize_label_canonical(tex.statement.display_number)
    llm_label = normalize_label_canonical(llm.payload.author_label)
    return tex_label is None or llm_label is None or tex_label == llm_label


def _llm_is_monotone_alias_candidate(
    tex_rows: Sequence[_TexRow],
    tex_index: int,
    llm_index: int,
) -> bool:
    previous = next(
        (
            row.decision.llm_index
            for row in reversed(tex_rows[:tex_index])
            if row.decision.llm_index is not None
        ),
        None,
    )
    following = next(
        (
            row.decision.llm_index
            for row in tex_rows[tex_index + 1 :]
            if row.decision.llm_index is not None
        ),
        None,
    )
    return (previous is None or previous < llm_index) and (
        following is None or llm_index < following
    )


def _reference_alias_scores(
    tex: _TexRow,
    llm_rows: Sequence[_LlmRow],
    *,
    include_claimed: bool,
    claimed_aliases: set[int],
    require_same_type: bool,
) -> list[tuple[float, ContentMatchScores, _LlmRow]]:
    candidates: list[tuple[float, ContentMatchScores, _LlmRow]] = []
    tex_type = normalize_type(tex.statement.canonical_type)
    raw_tex = PreparedStatementContent.from_text(tex.statement.raw_tex)
    for llm in llm_rows:
        if (
            (not include_claimed and llm.tex_index is not None)
            or llm.position in claimed_aliases
            or (require_same_type and llm.canonical_type != tex_type)
            or not _labels_are_compatible(tex, llm)
        ):
            continue
        scores = score_content(tex.normalized, llm.normalized)
        commands = classify_command_evidence(
            tex.normalized,
            llm.normalized,
            raw_source=raw_tex,
        )
        if commands.category == "explicit_semantic_operator_conflict":
            continue
        composite = (
            scores.multiset_recall
            + scores.multiset_precision
            + scores.ordered_similarity
        ) / 3
        candidates.append((composite, scores, llm))
    return sorted(
        candidates,
        key=lambda item: (
            -item[0],
            -item[1].multiset_recall,
            -item[1].multiset_precision,
            item[2].position,
        ),
    )


def _reference_alias_candidates(
    tex: _TexRow,
    tex_rows: Sequence[_TexRow],
    llm_rows: Sequence[_LlmRow],
    *,
    include_claimed: bool,
    claimed_aliases: set[int],
    require_same_type: bool,
) -> list[tuple[float, ContentMatchScores, _LlmRow]]:
    candidates = _reference_alias_scores(
        tex,
        llm_rows,
        include_claimed=include_claimed,
        claimed_aliases=claimed_aliases,
        require_same_type=require_same_type,
    )
    return [
        candidate
        for candidate in candidates
        if _llm_is_monotone_alias_candidate(
            tex_rows, tex.position, candidate[2].position
        )
    ]


def _plan_reference_alias(
    tex: _TexRow,
    tex_rows: Sequence[_TexRow],
    llm_rows: Sequence[_LlmRow],
    *,
    claimed_aliases: set[int],
) -> tuple[_LlmRow, ContentMatchScores, Literal["superset", "truncated"]] | None:
    candidates = _reference_alias_candidates(
        tex,
        tex_rows,
        llm_rows,
        include_claimed=False,
        claimed_aliases=claimed_aliases,
        require_same_type=True,
    )
    if not candidates:
        return None
    best = candidates[0]
    margin = best[0] - candidates[1][0] if len(candidates) > 1 else 1.0
    if margin < _REFERENCE_RECOVERY_MIN_MARGIN:
        return None
    scores = best[1]
    if _REFERENCE_ALIAS_GENERAL_GATE.accepts(
        scores
    ) or _REFERENCE_ALIAS_CONTAINMENT_GATE.accepts(scores):
        return best[2], scores, "superset"
    if (
        tex.display_text is not None
        and tex.display_status in {"rendered", "best_effort"}
        and _REFERENCE_ALIAS_TRUNCATED_GATE.accepts(scores)
    ):
        return best[2], scores, "truncated"
    return None


def _reference_alias_location(
    tex: _TexRow,
    llm: _LlmRow,
    *,
    llm_rows: Sequence[_LlmRow],
    markdown_text: str,
    proof_spans: Sequence[TextSpan],
) -> CanonicalStatementLocation | None:
    if llm.location is not None:
        return llm.location
    evidence = tex.accepted_recovery_evidence or tex.approximate_recovery_evidence
    if evidence is None:
        return None
    if any(
        other.position != llm.position
        and other.span is not None
        and spans_overlap(evidence.span, other.span)
        for other in llm_rows
    ) or any(spans_overlap(evidence.span, proof_span) for proof_span in proof_spans):
        return None
    return CanonicalStatementLocation.admit(
        location=LocatedSpan(
            source_span=None,
            document_span=(evidence.span.start, evidence.span.end),
            location_method="exact_raw",
            start_evidence="raw_exact",
            end_evidence="raw_exact",
            anomalies=("approximate_tex_ocr_geometry", "reference_backed_alias"),
        ),
        validation=classify_statement_span_offsets(
            document_markdown=markdown_text,
            statement_text=markdown_text[evidence.span.start : evidence.span.end],
            start=evidence.span.start,
            end=evidence.span.end,
        ),
    )


def _possible_existing_llm_duplicate(
    tex: _TexRow,
    tex_rows: Sequence[_TexRow],
    llm_rows: Sequence[_LlmRow],
) -> bool:
    candidates = _reference_alias_candidates(
        tex,
        tex_rows,
        llm_rows,
        include_claimed=True,
        claimed_aliases=set(),
        require_same_type=False,
    )
    if not candidates:
        return False
    scores = candidates[0][1]
    return (
        scores.overlap_count >= 6
        and scores.multiset_recall >= 0.80
        and scores.multiset_precision >= 0.25
        and scores.ordered_similarity >= 0.40
    )


def _strict_reference_recovery_evidence(
    row: _TexRow,
    *,
    tex_rows: Sequence[_TexRow],
    markdown_text: str,
    location_index: OcrLocationIndex,
) -> _RecoveryEvidence | None:
    if row.display_text is None or row.display_status not in {
        "rendered",
        "best_effort",
    }:
        return None
    search_start, search_end, _ = _monotone_statement_bounds(
        tex_rows, row.position, len(markdown_text)
    )
    display_number = normalize_label_canonical(row.statement.display_number)
    if display_number is None:
        return None
    candidates = [
        candidate
        for candidate in structured_location_candidates(
            markdown_text,
            start=search_start,
            end=search_end,
            kind="statement",
            canonical_type=row.statement.canonical_type,
            display_number=row.statement.display_number,
            location_index=location_index,
        )
        if normalize_type(candidate.heading_type)
        == normalize_type(row.statement.canonical_type)
        and normalize_label_canonical(candidate.heading_label) == display_number
    ]
    scored = sorted(
        (
            (
                score_content(
                    row.normalized,
                    PreparedStatementContent.from_text(
                        markdown_text[candidate.start : candidate.end]
                    ),
                ),
                candidate,
            )
            for candidate in candidates
        ),
        key=lambda item: (-item[0].ordered_similarity, item[1].start, item[1].end),
    )
    if not scored:
        return None
    best_scores, candidate = scored[0]
    runner_up_scores = scored[1][0] if len(scored) > 1 else None
    margin = (
        best_scores.ordered_similarity - runner_up_scores.ordered_similarity
        if runner_up_scores is not None
        else 1.0
    )
    if (
        not _REFERENCE_RECOVERY_LOCATION_GATE.accepts(best_scores)
        or margin < _REFERENCE_RECOVERY_MIN_MARGIN
    ):
        return None
    return _RecoveryEvidence(
        span=TextSpan(candidate.start, candidate.end),
        method=candidate.method,
        scores=best_scores,
        runner_up_score=(
            runner_up_scores.ordered_similarity
            if runner_up_scores is not None
            else None
        ),
        heading_label=candidate.heading_label,
        heading_kind="statement",
        approximate=True,
    )


def _plan_reference_backed_recoveries(
    *,
    tex_result: TexExtractionResult,
    tex_rows: list[_TexRow],
    llm_rows: list[_LlmRow],
    markdown_text: str,
    proof_spans: Sequence[TextSpan],
    policy: ReconciliationPolicy,
    location_index: OcrLocationIndex,
    accepted_proof_owners: Mapping[str, int],
) -> list[_PendingReferenceRecovery]:
    """Recover referenced identities, requiring geometry only for new rows."""

    if not policy.reference_backed_recovery_enabled:
        return []
    represented_tex_indices = {
        row.position
        for row in tex_rows
        if row.decision.llm_index is not None
        or (policy.automatic_recovery_enabled and row.recovery_span is not None)
    }
    support_by_target = _reference_backed_target_support(
        tex_result,
        tex_rows,
        represented_tex_indices=represented_tex_indices,
        accepted_proof_owners=accepted_proof_owners,
    )
    pending: list[_PendingReferenceRecovery] = []
    claimed_aliases: set[int] = set()
    admission_candidates: dict[int, _RecoveryEvidence] = {}
    occupied_spans = [row.span for row in llm_rows if row.span is not None] + [
        row.recovery_span for row in tex_rows if row.recovery_span is not None
    ]
    occupied_index = SpanIndex.build(
        (span, index) for index, span in enumerate(occupied_spans)
    )

    for target_index, support in support_by_target.items():
        row = tex_rows[target_index]
        if row.decision.llm_index is not None or row.recovery_span is not None:
            continue
        alias = _plan_reference_alias(
            row,
            tex_rows,
            llm_rows,
            claimed_aliases=claimed_aliases,
        )
        if alias is not None:
            llm, scores, alias_kind = alias
            canonical_location = _reference_alias_location(
                row,
                llm,
                llm_rows=llm_rows,
                markdown_text=markdown_text,
                proof_spans=proof_spans,
            )
            claimed_aliases.add(llm.position)
            commands = classify_command_evidence(
                row.normalized,
                llm.normalized,
                raw_source=PreparedStatementContent.from_text(row.statement.raw_tex),
            )
            row.link_decision = StatementLinkDecision(
                tex_id=row.statement.tex_id,
                outcome="linked",
                llm_stable_id=llm.stable_id,
                exact_safe=(
                    row.normalized.exact_key is not None
                    and row.normalized.exact_key == llm.normalized.exact_key
                ),
                scores=scores,
                tie_break_id=f"{row.statement.tex_id}|{llm.stable_id}",
                command_evidence=commands,
                reason=None,
            )
            llm.tex_index = row.position
            row.canonical_location = canonical_location
            row.decision = replace(
                row.decision,
                decision="reference_alias",
                llm_index=llm.position,
                method="reference_recovery:alias",
                scores=scores,
                score=scores.ordered_similarity,
                runner_up_score=None,
                reason=None,
            )
            pending.append(
                _PendingReferenceRecovery(
                    target_tex_index=target_index,
                    action="aliased",
                    support=support,
                    llm_index=llm.position,
                    reason=(
                        "resolved incoming reference identified an unclaimed, "
                        "monotone LLM statement with exact type and strong unique "
                        f"{alias_kind} body identity"
                        + (
                            "; reconciliation retained its usable OCR geometry"
                            if canonical_location is not None
                            else "; downstream region enrichment will locate geometry"
                        )
                    ),
                )
            )
            continue
        if _possible_existing_llm_duplicate(row, tex_rows, llm_rows):
            pending.append(
                _PendingReferenceRecovery(
                    target_tex_index=target_index,
                    action="abstained",
                    support=support,
                    reason="possible existing LLM duplicate did not satisfy the strict alias gate",
                )
            )
            continue
        if not policy.automatic_recovery_enabled:
            pending.append(
                _PendingReferenceRecovery(
                    target_tex_index=target_index,
                    action="abstained",
                    support=support,
                    reason="automatic statement admission is disabled",
                )
            )
            continue
        evidence = _strict_reference_recovery_evidence(
            row,
            tex_rows=tex_rows,
            markdown_text=markdown_text,
            location_index=location_index,
        )
        if evidence is None:
            pending.append(
                _PendingReferenceRecovery(
                    target_tex_index=target_index,
                    action="abstained",
                    support=support,
                    reason="target lacked exact numbered-heading geometry for conservative admission",
                )
            )
            continue
        if occupied_index.overlaps(evidence.span) or any(
            spans_overlap(evidence.span, proof_span) for proof_span in proof_spans
        ):
            pending.append(
                _PendingReferenceRecovery(
                    target_tex_index=target_index,
                    action="abstained",
                    support=support,
                    reason="candidate overlaps an existing statement or proof; duplicate admission forbidden",
                )
            )
            continue
        admission_candidates[target_index] = evidence

    conflicting = conflicting_span_indices(
        {index: evidence.span for index, evidence in admission_candidates.items()}
    )
    llm_span_index = SpanIndex.build(
        (row.span, row.position) for row in llm_rows if row.span is not None
    )
    for target_index, evidence in admission_candidates.items():
        support = support_by_target[target_index]
        row = tex_rows[target_index]
        if target_index in conflicting:
            pending.append(
                _PendingReferenceRecovery(
                    target_tex_index=target_index,
                    action="abstained",
                    support=support,
                    reason="reference-backed candidates overlap each other; all claimants abstained",
                )
            )
            continue
        slot, reason = llm_span_index.insertion_slot(
            evidence.span, row_count=len(llm_rows)
        )
        if slot is None:
            pending.append(
                _PendingReferenceRecovery(
                    target_tex_index=target_index,
                    action="abstained",
                    support=support,
                    reason=reason
                    or "canonical spans do not prove a unique insertion point",
                )
            )
            continue
        row.recovery_span = evidence.span
        row.recovery_uses_tex = True
        row.insertion_slot = slot
        row.canonical_location = CanonicalStatementLocation.admit(
            location=LocatedSpan(
                source_span=None,
                document_span=(evidence.span.start, evidence.span.end),
                location_method="exact_raw",
                start_evidence="raw_exact",
                end_evidence="raw_exact",
                anomalies=(
                    "approximate_tex_ocr_geometry",
                    "reference_backed_recovery",
                ),
            ),
            validation=classify_statement_span_offsets(
                document_markdown=markdown_text,
                statement_text=markdown_text[evidence.span.start : evidence.span.end],
                start=evidence.span.start,
                end=evidence.span.end,
            ),
        )
        row.decision = replace(
            row.decision,
            decision="recovered",
            method="reference_recovery:heading",
            scores=evidence.scores,
            score=evidence.scores.ordered_similarity,
            runner_up_score=evidence.runner_up_score,
            markdown_start_offset=evidence.span.start,
            markdown_end_offset=evidence.span.end,
            reason=None,
        )
        pending.append(
            _PendingReferenceRecovery(
                target_tex_index=target_index,
                action="admitted",
                support=support,
                reason="resolved incoming reference plus exact numbered-heading geometry admitted the target",
            )
        )
    return sorted(pending, key=lambda item: item.target_tex_index)


def plan_reference_recoveries(
    *,
    tex_result: TexExtractionResult,
    tex_rows: list[_TexRow],
    llm_rows: list[_LlmRow],
    markdown_text: str,
    proof_spans: Sequence[TextSpan],
    proof_locations: Mapping[str, _ProofLocationEvidence],
    policy: ReconciliationPolicy,
    location_index: OcrLocationIndex,
    matching_projection: RenderedTexMatchingProjection,
) -> list[_PendingReferenceRecovery]:
    """Plan reference aliases and admissions before body repair and union."""

    accepted_proof_owners = _accepted_reference_proof_owners(
        tex_result=tex_result,
        tex_rows=tex_rows,
        llm_rows=llm_rows,
        proof_locations=proof_locations,
        policy=policy,
        matching_projection=matching_projection,
    )
    return _plan_reference_backed_recoveries(
        tex_result=tex_result,
        tex_rows=tex_rows,
        llm_rows=llm_rows,
        markdown_text=markdown_text,
        proof_spans=proof_spans,
        policy=policy,
        location_index=location_index,
        accepted_proof_owners=accepted_proof_owners,
    )


def _apply_reference_type_corrections(
    *,
    tex_result: TexExtractionResult,
    tex_rows: Sequence[_TexRow],
    llm_rows: Sequence[_LlmRow],
    statements: list[ReconciledStatementPayload],
    mapping: Mapping[int, int],
    pending: list[_PendingReferenceRecovery],
    accepted_proof_owners: Mapping[str, int],
) -> None:
    """Correct a linked LLM type only under exact label and near-identity evidence."""

    decided_targets = {row.target_tex_index for row in pending}
    for target_index, support in _reference_backed_target_support(
        tex_result,
        tex_rows,
        represented_tex_indices=set(mapping),
        accepted_proof_owners=accepted_proof_owners,
    ).items():
        if target_index in decided_targets:
            continue
        tex = tex_rows[target_index]
        link = tex.link_decision
        llm_index = tex.decision.llm_index
        if (
            link is None
            or link.outcome != "linked"
            or link.scores is None
            or llm_index is None
            or mapping.get(target_index) is None
        ):
            continue
        llm = llm_rows[llm_index]
        tex_label = normalize_label_canonical(tex.statement.display_number)
        llm_label = normalize_label_canonical(llm.payload.author_label)
        if tex_label is None or tex_label != llm_label:
            continue
        tex_type = normalize_type(tex.statement.canonical_type)
        llm_type = normalize_type(llm.payload.type)
        if tex_type is None or llm_type is None or tex_type == llm_type:
            continue
        if not _REFERENCE_TYPE_REPAIR_GATE.accepts(link.scores):
            continue
        if (
            link.command_evidence is None
            or link.command_evidence.category == "explicit_semantic_operator_conflict"
        ):
            continue
        final_index = mapping[target_index]
        original_type = statements[final_index]["type"]
        final_type = tex.statement.canonical_type.title()
        if original_type == final_type:
            continue
        statements[final_index]["type"] = final_type
        pending.append(
            _PendingReferenceRecovery(
                target_tex_index=target_index,
                action="type_corrected",
                support=support,
                llm_index=llm_index,
                original_type=original_type,
                final_type=final_type,
                reason=(
                    "resolved incoming reference confirmed exact numbering and "
                    "near-identical linked content with a different statement type"
                ),
            )
        )


def _finalize_reference_recovery_decisions(
    *,
    pending: Sequence[_PendingReferenceRecovery],
    tex_rows: Sequence[_TexRow],
    mapping: Mapping[int, int],
) -> tuple[ReferenceRecoveryDecision, ...]:
    decisions: list[ReferenceRecoveryDecision] = []
    for row in sorted(pending, key=lambda item: item.target_tex_index):
        decisions.append(
            ReferenceRecoveryDecision(
                target_tex_index=row.target_tex_index,
                target_tex_id=tex_rows[row.target_tex_index].statement.tex_id,
                action=row.action,
                supporting_mention_ids=row.support.mention_ids,
                source_tex_indices=row.support.source_tex_indices,
                reason=row.reason,
                final_index=(
                    mapping.get(row.target_tex_index)
                    if row.action != "abstained"
                    else None
                ),
                llm_index=row.llm_index,
                original_type=row.original_type,
                final_type=row.final_type,
            )
        )
    return tuple(decisions)
