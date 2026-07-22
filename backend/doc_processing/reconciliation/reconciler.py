"""Build a deterministic document-ordered union of LLM and TeX statements."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from types import MappingProxyType
from typing import Any, cast

from core.digests import canonical_json_sha256, sha256_hex
from doc_processing.extraction.contracts import FlattenedStatementPayload
from doc_processing.tex_source.contracts import (
    TexExtractionResult,
    TexProofCandidate,
    TexStatement,
)

from .contracts import (
    ProofReconciliation,
    RECONCILIATION_SCHEMA_VERSION,
    ReconciliationPolicy,
    ReconciliationResult,
    ReconciliationScores,
    ReconciliationTotals,
    TexStatementReconciliation,
    VisibleLabelSource,
)
from .location import (
    OcrLocationDecision,
    OcrLocationIndex,
    build_ocr_location_index,
    locate_ocr_content,
)
from .scoring import NormalizedContent, passes_completeness_gate, score_content


@dataclass(frozen=True, slots=True)
class _DuplicateCandidate:
    tex_index: int
    llm_index: int
    scores: ReconciliationScores


@dataclass(frozen=True, slots=True)
class _LlmRow:
    payload: Mapping[str, Any]
    span: tuple[int, int] | None
    llm_index: int
    tex_index: int | None
    label_source: VisibleLabelSource | None


@dataclass(frozen=True, slots=True)
class _RecoveryEvidence:
    tex_index: int
    statement: TexStatement
    decision: OcrLocationDecision
    span: tuple[int, int]
    author_label: str | None
    label_source: VisibleLabelSource


@dataclass(frozen=True, slots=True)
class _PlannedRecovery:
    evidence: _RecoveryEvidence
    insertion_slot: int


@dataclass(frozen=True, slots=True)
class _UnionRow:
    payload: Mapping[str, Any]
    span: tuple[int, int] | None
    llm_index: int | None
    tex_index: int | None
    label_source: VisibleLabelSource | None
    is_recovery: bool = False


@dataclass(frozen=True, slots=True)
class _DuplicatePhase:
    llm_rows: tuple[_LlmRow, ...]
    assigned: Mapping[int, int]
    results: Mapping[int, TexStatementReconciliation]


@dataclass(frozen=True, slots=True)
class _AdmissionPhase:
    llm_rows: tuple[_LlmRow, ...]
    planned_recoveries: tuple[_PlannedRecovery, ...]
    results: Mapping[int, TexStatementReconciliation]


def build_reconciliation_identity(
    *,
    markdown_text: str,
    llm_statements: Sequence[Mapping[str, Any]],
    tex_result: TexExtractionResult | None,
    policy: ReconciliationPolicy,
) -> str:
    """Hash only reconciliation/downstream inputs, never the LLM provider key."""

    tex_payload: dict[str, Any] | None = None
    if tex_result is not None:
        tex_payload = {
            "schema_version": tex_result.schema_version,
            "status": tex_result.status,
            "source_tree_hash": tex_result.source_tree_hash,
            "statements": [
                {
                    "tex_id": item.tex_id,
                    "type": item.canonical_type,
                    "display_number": item.display_number,
                    "raw_tex_sha256": sha256_hex(item.raw_tex),
                    "proof_ids": item.proof_candidate_ids,
                }
                for item in tex_result.statements
            ],
            "proofs": [
                {
                    "proof_id": item.proof_id,
                    "raw_tex_sha256": sha256_hex(item.raw_tex),
                    "ownership": asdict(item.ownership),
                }
                for item in tex_result.proof_candidates
            ],
            "aux_status": tex_result.aux.status,
            "aux_labels": sorted(tex_result.aux.label_to_display_number.items()),
            "aux_bibliography": sorted(
                tex_result.aux.bibliography_key_to_marker.items()
            ),
            "aux_metadata": dict(tex_result.aux.metadata),
        }
    return canonical_json_sha256(
        {
            "schema_version": RECONCILIATION_SCHEMA_VERSION,
            "policy": asdict(policy),
            "ocr_markdown_sha256": sha256_hex(markdown_text),
            "flattened_llm_sha256": canonical_json_sha256(list(llm_statements)),
            "tex": tex_payload,
        },
        ensure_ascii=False,
    )


def _build_plan_identity(
    *,
    markdown_text: str,
    llm_statements: Sequence[Mapping[str, Any]],
    tex_result: TexExtractionResult | None,
    policy: ReconciliationPolicy,
) -> str:
    """Identify matcher decisions independently of the rollout admission switch."""

    return build_reconciliation_identity(
        markdown_text=markdown_text,
        llm_statements=llm_statements,
        tex_result=tex_result,
        policy=replace(policy, automatic_recovery_enabled=False),
    )


def _order_proximity(
    tex_index: int, tex_count: int, llm_index: int, llm_count: int
) -> float:
    tex_position = tex_index / max(1, tex_count - 1)
    llm_position = llm_index / max(1, llm_count - 1)
    return max(0.0, 1.0 - abs(tex_position - llm_position))


def _passes_duplicate(
    scores: ReconciliationScores, policy: ReconciliationPolicy
) -> bool:
    return passes_completeness_gate(
        scores,
        min_composite=policy.duplicate_min_composite,
        min_recall=policy.duplicate_min_recall,
        min_precision=policy.duplicate_min_precision,
        min_order=policy.duplicate_min_order,
        min_char=policy.duplicate_min_char,
        min_length_ratio=policy.duplicate_min_length_ratio,
        max_length_ratio=policy.duplicate_max_length_ratio,
    )


def _duplicate_candidates(
    tex_statements: Sequence[TexStatement],
    llm_statements: Sequence[Mapping[str, Any]],
    policy: ReconciliationPolicy,
) -> tuple[
    dict[int, list[_DuplicateCandidate]],
    dict[tuple[int, int], _DuplicateCandidate],
]:
    llm_content = [
        NormalizedContent.from_text(str(statement.get("statement") or ""))
        for statement in llm_statements
    ]
    by_tex: dict[int, list[_DuplicateCandidate]] = {}
    all_edges: dict[tuple[int, int], _DuplicateCandidate] = {}
    for tex_index, tex_statement in enumerate(tex_statements):
        source = NormalizedContent.from_text(tex_statement.raw_tex)
        candidates: list[_DuplicateCandidate] = []
        for llm_index, candidate_content in enumerate(llm_content):
            scores = score_content(
                source,
                candidate_content,
                order_proximity=_order_proximity(
                    tex_index,
                    len(tex_statements),
                    llm_index,
                    len(llm_statements),
                ),
            )
            candidate = _DuplicateCandidate(tex_index, llm_index, scores)
            candidates.append(candidate)
            if _passes_duplicate(scores, policy):
                all_edges[(tex_index, llm_index)] = candidate
        candidates.sort(
            key=lambda item: (
                -item.scores.composite,
                -item.scores.order_proximity,
                item.llm_index,
            )
        )
        by_tex[tex_index] = candidates
    return by_tex, all_edges


def _monotonic_assignment(
    tex_count: int,
    llm_count: int,
    edges: Mapping[tuple[int, int], _DuplicateCandidate],
) -> dict[int, int]:
    """Maximum-cardinality, maximum-score monotonic one-to-one assignment."""

    # Each cell stores match count, score sum, order sum, and immutable pairs.
    empty: tuple[int, float, float, tuple[tuple[int, int], ...]] = (0, 0.0, 0.0, ())
    rows: list[list[tuple[int, float, float, tuple[tuple[int, int], ...]]]] = [
        [empty for _ in range(llm_count + 1)] for _ in range(tex_count + 1)
    ]

    def key(
        value: tuple[int, float, float, tuple[tuple[int, int], ...]],
    ) -> tuple[int, float, float, tuple[tuple[int, int], ...]]:
        # Negated pairs make lower deterministic indices win exact ties.
        return (
            value[0],
            round(value[1], 12),
            round(value[2], 12),
            tuple((-left, -right) for left, right in value[3]),
        )

    for tex_cursor in range(1, tex_count + 1):
        for llm_cursor in range(1, llm_count + 1):
            options = [
                rows[tex_cursor - 1][llm_cursor],
                rows[tex_cursor][llm_cursor - 1],
            ]
            edge = edges.get((tex_cursor - 1, llm_cursor - 1))
            if edge is not None:
                previous = rows[tex_cursor - 1][llm_cursor - 1]
                options.append(
                    (
                        previous[0] + 1,
                        previous[1] + edge.scores.composite,
                        previous[2] + edge.scores.order_proximity,
                        (*previous[3], (tex_cursor - 1, llm_cursor - 1)),
                    )
                )
            rows[tex_cursor][llm_cursor] = max(options, key=key)
    return dict(rows[tex_count][llm_count][3])


def _assign_duplicates(
    *,
    tex_count: int,
    llm_count: int,
    by_tex: Mapping[int, Sequence[_DuplicateCandidate]],
    all_edges: Mapping[tuple[int, int], _DuplicateCandidate],
    policy: ReconciliationPolicy,
) -> tuple[dict[int, int], set[int], set[int]]:
    unambiguous_edges: dict[tuple[int, int], _DuplicateCandidate] = {}
    ambiguous_tex: set[int] = set()
    for tex_index, candidates in by_tex.items():
        eligible = [
            candidate
            for candidate in candidates
            if (tex_index, candidate.llm_index) in all_edges
        ]
        if not eligible:
            continue
        if (
            len(candidates) > 1
            and candidates[0].scores.composite - candidates[1].scores.composite
            < policy.duplicate_ambiguity_margin
        ):
            ambiguous_tex.add(tex_index)
            continue
        for candidate in eligible:
            unambiguous_edges[(tex_index, candidate.llm_index)] = candidate

    assigned = _monotonic_assignment(tex_count, llm_count, unambiguous_edges)
    used_llm = set(assigned.values())
    # Bounded reorder recovery: only the unique best candidate of an unmatched
    # TeX row may be claimed, and never at the expense of an ordered match.
    recovery_candidates: list[_DuplicateCandidate] = []
    for tex_index, candidates in by_tex.items():
        if tex_index in assigned or tex_index in ambiguous_tex:
            continue
        eligible = [
            candidate
            for candidate in candidates
            if (tex_index, candidate.llm_index) in all_edges
        ]
        if eligible and eligible[0].llm_index not in used_llm:
            recovery_candidates.append(eligible[0])
    recovery_edges = sorted(
        recovery_candidates,
        key=lambda item: (-item.scores.composite, item.tex_index, item.llm_index),
    )
    reordered_tex: set[int] = set()
    for candidate in recovery_edges:
        if candidate.tex_index in assigned or candidate.llm_index in used_llm:
            continue
        assigned[candidate.tex_index] = candidate.llm_index
        used_llm.add(candidate.llm_index)
        reordered_tex.add(candidate.tex_index)
    return assigned, ambiguous_tex, reordered_tex


def _overlap_ratio(left: tuple[int, int], right: tuple[int, int]) -> float:
    overlap = max(0, min(left[1], right[1]) - max(left[0], right[0]))
    return overlap / max(1, left[1] - left[0])


def _known_span_start(
    spans: Mapping[int, tuple[int, int] | None], index: int
) -> int | None:
    span = spans.get(index)
    return span[0] if span is not None else None


def _bounded_reasons(policy: ReconciliationPolicy, *reasons: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(reason for reason in reasons if reason))[
        : policy.max_reasons
    ]


def _location_scores(
    decision: OcrLocationDecision,
) -> tuple[ReconciliationScores | None, float | None, float | None, float | None]:
    best = decision.best.scores if decision.best is not None else None
    runner = decision.runner_up.scores if decision.runner_up is not None else None
    return (
        best,
        best.composite if best is not None else None,
        runner.composite if runner is not None else None,
        decision.ambiguity_margin,
    )


def _tex_result_row(
    tex_index: int,
    statement: TexStatement,
    *,
    classification: str,
    matched_llm_index: int | None = None,
    final_index: int | None = None,
    proposed_final_index: int | None = None,
    admitted: bool = False,
    type_conflict: str | None = None,
    matching_method: str | None = None,
    scores: ReconciliationScores | None = None,
    runner_up_score: float | None = None,
    ambiguity_margin: float | None = None,
    span: tuple[int, int] | None = None,
    label_source: VisibleLabelSource | None = None,
    reasons: tuple[str, ...] = (),
) -> TexStatementReconciliation:
    return TexStatementReconciliation(
        tex_index=tex_index,
        tex_id=statement.tex_id,
        classification=cast(Any, classification),
        matched_llm_index=matched_llm_index,
        final_index=final_index,
        proposed_final_index=proposed_final_index,
        admitted=admitted,
        canonical_type=statement.canonical_type,
        type_conflict=type_conflict,
        matching_method=matching_method,
        scores=scores,
        best_score=scores.composite if scores is not None else None,
        runner_up_score=runner_up_score,
        ambiguity_margin=ambiguity_margin,
        markdown_start_offset=span[0] if span is not None else None,
        markdown_end_offset=span[1] if span is not None else None,
        visible_label_source=label_source,
        reasons=reasons,
    )


def _validated_llm_rows(
    llm_statements: Sequence[FlattenedStatementPayload],
    spans: Mapping[int, tuple[int, int] | None],
    *,
    markdown_length: int,
) -> tuple[_LlmRow, ...]:
    """Freeze validated LLM inputs before any ownership decision is made."""

    rows: list[_LlmRow] = []
    previous_exact_end = -1
    for position, statement in enumerate(llm_statements):
        source_index = statement.get("index")
        if source_index != position:
            raise ValueError(
                "flattened LLM statement indices must be contiguous and source ordered"
            )
        span = spans.get(position)
        if span is not None:
            start, end = span
            if (
                isinstance(start, bool)
                or isinstance(end, bool)
                or not isinstance(start, int)
                or not isinstance(end, int)
                or not 0 <= start < end <= markdown_length
            ):
                raise ValueError(f"LLM statement {position} has an invalid OCR span")
            if start < previous_exact_end:
                raise ValueError(
                    "exact LLM statement spans contradict the flattened source order"
                )
            previous_exact_end = end
        rows.append(
            _LlmRow(
                payload=MappingProxyType(deepcopy(dict(statement))),
                span=span,
                llm_index=position,
                tex_index=None,
                label_source=None,
            )
        )
    unknown_span_indices = set(spans) - set(range(len(rows)))
    if unknown_span_indices:
        raise ValueError("LLM span mapping contains an unknown statement index")
    return tuple(rows)


def _insertion_slot_for_span(
    llm_rows: Sequence[_LlmRow],
    candidate_span: tuple[int, int],
) -> tuple[int | None, str | None]:
    """Return the only source-order slot proved by exact LLM spans.

    Spanless rows retain their original relative order.  If they leave more than
    one possible insertion slot, recovery abstains instead of moving them.
    """

    if not llm_rows:
        return 0, None
    before = [
        row.llm_index
        for row in llm_rows
        if row.span is not None and row.span[1] <= candidate_span[0]
    ]
    after = [
        row.llm_index
        for row in llm_rows
        if row.span is not None and row.span[0] >= candidate_span[1]
    ]
    lower_slot = max(before, default=-1) + 1
    upper_slot = min(after, default=len(llm_rows))
    if lower_slot != upper_slot:
        return None, "coarse LLM order leaves multiple recovery insertion slots"
    return lower_slot, None


def _ordered_union_rows(
    llm_rows: Sequence[_LlmRow],
    recoveries: Sequence[_PlannedRecovery],
    *,
    markdown_text: str,
    include_recoveries: bool,
) -> tuple[_UnionRow, ...]:
    by_slot: dict[int, list[_PlannedRecovery]] = {}
    if include_recoveries:
        for recovery in recoveries:
            by_slot.setdefault(recovery.insertion_slot, []).append(recovery)
    output: list[_UnionRow] = []
    for slot in range(len(llm_rows) + 1):
        for recovery in sorted(
            by_slot.get(slot, ()),
            key=lambda item: (
                item.evidence.span[0],
                item.evidence.span[1],
                item.evidence.tex_index,
            ),
        ):
            evidence = recovery.evidence
            output.append(
                _UnionRow(
                    payload=MappingProxyType(
                        {
                            "type": evidence.statement.canonical_type.title(),
                            "author_label": evidence.author_label,
                            "system_number": None,
                            "inferred": False,
                            "statement": markdown_text[
                                evidence.span[0] : evidence.span[1]
                            ],
                            "proof": None,
                            "equations": [],
                            "references": [],
                            "index": -1,
                            "part_file": "__tex_reconciliation__.json",
                            "part_statement_index": evidence.tex_index,
                        }
                    ),
                    span=evidence.span,
                    llm_index=None,
                    tex_index=evidence.tex_index,
                    label_source=evidence.label_source,
                    is_recovery=True,
                )
            )
        if slot < len(llm_rows):
            row = llm_rows[slot]
            output.append(
                _UnionRow(
                    payload=row.payload,
                    span=row.span,
                    llm_index=row.llm_index,
                    tex_index=row.tex_index,
                    label_source=row.label_source,
                )
            )
    return tuple(output)


def _proof_outcome(
    *,
    proof: TexProofCandidate,
    owner_tex_id: str | None,
    owner_span: tuple[int, int] | None,
    markdown_text: str,
    policy: ReconciliationPolicy,
    location_index: OcrLocationIndex,
    statement_intervals: Sequence[tuple[int, int]],
    existing_proof_text: str | None = None,
) -> tuple[ProofReconciliation, tuple[int, int] | None]:
    ownership = proof.ownership
    if ownership.association_status != "associated" or owner_tex_id is None:
        diagnostic = locate_ocr_content(
            markdown_text,
            proof.raw_tex,
            kind="proof",
            policy=policy,
            location_index=location_index,
        )
        span = (
            (diagnostic.accepted.candidate.start, diagnostic.accepted.candidate.end)
            if diagnostic.accepted is not None
            else None
        )
        best, runner, margin = _location_scores(diagnostic)[1:]
        return (
            ProofReconciliation(
                proof_id=proof.proof_id,
                owner_tex_id=owner_tex_id,
                classification="owner_unreliable",
                ownership_method=ownership.association_method,
                location_method=(
                    diagnostic.accepted.candidate.method
                    if diagnostic.accepted is not None
                    else None
                ),
                best_score=best,
                runner_up_score=runner,
                ambiguity_margin=margin,
                markdown_start_offset=span[0] if span else None,
                markdown_end_offset=span[1] if span else None,
                strictly_after_owner=False,
                accepted_for_attachment=False,
                reasons=("proof ownership is not uniquely associated",),
            ),
            None,
        )
    if owner_span is None:
        return (
            ProofReconciliation(
                proof_id=proof.proof_id,
                owner_tex_id=owner_tex_id,
                classification="owner_not_represented",
                ownership_method=ownership.association_method,
                location_method=None,
                best_score=None,
                runner_up_score=None,
                ambiguity_margin=None,
                markdown_start_offset=None,
                markdown_end_offset=None,
                strictly_after_owner=False,
                accepted_for_attachment=False,
                reasons=("owning statement has no accepted OCR span",),
            ),
            None,
        )

    decision = locate_ocr_content(
        markdown_text,
        proof.raw_tex,
        start=min(len(markdown_text), owner_span[1]),
        kind="proof",
        policy=policy,
        location_index=location_index,
    )
    existing_complete = False
    if existing_proof_text is not None and existing_proof_text.strip():
        existing_scores = score_content(
            NormalizedContent.from_text(proof.raw_tex),
            NormalizedContent.from_text(existing_proof_text),
        )
        existing_complete = passes_completeness_gate(
            existing_scores,
            min_composite=policy.proof_min_composite,
            min_recall=policy.proof_min_recall,
            min_precision=policy.proof_min_precision,
            min_order=policy.proof_min_order,
            min_char=policy.proof_min_char,
            min_length_ratio=policy.proof_min_length_ratio,
            max_length_ratio=policy.proof_max_length_ratio,
        )
    if decision.best is not None:
        best_candidate = decision.best.candidate
        best_span = (best_candidate.start, best_candidate.end)
        intersects_statement = any(
            interval != owner_span
            and best_span[0] < interval[1]
            and interval[0] < best_span[1]
            for interval in statement_intervals
        )
        if intersects_statement:
            return (
                ProofReconciliation(
                    proof_id=proof.proof_id,
                    owner_tex_id=owner_tex_id,
                    classification="statement_overlap",
                    ownership_method=ownership.association_method,
                    location_method=best_candidate.method,
                    best_score=decision.best.scores.composite,
                    runner_up_score=(
                        decision.runner_up.scores.composite
                        if decision.runner_up is not None
                        else None
                    ),
                    ambiguity_margin=decision.ambiguity_margin,
                    markdown_start_offset=best_span[0],
                    markdown_end_offset=best_span[1],
                    strictly_after_owner=best_span[0] >= owner_span[1],
                    accepted_for_attachment=False,
                    reasons=("proof OCR span contains another statement",),
                ),
                None,
            )
    if decision.accepted is not None:
        candidate = decision.accepted.candidate
        span = (candidate.start, candidate.end)
        strictly_after = span[0] >= owner_span[1]
        overlaps_owner = span[0] < owner_span[1] and span[1] > owner_span[0]
        intersects_statement = any(
            interval != owner_span and span[0] < interval[1] and interval[0] < span[1]
            for interval in statement_intervals
        )
        if overlaps_owner:
            return (
                ProofReconciliation(
                    proof_id=proof.proof_id,
                    owner_tex_id=owner_tex_id,
                    classification="overlapping_owner",
                    ownership_method=ownership.association_method,
                    location_method=candidate.method,
                    best_score=decision.accepted.scores.composite,
                    runner_up_score=(
                        decision.runner_up.scores.composite
                        if decision.runner_up is not None
                        else None
                    ),
                    ambiguity_margin=decision.ambiguity_margin,
                    markdown_start_offset=span[0],
                    markdown_end_offset=span[1],
                    strictly_after_owner=False,
                    accepted_for_attachment=False,
                    reasons=("proof OCR span overlaps its owning statement",),
                ),
                None,
            )
        if intersects_statement:
            return (
                ProofReconciliation(
                    proof_id=proof.proof_id,
                    owner_tex_id=owner_tex_id,
                    classification="statement_overlap",
                    ownership_method=ownership.association_method,
                    location_method=candidate.method,
                    best_score=decision.accepted.scores.composite,
                    runner_up_score=(
                        decision.runner_up.scores.composite
                        if decision.runner_up is not None
                        else None
                    ),
                    ambiguity_margin=decision.ambiguity_margin,
                    markdown_start_offset=span[0],
                    markdown_end_offset=span[1],
                    strictly_after_owner=strictly_after,
                    accepted_for_attachment=False,
                    reasons=("proof OCR span contains another statement",),
                ),
                None,
            )
        if strictly_after and existing_complete:
            return (
                ProofReconciliation(
                    proof_id=proof.proof_id,
                    owner_tex_id=owner_tex_id,
                    classification="already_complete",
                    ownership_method=ownership.association_method,
                    location_method=candidate.method,
                    best_score=decision.accepted.scores.composite,
                    runner_up_score=(
                        decision.runner_up.scores.composite
                        if decision.runner_up is not None
                        else None
                    ),
                    ambiguity_margin=decision.ambiguity_margin,
                    markdown_start_offset=span[0],
                    markdown_end_offset=span[1],
                    strictly_after_owner=True,
                    accepted_for_attachment=False,
                    reasons=("existing LLM proof is already complete",),
                ),
                None,
            )
        if strictly_after:
            return (
                ProofReconciliation(
                    proof_id=proof.proof_id,
                    owner_tex_id=owner_tex_id,
                    classification="attached",
                    ownership_method=ownership.association_method,
                    location_method=candidate.method,
                    best_score=decision.accepted.scores.composite,
                    runner_up_score=(
                        decision.runner_up.scores.composite
                        if decision.runner_up is not None
                        else None
                    ),
                    ambiguity_margin=decision.ambiguity_margin,
                    markdown_start_offset=span[0],
                    markdown_end_offset=span[1],
                    strictly_after_owner=True,
                    accepted_for_attachment=True,
                ),
                span,
            )

    # A unique complete copy before/overlapping the owner is diagnostic-only and
    # is never attached, regardless of explicit label ownership.
    before = locate_ocr_content(
        markdown_text,
        proof.raw_tex,
        start=0,
        end=owner_span[1],
        kind="proof",
        policy=policy,
        location_index=location_index,
    )
    if before.accepted is not None and before.accepted.candidate.start < owner_span[1]:
        candidate = before.accepted.candidate
        overlaps_owner = candidate.end > owner_span[0]
        return (
            ProofReconciliation(
                proof_id=proof.proof_id,
                owner_tex_id=owner_tex_id,
                classification=(
                    "overlapping_owner" if overlaps_owner else "before_owner"
                ),
                ownership_method=ownership.association_method,
                location_method=candidate.method,
                best_score=before.accepted.scores.composite,
                runner_up_score=(
                    before.runner_up.scores.composite if before.runner_up else None
                ),
                ambiguity_margin=before.ambiguity_margin,
                markdown_start_offset=candidate.start,
                markdown_end_offset=candidate.end,
                strictly_after_owner=False,
                accepted_for_attachment=False,
                reasons=(
                    "proof OCR span overlaps its owning statement"
                    if overlaps_owner
                    else "proof OCR span is before its owner",
                ),
            ),
            None,
        )
    classification = "ambiguous" if decision.reason == "ambiguous_margin" else "missing"
    if (
        decision.best is not None
        and decision.best.scores.length_ratio < policy.proof_min_length_ratio
    ):
        classification = "truncated"
    best, runner, margin = _location_scores(decision)[1:]
    return (
        ProofReconciliation(
            proof_id=proof.proof_id,
            owner_tex_id=owner_tex_id,
            classification=cast(Any, classification),
            ownership_method=ownership.association_method,
            location_method=decision.best.candidate.method if decision.best else None,
            best_score=best,
            runner_up_score=runner,
            ambiguity_margin=margin,
            markdown_start_offset=(
                decision.best.candidate.start if decision.best else None
            ),
            markdown_end_offset=(
                decision.best.candidate.end if decision.best else None
            ),
            strictly_after_owner=(
                decision.best.candidate.start >= owner_span[1]
                if decision.best is not None
                else False
            ),
            accepted_for_attachment=False,
            reasons=(f"proof location abstained: {decision.reason}",),
        ),
        None,
    )


def _validate_tex_graph(tex_result: TexExtractionResult) -> dict[str, int]:
    statement_indices = {
        statement.tex_id: index for index, statement in enumerate(tex_result.statements)
    }
    if len(statement_indices) != len(tex_result.statements):
        raise ValueError("TeX statement identities must be unique")
    proof_by_id = {proof.proof_id: proof for proof in tex_result.proof_candidates}
    if len(proof_by_id) != len(tex_result.proof_candidates):
        raise ValueError("TeX proof identities must be unique")
    listed_proofs: dict[str, str] = {}
    for statement in tex_result.statements:
        for proof_id in statement.proof_candidate_ids:
            if proof_id not in proof_by_id:
                raise ValueError(
                    f"TeX statement {statement.tex_id!r} references unknown proof {proof_id!r}"
                )
            previous = listed_proofs.setdefault(proof_id, statement.tex_id)
            if previous != statement.tex_id:
                raise ValueError(
                    f"TeX proof {proof_id!r} has multiple statement owners"
                )
    for proof in tex_result.proof_candidates:
        owner_id = proof.ownership.owner_statement_id
        if owner_id is not None and owner_id not in statement_indices:
            raise ValueError(
                f"TeX proof {proof.proof_id!r} names unknown owner {owner_id!r}"
            )
        if proof.ownership.association_status == "associated":
            if owner_id is None or listed_proofs.get(proof.proof_id) != owner_id:
                raise ValueError(
                    f"associated TeX proof {proof.proof_id!r} has inconsistent ownership"
                )
    return statement_indices


def _matched_label_source(
    row: _LlmRow,
    statement: TexStatement,
    location_index: OcrLocationIndex,
) -> VisibleLabelSource | None:
    author_label = row.payload.get("author_label")
    if isinstance(author_label, str) and row.span is not None:
        preceding = [
            heading
            for heading in location_index.headings
            if heading.kind == "statement"
            and heading.body_start <= row.span[0]
            and heading.label == author_label
        ]
        if preceding:
            return "ocr_heading"
    if (
        isinstance(author_label, str)
        and statement.display_number is not None
        and author_label == statement.display_number
    ):
        return "aux_number"
    return None


def _finalize_union(
    rows: Sequence[_UnionRow],
) -> tuple[list[dict[str, Any]], dict[int, int]]:
    payloads: list[dict[str, Any]] = []
    by_tex: dict[int, int] = {}
    for final_index, row in enumerate(rows):
        payload = deepcopy(dict(row.payload))
        payload["index"] = final_index
        payload["system_number"] = str(final_index + 1)
        payloads.append(payload)
        if row.tex_index is not None:
            if row.tex_index in by_tex:
                raise ValueError("one TeX statement cannot own multiple union rows")
            by_tex[row.tex_index] = final_index
    return payloads, by_tex


def _decide_duplicates(
    *,
    tex_statements: Sequence[TexStatement],
    llm_statements: Sequence[FlattenedStatementPayload],
    llm_rows: Sequence[_LlmRow],
    policy: ReconciliationPolicy,
    location_index: OcrLocationIndex,
) -> _DuplicatePhase:
    """Assign the global TeX/LLM graph without mutating caller-owned rows."""

    by_tex, all_edges = _duplicate_candidates(tex_statements, llm_statements, policy)
    assigned, ambiguous_tex, reordered_tex = _assign_duplicates(
        tex_count=len(tex_statements),
        llm_count=len(llm_statements),
        by_tex=by_tex,
        all_edges=all_edges,
        policy=policy,
    )
    decided_rows = list(llm_rows)
    results: dict[int, TexStatementReconciliation] = {}
    for tex_index, matched_llm in sorted(assigned.items()):
        statement = tex_statements[tex_index]
        row = decided_rows[matched_llm]
        llm_type = str(row.payload.get("type") or "").casefold()
        tex_type = statement.canonical_type.casefold()
        type_conflict = f"{llm_type}->{tex_type}" if llm_type != tex_type else None
        payload = dict(row.payload)
        if type_conflict is not None:
            payload["type"] = statement.canonical_type.title()
        label_source = _matched_label_source(row, statement, location_index)
        decided_rows[matched_llm] = replace(
            row,
            payload=MappingProxyType(payload),
            tex_index=tex_index,
            label_source=label_source,
        )
        candidate = all_edges[(tex_index, matched_llm)]
        exact = (
            candidate.scores.multiset_recall == 1.0
            and candidate.scores.multiset_precision == 1.0
            and candidate.scores.ordered_similarity == 1.0
        )
        method = (
            "normalized_exact_reordered"
            if exact and tex_index in reordered_tex
            else "normalized_exact"
            if exact
            else "fuzzy_reordered"
            if tex_index in reordered_tex
            else "fuzzy_monotonic"
        )
        candidates = by_tex[tex_index]
        runner = candidates[1] if len(candidates) > 1 else None
        results[tex_index] = _tex_result_row(
            tex_index,
            statement,
            classification="matched",
            matched_llm_index=matched_llm,
            admitted=True,
            type_conflict=type_conflict,
            matching_method=method,
            scores=candidate.scores,
            runner_up_score=runner.scores.composite if runner else None,
            ambiguity_margin=(
                candidate.scores.composite - runner.scores.composite
                if runner is not None
                else 1.0
            ),
            span=row.span,
            label_source=label_source,
        )
    for tex_index in sorted(ambiguous_tex):
        candidates = by_tex[tex_index]
        best = candidates[0] if candidates else None
        runner = candidates[1] if len(candidates) > 1 else None
        results[tex_index] = _tex_result_row(
            tex_index,
            tex_statements[tex_index],
            classification="ambiguous",
            matching_method="content",
            scores=best.scores if best else None,
            runner_up_score=runner.scores.composite if runner else None,
            ambiguity_margin=(
                best.scores.composite - runner.scores.composite
                if best is not None and runner is not None
                else None
            ),
            reasons=_bounded_reasons(
                policy, "duplicate candidate runner-up margin too small"
            ),
        )
    return _DuplicatePhase(
        llm_rows=tuple(decided_rows),
        assigned=MappingProxyType(dict(assigned)),
        results=MappingProxyType(results),
    )


def _locate_recovery_evidence(
    *,
    tex_statements: Sequence[TexStatement],
    markdown_text: str,
    llm_spans: Mapping[int, tuple[int, int] | None],
    assigned: Mapping[int, int],
    prior_results: Mapping[int, TexStatementReconciliation],
    policy: ReconciliationPolicy,
    location_index: OcrLocationIndex,
) -> tuple[tuple[_RecoveryEvidence, ...], Mapping[int, TexStatementReconciliation]]:
    """Locate all TeX-only rows independently of admission and overlap claims."""

    results = dict(prior_results)
    evidence: list[_RecoveryEvidence] = []
    for tex_index, statement in enumerate(tex_statements):
        if tex_index in results:
            continue
        previous_anchor = max(
            (
                cast(tuple[int, int], llm_spans[llm_index])[1]
                for earlier_tex, llm_index in assigned.items()
                if earlier_tex < tex_index and llm_spans.get(llm_index) is not None
            ),
            default=0,
        )
        following_anchor = min(
            (
                cast(tuple[int, int], llm_spans[llm_index])[0]
                for later_tex, llm_index in assigned.items()
                if later_tex > tex_index and llm_spans.get(llm_index) is not None
            ),
            default=len(markdown_text),
        )
        decision = locate_ocr_content(
            markdown_text,
            statement.raw_tex,
            start=previous_anchor,
            end=following_anchor,
            kind="statement",
            canonical_type=statement.canonical_type,
            display_number=statement.display_number,
            policy=policy,
            location_index=location_index,
        )
        scores, best_score, runner_score, margin = _location_scores(decision)
        if decision.accepted is None:
            results[tex_index] = _tex_result_row(
                tex_index,
                statement,
                classification=(
                    "ambiguous"
                    if decision.reason == "ambiguous_margin"
                    else "unmatched"
                ),
                matching_method=decision.best.candidate.method
                if decision.best
                else None,
                scores=scores,
                runner_up_score=runner_score,
                ambiguity_margin=margin,
                reasons=_bounded_reasons(
                    policy,
                    f"OCR recovery abstained: {decision.reason}",
                    f"best_score={best_score:.4f}" if best_score is not None else "",
                ),
            )
            continue
        candidate = decision.accepted.candidate
        if candidate.heading_label:
            author_label = candidate.heading_label
            label_source: VisibleLabelSource = "ocr_heading"
        elif statement.display_number and candidate.method == "heading":
            author_label = statement.display_number
            label_source = "aux_number"
        else:
            author_label = None
            label_source = "system_number"
        evidence.append(
            _RecoveryEvidence(
                tex_index=tex_index,
                statement=statement,
                decision=decision,
                span=(candidate.start, candidate.end),
                author_label=author_label,
                label_source=label_source,
            )
        )
    return tuple(evidence), MappingProxyType(results)


def _plan_admission(
    *,
    llm_rows: Sequence[_LlmRow],
    evidence: Sequence[_RecoveryEvidence],
    prior_results: Mapping[int, TexStatementReconciliation],
    policy: ReconciliationPolicy,
    location_index: OcrLocationIndex,
) -> _AdmissionPhase:
    """Claim overlaps and insertion slots once for diagnostic and enabled modes."""

    decided_rows = list(llm_rows)
    results = dict(prior_results)
    remaining: list[_RecoveryEvidence] = []
    claimed_llm = {row.llm_index for row in decided_rows if row.tex_index is not None}
    ordered_evidence = sorted(
        evidence,
        key=lambda value: (
            -cast(Any, value.decision.accepted).scores.composite,
            value.tex_index,
        ),
    )
    for item in ordered_evidence:
        overlaps = [
            row
            for row in decided_rows
            if row.span is not None
            and _overlap_ratio(item.span, row.span) >= policy.substantial_overlap_ratio
        ]
        overlaps.sort(
            key=lambda row: (
                -_overlap_ratio(item.span, cast(tuple[int, int], row.span)),
                row.llm_index,
            )
        )
        if not overlaps:
            remaining.append(item)
            continue
        row = overlaps[0]
        scores, _, runner_score, margin = _location_scores(item.decision)
        if row.llm_index in claimed_llm:
            results[item.tex_index] = _tex_result_row(
                item.tex_index,
                item.statement,
                classification="excluded",
                matched_llm_index=row.llm_index,
                matching_method="ocr_span_overlap",
                scores=scores,
                runner_up_score=runner_score,
                ambiguity_margin=margin,
                span=row.span,
                reasons=_bounded_reasons(
                    policy,
                    "OCR span overlaps an LLM row already claimed by another TeX statement",
                ),
            )
            continue
        claimed_llm.add(row.llm_index)
        label_source = _matched_label_source(row, item.statement, location_index)
        decided_rows[row.llm_index] = replace(
            row, tex_index=item.tex_index, label_source=label_source
        )
        results[item.tex_index] = _tex_result_row(
            item.tex_index,
            item.statement,
            classification="matched",
            matched_llm_index=row.llm_index,
            admitted=True,
            matching_method="ocr_span_overlap",
            scores=scores,
            runner_up_score=runner_score,
            ambiguity_margin=margin,
            span=row.span,
            label_source=label_source,
            reasons=_bounded_reasons(
                policy, "content matcher missed a substantial OCR span overlap"
            ),
        )

    planned: list[_PlannedRecovery] = []
    claimed_spans: list[tuple[int, int]] = []
    for item in sorted(
        remaining,
        key=lambda value: (
            -cast(Any, value.decision.accepted).scores.composite,
            value.tex_index,
        ),
    ):
        exact_llm_overlap = any(
            row.span is not None
            and item.span[0] < row.span[1]
            and row.span[0] < item.span[1]
            for row in decided_rows
        )
        competing_recovery = next(
            (
                span
                for span in claimed_spans
                if item.span[0] < span[1] and span[0] < item.span[1]
            ),
            None,
        )
        scores, _, runner_score, margin = _location_scores(item.decision)
        if exact_llm_overlap or competing_recovery is not None:
            results[item.tex_index] = _tex_result_row(
                item.tex_index,
                item.statement,
                classification="excluded",
                matching_method=cast(Any, item.decision.accepted).candidate.method,
                scores=scores,
                runner_up_score=runner_score,
                ambiguity_margin=margin,
                span=item.span,
                label_source=item.label_source,
                reasons=_bounded_reasons(
                    policy, "OCR span conflicts with another statement claimant"
                ),
            )
            continue
        slot, order_reason = _insertion_slot_for_span(decided_rows, item.span)
        if slot is None:
            results[item.tex_index] = _tex_result_row(
                item.tex_index,
                item.statement,
                classification="ambiguous",
                matching_method=cast(Any, item.decision.accepted).candidate.method,
                scores=scores,
                runner_up_score=runner_score,
                ambiguity_margin=margin,
                span=item.span,
                label_source=item.label_source,
                reasons=_bounded_reasons(policy, order_reason or "ambiguous order"),
            )
            continue
        claimed_spans.append(item.span)
        planned.append(_PlannedRecovery(item, slot))
        results[item.tex_index] = _tex_result_row(
            item.tex_index,
            item.statement,
            classification="recovered",
            admitted=policy.automatic_recovery_enabled,
            matching_method=cast(Any, item.decision.accepted).candidate.method,
            scores=cast(Any, item.decision.accepted).scores,
            runner_up_score=runner_score,
            ambiguity_margin=margin,
            span=item.span,
            label_source=item.label_source,
            reasons=(
                ()
                if policy.automatic_recovery_enabled
                else ("automatic recovery disabled by rollout policy",)
            ),
        )
    return _AdmissionPhase(
        llm_rows=tuple(decided_rows),
        planned_recoveries=tuple(planned),
        results=MappingProxyType(results),
    )


def reconcile_statements(
    llm_statements: Sequence[FlattenedStatementPayload],
    *,
    markdown_text: str,
    tex_result: TexExtractionResult | None,
    llm_spans: Mapping[int, tuple[int, int] | None] | None = None,
    policy: ReconciliationPolicy | None = None,
) -> ReconciliationResult:
    """Run typed duplicate, recovery, admission, union, and proof phases."""

    selected_policy = policy or ReconciliationPolicy()
    identity = build_reconciliation_identity(
        markdown_text=markdown_text,
        llm_statements=llm_statements,
        tex_result=tex_result,
        policy=selected_policy,
    )
    plan_identity = _build_plan_identity(
        markdown_text=markdown_text,
        llm_statements=llm_statements,
        tex_result=tex_result,
        policy=selected_policy,
    )
    spans = llm_spans or {}
    llm_rows = list(
        _validated_llm_rows(
            llm_statements,
            spans,
            markdown_length=len(markdown_text),
        )
    )

    if tex_result is None or tex_result.status not in {"available", "partial"}:
        final_rows = _ordered_union_rows(
            llm_rows,
            (),
            markdown_text=markdown_text,
            include_recoveries=False,
        )
        payloads, _ = _finalize_union(final_rows)
        unavailable_results = tuple(
            _tex_result_row(
                tex_index,
                statement,
                classification=(
                    "invalid"
                    if tex_result is not None and tex_result.status == "invalid"
                    else "excluded"
                ),
                reasons=(
                    "TeX source artifact is invalid"
                    if tex_result is not None and tex_result.status == "invalid"
                    else "TeX source is unavailable",
                ),
            )
            for tex_index, statement in enumerate(
                tex_result.statements if tex_result is not None else ()
            )
        )
        statements = tuple(cast(FlattenedStatementPayload, row) for row in payloads)
        return ReconciliationResult(
            schema_version=RECONCILIATION_SCHEMA_VERSION,
            policy_version=selected_policy.version,
            identity=identity,
            statements=statements,
            proposed_statements=statements,
            tex_results=unavailable_results,
            tex_index_to_final_index=(),
            proposed_tex_index_to_final_index=(),
            plan_identity=plan_identity,
            unowned_proofs=(),
            totals=ReconciliationTotals(
                tex_total=len(unavailable_results),
                llm_total=len(llm_statements),
                final_total=len(statements),
                matched=0,
                proposed_recovered=0,
                recovered=0,
                ambiguous=0,
                unmatched=0,
                invalid=sum(
                    item.classification == "invalid" for item in unavailable_results
                ),
                excluded=sum(
                    item.classification == "excluded" for item in unavailable_results
                ),
                proofs_total=0,
                proofs_proposed_attached=0,
                proofs_attached=0,
                proofs_already_complete=0,
                proofs_abstained=0,
            ),
            diagnostics=("TeX source unavailable; preserved LLM-only result",),
        )

    owner_index_by_id = _validate_tex_graph(tex_result)
    tex_statements = tex_result.statements
    location_index = build_ocr_location_index(markdown_text)

    duplicates = _decide_duplicates(
        tex_statements=tex_statements,
        llm_statements=llm_statements,
        llm_rows=llm_rows,
        policy=selected_policy,
        location_index=location_index,
    )
    evidence, located_results = _locate_recovery_evidence(
        tex_statements=tex_statements,
        markdown_text=markdown_text,
        llm_spans=spans,
        assigned=duplicates.assigned,
        prior_results=duplicates.results,
        policy=selected_policy,
        location_index=location_index,
    )
    admission = _plan_admission(
        llm_rows=duplicates.llm_rows,
        evidence=evidence,
        prior_results=located_results,
        policy=selected_policy,
        location_index=location_index,
    )
    llm_rows = list(admission.llm_rows)
    planned_recoveries = list(admission.planned_recoveries)
    result_by_tex = dict(admission.results)

    virtual_rows = _ordered_union_rows(
        llm_rows,
        planned_recoveries,
        markdown_text=markdown_text,
        include_recoveries=True,
    )
    final_rows = _ordered_union_rows(
        llm_rows,
        planned_recoveries,
        markdown_text=markdown_text,
        include_recoveries=selected_policy.automatic_recovery_enabled,
    )
    virtual_payloads, proposed_by_tex = _finalize_union(virtual_rows)
    final_payloads, final_by_tex = _finalize_union(final_rows)
    for tex_index, result in tuple(result_by_tex.items()):
        final_label_source = result.visible_label_source
        if tex_index in proposed_by_tex and final_label_source is None:
            final_label_source = "system_number"
        result_by_tex[tex_index] = replace(
            result,
            final_index=final_by_tex.get(tex_index),
            proposed_final_index=proposed_by_tex.get(tex_index),
            admitted=tex_index in final_by_tex,
            visible_label_source=final_label_source,
        )

    # Phase 4: proofs are reconciled once against all finalized virtual intervals.
    statement_intervals = tuple(
        row.span for row in virtual_rows if row.span is not None
    )
    proof_results_by_tex: dict[int, list[ProofReconciliation]] = {
        index: [] for index in range(len(tex_statements))
    }
    unowned_proofs: list[ProofReconciliation] = []
    proofs_proposed_attached = 0
    proofs_attached = 0
    proofs_already_complete = 0
    proofs_abstained = 0
    attached_owner_indices: set[int] = set()
    initial_existing_proofs = tuple(
        payload.get("proof") for payload in virtual_payloads
    )
    for proof in sorted(
        tex_result.proof_candidates,
        key=lambda candidate: (candidate.source_order, candidate.proof_id),
    ):
        owner_id = proof.ownership.owner_statement_id
        owner_tex_index = (
            owner_index_by_id.get(owner_id) if owner_id is not None else None
        )
        owner_virtual_index = (
            proposed_by_tex.get(owner_tex_index)
            if owner_tex_index is not None
            else None
        )
        owner_row = (
            virtual_rows[owner_virtual_index]
            if owner_virtual_index is not None
            else None
        )
        existing_proof = (
            initial_existing_proofs[owner_virtual_index]
            if owner_virtual_index is not None
            else None
        )
        outcome, proof_span = _proof_outcome(
            proof=proof,
            owner_tex_id=owner_id,
            owner_span=owner_row.span if owner_row is not None else None,
            markdown_text=markdown_text,
            policy=selected_policy,
            location_index=location_index,
            statement_intervals=statement_intervals,
            existing_proof_text=(
                str(existing_proof) if isinstance(existing_proof, str) else None
            ),
        )
        if (
            outcome.accepted_for_attachment
            and owner_tex_index is not None
            and owner_tex_index in attached_owner_indices
        ):
            outcome = replace(
                outcome,
                classification="attachment_conflict",
                accepted_for_attachment=False,
                reasons=("statement proof field already claimed by an earlier proof",),
            )
            proof_span = None
        elif outcome.accepted_for_attachment and owner_tex_index is not None:
            attached_owner_indices.add(owner_tex_index)
        if owner_tex_index is None:
            unowned_proofs.append(outcome)
        else:
            proof_results_by_tex[owner_tex_index].append(outcome)
        if outcome.accepted_for_attachment and proof_span is not None:
            proofs_proposed_attached += 1
            if owner_virtual_index is not None:
                virtual_payloads[owner_virtual_index]["proof"] = markdown_text[
                    proof_span[0] : proof_span[1]
                ]
            actual_index = (
                final_by_tex.get(owner_tex_index)
                if owner_tex_index is not None
                else None
            )
            if actual_index is not None:
                final_payloads[actual_index]["proof"] = markdown_text[
                    proof_span[0] : proof_span[1]
                ]
                proofs_attached += 1
        elif outcome.classification == "already_complete":
            proofs_already_complete += 1
        else:
            proofs_abstained += 1
    for tex_index, proof_rows in proof_results_by_tex.items():
        result_by_tex[tex_index] = replace(
            result_by_tex[tex_index], proofs=tuple(proof_rows)
        )

    ordered_results = tuple(
        result_by_tex[index] for index in range(len(tex_statements))
    )
    counts = Counter(result.classification for result in ordered_results)
    statements = tuple(
        cast(FlattenedStatementPayload, payload) for payload in final_payloads
    )
    proposed_statements = tuple(
        cast(FlattenedStatementPayload, payload) for payload in virtual_payloads
    )
    return ReconciliationResult(
        schema_version=RECONCILIATION_SCHEMA_VERSION,
        policy_version=selected_policy.version,
        identity=identity,
        statements=statements,
        proposed_statements=proposed_statements,
        tex_results=ordered_results,
        tex_index_to_final_index=tuple(sorted(final_by_tex.items())),
        proposed_tex_index_to_final_index=tuple(sorted(proposed_by_tex.items())),
        plan_identity=plan_identity,
        unowned_proofs=tuple(unowned_proofs),
        totals=ReconciliationTotals(
            tex_total=len(tex_statements),
            llm_total=len(llm_statements),
            final_total=len(statements),
            matched=counts["matched"],
            proposed_recovered=len(planned_recoveries),
            recovered=sum(
                result.classification == "recovered" and result.admitted
                for result in ordered_results
            ),
            ambiguous=counts["ambiguous"],
            unmatched=counts["unmatched"],
            invalid=counts["invalid"],
            excluded=counts["excluded"],
            proofs_total=len(tex_result.proof_candidates),
            proofs_proposed_attached=proofs_proposed_attached,
            proofs_attached=proofs_attached,
            proofs_already_complete=proofs_already_complete,
            proofs_abstained=proofs_abstained,
        ),
    )


__all__ = [
    "build_reconciliation_identity",
    "reconcile_statements",
]
