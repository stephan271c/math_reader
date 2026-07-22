"""Build a deterministic document-ordered union of LLM and TeX statements."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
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


@dataclass(slots=True)
class _UnionRow:
    payload: dict[str, Any]
    span: tuple[int, int] | None
    llm_index: int | None
    tex_index: int | None
    label_source: VisibleLabelSource | None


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


def _union_sort_key(row: _UnionRow) -> tuple[int, int, int]:
    if row.span is not None:
        return row.span[0], 0, row.span[1]
    # Missing LLM offsets remain stable and after exact-position rows. Integrated
    # pipeline calls provide chunk-derived spans for normal LLM rows.
    return 2**62, 1, row.llm_index if row.llm_index is not None else 2**31


def _proof_outcome(
    *,
    proof: TexProofCandidate,
    owner_tex_id: str | None,
    owner_span: tuple[int, int] | None,
    markdown_text: str,
    policy: ReconciliationPolicy,
    location_index: OcrLocationIndex,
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
        start=min(len(markdown_text), owner_span[1] + 1),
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
    if decision.accepted is not None:
        candidate = decision.accepted.candidate
        span = (candidate.start, candidate.end)
        strictly_after = span[0] > owner_span[1]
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
        return (
            ProofReconciliation(
                proof_id=proof.proof_id,
                owner_tex_id=owner_tex_id,
                classification="before_owner",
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
                reasons=("proof OCR span is before or overlaps its owner",),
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
                decision.best.candidate.start > owner_span[1]
                if decision.best is not None
                else False
            ),
            accepted_for_attachment=False,
            reasons=(f"proof location abstained: {decision.reason}",),
        ),
        None,
    )


def reconcile_statements(
    llm_statements: Sequence[FlattenedStatementPayload],
    *,
    markdown_text: str,
    tex_result: TexExtractionResult | None,
    llm_spans: Mapping[int, tuple[int, int] | None] | None = None,
    policy: ReconciliationPolicy | None = None,
) -> ReconciliationResult:
    """Reconcile one flattened LLM stream against source-backed TeX facts."""

    selected_policy = policy or ReconciliationPolicy()
    identity = build_reconciliation_identity(
        markdown_text=markdown_text,
        llm_statements=llm_statements,
        tex_result=tex_result,
        policy=selected_policy,
    )
    spans = llm_spans or {}
    union_rows = [
        _UnionRow(
            payload=dict(statement),
            span=spans.get(index),
            llm_index=index,
            tex_index=None,
            label_source=None,
        )
        for index, statement in enumerate(llm_statements)
    ]
    if tex_result is None or tex_result.status not in {"available", "partial"}:
        for index, row in enumerate(union_rows):
            row.payload["index"] = index
        statements = tuple(
            cast(FlattenedStatementPayload, row.payload) for row in union_rows
        )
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
        return ReconciliationResult(
            schema_version=RECONCILIATION_SCHEMA_VERSION,
            policy_version=selected_policy.version,
            identity=identity,
            statements=statements,
            tex_results=unavailable_results,
            tex_index_to_final_index=(),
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
                proofs_attached=0,
                proofs_abstained=0,
            ),
            diagnostics=("TeX source unavailable; preserved LLM-only result",),
        )

    tex_statements = tex_result.statements
    location_index = build_ocr_location_index(markdown_text)
    by_tex, all_edges = _duplicate_candidates(
        tex_statements, llm_statements, selected_policy
    )
    assigned, ambiguous_tex, reordered_tex = _assign_duplicates(
        tex_count=len(tex_statements),
        llm_count=len(llm_statements),
        by_tex=by_tex,
        all_edges=all_edges,
        policy=selected_policy,
    )
    result_rows: list[TexStatementReconciliation] = []
    proposed_recovered = 0
    llm_to_union = {
        row.llm_index: row for row in union_rows if row.llm_index is not None
    }

    for tex_index, tex_statement in enumerate(tex_statements):
        candidates = by_tex[tex_index]
        best = candidates[0] if candidates else None
        runner = candidates[1] if len(candidates) > 1 else None
        margin = (
            best.scores.composite - runner.scores.composite
            if best is not None and runner is not None
            else (1.0 if best is not None else None)
        )
        matched_llm = assigned.get(tex_index)
        if matched_llm is not None:
            row = llm_to_union[matched_llm]
            row.tex_index = tex_index
            llm_type = str(row.payload.get("type") or "").casefold()
            tex_type = tex_statement.canonical_type.casefold()
            type_conflict = None
            if llm_type != tex_type:
                type_conflict = f"{llm_type}->{tex_type}"
                # The TeX parse is from the selected graph and this duplicate was
                # unique, so source type is authoritative.
                row.payload["type"] = tex_statement.canonical_type.title()
            assigned_candidate = all_edges[(tex_index, matched_llm)]
            exact = (
                assigned_candidate.scores.multiset_recall == 1.0
                and assigned_candidate.scores.multiset_precision == 1.0
                and assigned_candidate.scores.ordered_similarity == 1.0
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
            result_rows.append(
                _tex_result_row(
                    tex_index,
                    tex_statement,
                    classification="matched",
                    matched_llm_index=matched_llm,
                    type_conflict=type_conflict,
                    matching_method=method,
                    scores=assigned_candidate.scores,
                    runner_up_score=runner.scores.composite if runner else None,
                    ambiguity_margin=margin,
                    span=row.span,
                    label_source=None,
                )
            )
            continue
        if tex_index in ambiguous_tex:
            result_rows.append(
                _tex_result_row(
                    tex_index,
                    tex_statement,
                    classification="ambiguous",
                    matching_method="content",
                    scores=best.scores if best else None,
                    runner_up_score=runner.scores.composite if runner else None,
                    ambiguity_margin=margin,
                    reasons=_bounded_reasons(
                        selected_policy,
                        "duplicate candidate runner-up margin too small",
                    ),
                )
            )
            continue

        previous_anchor = max(
            (
                result.markdown_end_offset
                for result in result_rows
                if result.classification in {"matched", "recovered"}
                and result.markdown_end_offset is not None
            ),
            default=0,
        )
        following_anchor = min(
            (
                span_start
                for later_tex, llm_index in assigned.items()
                if later_tex > tex_index
                and (span_start := _known_span_start(spans, llm_index)) is not None
            ),
            default=len(markdown_text),
        )
        decision = locate_ocr_content(
            markdown_text,
            tex_statement.raw_tex,
            start=previous_anchor,
            end=following_anchor,
            kind="statement",
            canonical_type=tex_statement.canonical_type,
            display_number=tex_statement.display_number,
            policy=selected_policy,
            location_index=location_index,
        )
        location_scores, best_score, runner_score, location_margin = _location_scores(
            decision
        )
        if decision.accepted is None:
            classification = (
                "ambiguous" if decision.reason == "ambiguous_margin" else "unmatched"
            )
            result_rows.append(
                _tex_result_row(
                    tex_index,
                    tex_statement,
                    classification=classification,
                    matching_method=(
                        decision.best.candidate.method if decision.best else None
                    ),
                    scores=location_scores,
                    runner_up_score=runner_score,
                    ambiguity_margin=location_margin,
                    reasons=_bounded_reasons(
                        selected_policy,
                        f"OCR recovery abstained: {decision.reason}",
                        f"best_score={best_score:.4f}"
                        if best_score is not None
                        else "",
                    ),
                )
            )
            continue

        candidate = decision.accepted.candidate
        candidate_span = (candidate.start, candidate.end)
        overlap = [
            (row, row.span)
            for row in union_rows
            if row.span is not None
            and _overlap_ratio(candidate_span, row.span)
            >= selected_policy.substantial_overlap_ratio
        ]
        if overlap:
            overlap.sort(
                key=lambda item: (
                    -_overlap_ratio(candidate_span, item[1]),
                    item[0].llm_index if item[0].llm_index is not None else 2**31,
                    item[0].tex_index if item[0].tex_index is not None else 2**31,
                )
            )
            row, overlapping_span = overlap[0]
            if row.tex_index is not None:
                result_rows.append(
                    _tex_result_row(
                        tex_index,
                        tex_statement,
                        classification="excluded",
                        matched_llm_index=row.llm_index,
                        matching_method="ocr_span_overlap",
                        scores=location_scores,
                        runner_up_score=runner_score,
                        ambiguity_margin=location_margin,
                        span=overlapping_span,
                        reasons=_bounded_reasons(
                            selected_policy,
                            "OCR span overlaps an LLM row already claimed by another TeX statement",
                        ),
                    )
                )
                continue
            row.tex_index = tex_index
            if row.llm_index is None:
                raise AssertionError("unclaimed overlap row must be an LLM statement")
            llm_index = row.llm_index
            assigned[tex_index] = llm_index
            result_rows.append(
                _tex_result_row(
                    tex_index,
                    tex_statement,
                    classification="matched",
                    matched_llm_index=llm_index,
                    matching_method="ocr_span_overlap",
                    scores=location_scores,
                    runner_up_score=runner_score,
                    ambiguity_margin=location_margin,
                    span=overlapping_span,
                    label_source=None,
                    reasons=_bounded_reasons(
                        selected_policy,
                        "content matcher missed a substantial OCR span overlap",
                    ),
                )
            )
            continue

        raw_slice = markdown_text[candidate.start : candidate.end]
        label_source: VisibleLabelSource
        author_label: str | None
        if candidate.heading_label:
            author_label = candidate.heading_label
            label_source = "ocr_heading"
        elif tex_statement.display_number and candidate.method == "heading":
            author_label = tex_statement.display_number
            label_source = "aux_number"
        else:
            author_label = None
            label_source = "system_number"
        proposed_recovered += 1
        if not selected_policy.automatic_recovery_enabled:
            result_rows.append(
                _tex_result_row(
                    tex_index,
                    tex_statement,
                    classification="excluded",
                    matching_method=candidate.method,
                    scores=decision.accepted.scores,
                    runner_up_score=runner_score,
                    ambiguity_margin=location_margin,
                    span=candidate_span,
                    label_source=label_source,
                    reasons=_bounded_reasons(
                        selected_policy,
                        "automatic recovery disabled by rollout policy",
                    ),
                )
            )
            continue
        recovered_payload = {
            "type": tex_statement.canonical_type.title(),
            "author_label": author_label,
            "system_number": None,
            "inferred": False,
            "statement": raw_slice,
            "proof": None,
            "equations": [],
            "references": [],
            "index": -1,
            "part_file": "__tex_reconciliation__.json",
            "part_statement_index": tex_index,
        }
        union_rows.append(
            _UnionRow(
                payload=recovered_payload,
                span=candidate_span,
                llm_index=None,
                tex_index=tex_index,
                label_source=label_source,
            )
        )
        result_rows.append(
            _tex_result_row(
                tex_index,
                tex_statement,
                classification="recovered",
                matching_method=candidate.method,
                scores=decision.accepted.scores,
                runner_up_score=runner_score,
                ambiguity_margin=location_margin,
                span=candidate_span,
                label_source=label_source,
            )
        )

    union_rows.sort(key=_union_sort_key)
    final_by_tex: dict[int, int] = {}
    for final_index, row in enumerate(union_rows):
        row.payload["index"] = final_index
        row.payload["system_number"] = str(final_index + 1)
        if row.tex_index is not None:
            final_by_tex[row.tex_index] = final_index

    result_by_tex = {result.tex_index: result for result in result_rows}
    for tex_index, final_index in final_by_tex.items():
        result_by_tex[tex_index] = replace(
            result_by_tex[tex_index], final_index=final_index
        )

    proof_by_id = {proof.proof_id: proof for proof in tex_result.proof_candidates}
    processed_proof_ids: set[str] = set()
    proofs_attached = 0
    proofs_abstained = 0
    for tex_index, statement in enumerate(tex_statements):
        statement_result = result_by_tex[tex_index]
        owner_final_index = statement_result.final_index
        owner_row = (
            union_rows[owner_final_index] if owner_final_index is not None else None
        )
        owner_span = owner_row.span if owner_row is not None else None
        proof_results: list[ProofReconciliation] = []
        for proof_id in statement.proof_candidate_ids:
            proof = proof_by_id.get(proof_id)
            if proof is None:
                continue
            processed_proof_ids.add(proof_id)
            outcome, proof_span = _proof_outcome(
                proof=proof,
                owner_tex_id=statement.tex_id,
                owner_span=owner_span,
                markdown_text=markdown_text,
                policy=selected_policy,
                location_index=location_index,
                existing_proof_text=(
                    str(owner_row.payload.get("proof"))
                    if owner_row is not None
                    and isinstance(owner_row.payload.get("proof"), str)
                    else None
                ),
            )
            proof_results.append(outcome)
            if outcome.accepted_for_attachment and proof_span is not None and owner_row:
                owner_row.payload["proof"] = markdown_text[
                    proof_span[0] : proof_span[1]
                ]
                proofs_attached += 1
            else:
                proofs_abstained += 1
        result_by_tex[tex_index] = replace(
            statement_result, proofs=tuple(proof_results)
        )

    unowned_proofs: list[ProofReconciliation] = []
    owner_index_by_id = {
        statement.tex_id: tex_index
        for tex_index, statement in enumerate(tex_statements)
    }
    for proof in tex_result.proof_candidates:
        if proof.proof_id in processed_proof_ids:
            continue
        owner_id = proof.ownership.owner_statement_id
        owner_index = owner_index_by_id.get(owner_id) if owner_id is not None else None
        owner_result = (
            result_by_tex.get(owner_index) if owner_index is not None else None
        )
        owner_row = (
            union_rows[owner_result.final_index]
            if owner_result is not None and owner_result.final_index is not None
            else None
        )
        outcome, proof_span = _proof_outcome(
            proof=proof,
            owner_tex_id=owner_id,
            owner_span=owner_row.span if owner_row is not None else None,
            markdown_text=markdown_text,
            policy=selected_policy,
            location_index=location_index,
            existing_proof_text=(
                str(owner_row.payload.get("proof"))
                if owner_row is not None
                and isinstance(owner_row.payload.get("proof"), str)
                else None
            ),
        )
        if outcome.accepted_for_attachment and proof_span is not None and owner_row:
            owner_row.payload["proof"] = markdown_text[proof_span[0] : proof_span[1]]
            proofs_attached += 1
        else:
            proofs_abstained += 1
        unowned_proofs.append(outcome)

    ordered_results = tuple(
        result_by_tex[index] for index in range(len(tex_statements))
    )
    counts = {
        classification: 0
        for classification in (
            "matched",
            "recovered",
            "ambiguous",
            "unmatched",
            "invalid",
            "excluded",
        )
    }
    for result in ordered_results:
        counts[result.classification] += 1
    statements = tuple(
        cast(FlattenedStatementPayload, row.payload) for row in union_rows
    )
    return ReconciliationResult(
        schema_version=RECONCILIATION_SCHEMA_VERSION,
        policy_version=selected_policy.version,
        identity=identity,
        statements=statements,
        tex_results=ordered_results,
        tex_index_to_final_index=tuple(sorted(final_by_tex.items())),
        unowned_proofs=tuple(unowned_proofs),
        totals=ReconciliationTotals(
            tex_total=len(tex_statements),
            llm_total=len(llm_statements),
            final_total=len(statements),
            matched=counts["matched"],
            proposed_recovered=proposed_recovered,
            recovered=counts["recovered"],
            ambiguous=counts["ambiguous"],
            unmatched=counts["unmatched"],
            invalid=counts["invalid"],
            excluded=counts["excluded"],
            proofs_attached=proofs_attached,
            proofs_abstained=proofs_abstained,
        ),
    )


__all__ = [
    "build_reconciliation_identity",
    "reconcile_statements",
]
