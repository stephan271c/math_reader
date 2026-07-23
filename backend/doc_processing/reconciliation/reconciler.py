"""One deterministic TeX/LLM/OCR reconciliation operation."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import PurePosixPath
import re

from doc_processing.extraction.contracts import FlattenedStatementPayload
from doc_processing.extraction.parts import FlattenedStatement
from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical,
    normalize_type,
)
from doc_processing.statement_span_validation import classify_statement_span_offsets
from doc_processing.text_spans import TextSpan
from doc_processing.tex_source.contracts import (
    ProofOwnershipResolution,
    TexExtractionResult,
    TexProofCandidate,
    TexStatement,
)

from .contracts import (
    _CanonicalStatementLocation,
    ProofDecision,
    ReconciliationPolicy,
    ReconciliationResult,
    ReconciliationScores,
    StatementDecision,
)
from .location import OcrLocationIndex, build_ocr_location_index, locate_ocr_content
from .rendered_text import (
    RenderedTexMatchingProjection,
    build_rendered_tex_matching_projection,
)
from .scoring import NormalizedContent, passes_completeness_gate, score_content


@dataclass(slots=True)
class _LlmRow:
    position: int
    payload: FlattenedStatement
    normalized: NormalizedContent
    canonical_type: str | None
    location: _CanonicalStatementLocation | None
    tex_index: int | None = None

    @property
    def span(self) -> TextSpan | None:
        return self.location.span if self.location is not None else None


@dataclass(slots=True)
class _TexRow:
    position: int
    statement: TexStatement
    matching_text: str
    normalized: NormalizedContent
    decision: StatementDecision
    recovery_span: TextSpan | None = None
    canonical_location: _CanonicalStatementLocation | None = None
    insertion_slot: int | None = None


@dataclass(frozen=True, slots=True)
class _RecoveryEvidence:
    span: TextSpan
    method: str
    scores: ReconciliationScores
    runner_up_score: float | None


@dataclass(frozen=True, slots=True)
class _SpanIndex:
    """Immutable overlap and document-order facts for positioned spans."""

    starts: tuple[int, ...]
    prefix_max_ends: tuple[int, ...]
    suffix_min_positions: tuple[int, ...]
    ends: tuple[int, ...]
    prefix_max_positions: tuple[int, ...]

    @classmethod
    def build(cls, spans: Iterable[tuple[TextSpan, int]]) -> _SpanIndex:
        positioned = tuple(spans)
        by_start = sorted(
            positioned,
            key=lambda item: (item[0].start, item[0].end, item[1]),
        )
        starts = tuple(span.start for span, _ in by_start)
        prefix_max_ends: list[int] = []
        current_max_end = -1
        for span, _ in by_start:
            current_max_end = max(current_max_end, span.end)
            prefix_max_ends.append(current_max_end)

        suffix_min_positions = [0] * len(by_start)
        current_min_position = 0
        for index in range(len(by_start) - 1, -1, -1):
            position = by_start[index][1]
            current_min_position = (
                position
                if index == len(by_start) - 1
                else min(current_min_position, position)
            )
            suffix_min_positions[index] = current_min_position

        by_end = sorted(
            positioned,
            key=lambda item: (item[0].end, item[0].start, item[1]),
        )
        ends = tuple(span.end for span, _ in by_end)
        prefix_max_positions: list[int] = []
        current_max_position = -1
        for _, position in by_end:
            current_max_position = max(current_max_position, position)
            prefix_max_positions.append(current_max_position)

        return cls(
            starts=starts,
            prefix_max_ends=tuple(prefix_max_ends),
            suffix_min_positions=tuple(suffix_min_positions),
            ends=ends,
            prefix_max_positions=tuple(prefix_max_positions),
        )

    def overlaps(self, span: TextSpan) -> bool:
        candidate_count = bisect_left(self.starts, span.end)
        return (
            candidate_count > 0
            and self.prefix_max_ends[candidate_count - 1] > span.start
        )

    def insertion_slot(
        self,
        span: TextSpan,
        *,
        row_count: int,
    ) -> tuple[int | None, str | None]:
        before_count = bisect_right(self.ends, span.start)
        lower = self.prefix_max_positions[before_count - 1] + 1 if before_count else 0
        after_index = bisect_left(self.starts, span.end)
        upper = (
            self.suffix_min_positions[after_index]
            if after_index < len(self.starts)
            else row_count
        )
        if lower != upper:
            return None, "canonical spans do not prove a unique insertion point"
        return lower, None


def _canonical_llm_location(
    markdown_text: str,
    statement_text: str,
    proposed: TextSpan | None,
) -> _CanonicalStatementLocation | None:
    """Accept only complete spans; prefix-only locations are order hints, not facts."""

    if proposed is None:
        return None
    validation = classify_statement_span_offsets(
        document_markdown=markdown_text,
        statement_text=statement_text,
        start=proposed.start,
        end=proposed.end,
    )
    return (
        _CanonicalStatementLocation(span=proposed, validation=validation)
        if validation.accepted
        else None
    )


def _admit_raw_llm_locations(
    statements: Sequence[FlattenedStatement],
    *,
    markdown_text: str,
    llm_spans: Mapping[int, tuple[int, int] | None],
) -> tuple[dict[int, _CanonicalStatementLocation | None], list[str]]:
    locations: dict[int, _CanonicalStatementLocation | None] = {}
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
    markdown_text: str,
    locations: Mapping[int, _CanonicalStatementLocation | None],
) -> list[_LlmRow]:
    expected_indices = set(range(len(statements)))
    unknown_location_indices = set(locations) - expected_indices
    if unknown_location_indices:
        raise ValueError(
            f"LLM locations name unknown indices: {sorted(unknown_location_indices)}"
        )
    rows: list[_LlmRow] = []
    for position, source in enumerate(statements):
        source_index = source.index
        if source_index != position:
            raise ValueError("LLM statement indices must be contiguous and zero-based")
        text = source.statement
        if not text.strip():
            raise ValueError(f"invalid LLM statement text at position {position}")
        location = locations.get(source_index)
        if location is not None and (
            not location.validation.accepted or location.span.end > len(markdown_text)
        ):
            raise ValueError(
                f"LLM statement location at index {source_index} is not admitted"
            )
        rows.append(
            _LlmRow(
                position=len(rows),
                payload=source,
                normalized=NormalizedContent.from_text(text),
                canonical_type=normalize_type(source.type),
                location=location,
            )
        )
    return rows


def _base_statement_decision(
    index: int,
    statement: TexStatement,
    normalized: NormalizedContent,
) -> StatementDecision:
    return StatementDecision(
        tex_index=index,
        tex_id=statement.tex_id,
        decision="unmatched" if normalized.text else "invalid",
        final_index=None,
        llm_index=None,
        method=None,
        canonical_type=statement.canonical_type,
        reason=None if normalized.text else "TeX statement has no normalized content",
    )


def _types_compatible(tex_type: str, llm_type: str | None) -> bool:
    return llm_type is None or normalize_type(tex_type) == llm_type


def _claim_exact_matches(tex_rows: list[_TexRow], llm_rows: list[_LlmRow]) -> None:
    tex_groups: dict[str, list[_TexRow]] = defaultdict(list)
    llm_groups: dict[str, list[_LlmRow]] = defaultdict(list)
    for row in tex_rows:
        if row.decision.decision != "invalid":
            tex_groups[row.normalized.text].append(row)
    for row in llm_rows:
        llm_groups[row.normalized.text].append(row)
    for text, candidates in tex_groups.items():
        llm_candidates = llm_groups.get(text, [])
        tex_by_type: dict[str | None, list[_TexRow]] = defaultdict(list)
        llm_by_type: dict[str | None, list[_LlmRow]] = defaultdict(list)
        for tex in candidates:
            tex_by_type[normalize_type(tex.statement.canonical_type)].append(tex)
        for llm in llm_candidates:
            llm_by_type[llm.canonical_type].append(llm)

        remaining_tex_positions = {row.position for row in candidates}
        remaining_llm_positions = {row.position for row in llm_candidates}
        claimed: list[tuple[_TexRow, _LlmRow]] = []
        total_tex = len(candidates)
        pending_types = deque(tex_by_type)
        while pending_types:
            tex_type = pending_types.popleft()
            tex_bucket = tex_by_type.get(tex_type)
            if tex_bucket is None or len(tex_bucket) != 1:
                continue

            typed_llm = llm_by_type.get(tex_type, []) if tex_type is not None else []
            wildcard_llm = llm_by_type.get(None, [])
            compatible_llm_count = len(typed_llm) + len(wildcard_llm)
            if compatible_llm_count != 1:
                continue
            llm = typed_llm[0] if typed_llm else wildcard_llm[0]
            compatible_tex_count = (
                total_tex
                if llm.canonical_type is None
                else len(tex_by_type.get(llm.canonical_type, []))
            )
            if compatible_tex_count != 1:
                continue

            # Typed buckets are disjoint; the wildcard bucket touches every TeX
            # type. Removing a mutual singleton only requeues the bucket whose
            # count can change, preserving the old iterative uniqueness peeling.
            tex = tex_bucket[0]
            claimed.append((tex, llm))
            remaining_tex_positions.remove(tex.position)
            remaining_llm_positions.remove(llm.position)
            del tex_by_type[tex_type]
            del llm_by_type[llm.canonical_type]
            total_tex -= 1
            if llm.canonical_type is None:
                pending_types.extend(tex_by_type)
            elif total_tex == 1 and None in llm_by_type:
                pending_types.extend(tex_by_type)

        remaining_tex = [
            row for row in candidates if row.position in remaining_tex_positions
        ]
        remaining_llm = [
            row for row in llm_candidates if row.position in remaining_llm_positions
        ]

        for tex, llm in claimed:
            scores = score_content(tex.normalized, llm.normalized)
            llm.tex_index = tex.position
            tex.canonical_location = llm.location
            tex.decision = replace(
                tex.decision,
                decision="matched",
                llm_index=llm.position,
                method="exact",
                scores=scores,
                score=1.0,
                markdown_start_offset=llm.span.start if llm.span else None,
                markdown_end_offset=llm.span.end if llm.span else None,
            )
        if remaining_tex and remaining_llm:
            remaining_tex_types = {
                normalize_type(tex.statement.canonical_type) for tex in remaining_tex
            }
            remaining_llm_types = {llm.canonical_type for llm in remaining_llm}
            any_compatible = None in remaining_llm_types or bool(
                remaining_tex_types & remaining_llm_types
            )
            reason = (
                "exact content has an incompatible statement type"
                if not any_compatible
                else "repeated exact content is not one-to-one"
            )
            for tex in remaining_tex:
                tex.decision = replace(
                    tex.decision,
                    decision="ambiguous" if any_compatible else "unmatched",
                    method="exact",
                    score=1.0,
                    reason=reason,
                )


def _passes_match(scores: ReconciliationScores, policy: ReconciliationPolicy) -> bool:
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


def _claim_fuzzy_matches(
    tex_rows: list[_TexRow], llm_rows: list[_LlmRow], policy: ReconciliationPolicy
) -> None:
    candidates: list[tuple[float, int, int, ReconciliationScores]] = []
    by_tex: dict[int, list[tuple[float, int]]] = defaultdict(list)
    by_llm: dict[int, list[tuple[float, int]]] = defaultdict(list)
    tex_denominator = max(1, len(tex_rows) - 1)
    llm_denominator = max(1, len(llm_rows) - 1)
    for tex in tex_rows:
        if tex.decision.decision != "unmatched" or tex.decision.method == "exact":
            continue
        for llm in llm_rows:
            if llm.tex_index is not None or not _types_compatible(
                tex.statement.canonical_type, llm.canonical_type
            ):
                continue
            proximity = 1.0 - abs(
                tex.position / tex_denominator - llm.position / llm_denominator
            )
            scores = score_content(
                tex.normalized, llm.normalized, order_proximity=proximity
            )
            if not _passes_match(scores, policy):
                continue
            candidates.append((scores.composite, tex.position, llm.position, scores))
            by_tex[tex.position].append((scores.composite, llm.position))
            by_llm[llm.position].append((scores.composite, tex.position))

    ambiguous_tex: set[int] = set()
    for tex_index, options in by_tex.items():
        options.sort(reverse=True)
        if (
            len(options) > 1
            and options[0][0] - options[1][0] < policy.duplicate_ambiguity_margin
        ):
            ambiguous_tex.add(tex_index)
    ambiguous_llm: set[int] = set()
    for llm_index, options in by_llm.items():
        options.sort(reverse=True)
        if (
            len(options) > 1
            and options[0][0] - options[1][0] < policy.duplicate_ambiguity_margin
        ):
            ambiguous_llm.add(llm_index)

    used_tex: set[int] = set()
    used_llm: set[int] = set()
    for score, tex_index, llm_index, scores in sorted(
        candidates, key=lambda item: (-item[0], item[1], item[2])
    ):
        tex = tex_rows[tex_index]
        if tex_index in ambiguous_tex:
            options = sorted(by_tex[tex_index], reverse=True)
            tex.decision = replace(
                tex.decision,
                decision="ambiguous",
                method="fuzzy",
                score=options[0][0],
                runner_up_score=options[1][0],
                reason="fuzzy candidates are within the ambiguity margin",
            )
            continue
        if llm_index in ambiguous_llm or tex_index in used_tex or llm_index in used_llm:
            continue
        llm = llm_rows[llm_index]
        llm.tex_index = tex_index
        tex.canonical_location = llm.location
        used_tex.add(tex_index)
        used_llm.add(llm_index)
        runner = sorted(by_tex[tex_index], reverse=True)
        tex.decision = replace(
            tex.decision,
            decision="matched",
            llm_index=llm_index,
            method="fuzzy",
            scores=scores,
            score=score,
            runner_up_score=runner[1][0] if len(runner) > 1 else None,
            markdown_start_offset=llm.span.start if llm.span else None,
            markdown_end_offset=llm.span.end if llm.span else None,
        )


def _conflicting_span_indices(spans: Mapping[int, TextSpan]) -> set[int]:
    """Return every member of each overlapping interval component."""

    ordered = sorted(
        spans.items(),
        key=lambda item: (item[1].start, item[1].end, item[0]),
    )
    conflicting: set[int] = set()
    component: list[int] = []
    component_end = -1
    for identity, span in ordered:
        if component and span.start >= component_end:
            if len(component) > 1:
                conflicting.update(component)
            component = []
        component.append(identity)
        component_end = max(component_end, span.end) if len(component) > 1 else span.end
    if len(component) > 1:
        conflicting.update(component)
    return conflicting


def _template_source(statement: TexStatement) -> bool:
    suspicious = {"template", "sample", "example", "skeleton"}
    path = PurePosixPath(statement.span.source_file)
    tokens = {
        token
        for part in path.parts
        for token in re.split(r"[^a-z0-9]+", PurePosixPath(part).stem.casefold())
        if token
    }
    return bool(tokens & suspicious)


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


def _plan_recoveries(
    tex_rows: list[_TexRow],
    llm_rows: list[_LlmRow],
    markdown_text: str,
    policy: ReconciliationPolicy,
    location_index: OcrLocationIndex,
) -> None:
    llm_span_index = _SpanIndex.build(
        (row.span, row.position) for row in llm_rows if row.span is not None
    )
    normalized_counts = Counter(
        row.normalized.text
        for row in tex_rows
        if row.decision.decision == "unmatched" and row.normalized.text
    )
    proposed: dict[int, _RecoveryEvidence] = {}
    for row in tex_rows:
        if row.decision.decision != "unmatched" or row.decision.method == "exact":
            continue
        if normalized_counts[row.normalized.text] > 1:
            row.decision = replace(
                row.decision,
                decision="ambiguous",
                method="recovery",
                reason="repeated unanchored TeX content is unsafe to recover",
            )
            continue
        if _template_source(row.statement):
            row.decision = replace(
                row.decision,
                method="recovery",
                reason="template-like source is not eligible for recovery",
            )
            continue
        decision = locate_ocr_content(
            markdown_text,
            row.matching_text,
            kind="statement",
            canonical_type=row.statement.canonical_type,
            display_number=row.statement.display_number,
            policy=policy,
            location_index=location_index,
        )
        if decision.accepted is None:
            row.decision = replace(
                row.decision,
                decision="ambiguous"
                if decision.reason == "ambiguous_margin"
                else "unmatched",
                method="recovery",
                scores=decision.best.scores if decision.best else None,
                score=decision.best.scores.composite if decision.best else None,
                runner_up_score=(
                    decision.runner_up.scores.composite if decision.runner_up else None
                ),
                reason=f"OCR recovery abstained: {decision.reason}",
            )
            continue
        candidate = decision.accepted.candidate
        span = TextSpan(candidate.start, candidate.end)
        if _incompatible_recovery_heading(
            span=span,
            canonical_type=row.statement.canonical_type,
            location_index=location_index,
        ):
            row.decision = replace(
                row.decision,
                method="recovery",
                scores=decision.accepted.scores,
                score=decision.accepted.scores.composite,
                reason="OCR recovery is under an incompatible statement heading",
            )
            continue
        if llm_span_index.overlaps(span):
            row.decision = replace(
                row.decision,
                decision="ambiguous",
                method="recovery",
                scores=decision.accepted.scores,
                score=decision.accepted.scores.composite,
                reason="recovery span overlaps finalized statement content",
            )
            continue
        proposed[row.position] = _RecoveryEvidence(
            span,
            candidate.method,
            decision.accepted.scores,
            decision.runner_up.scores.composite if decision.runner_up else None,
        )

    conflicting = _conflicting_span_indices(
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
                score=evidence.scores.composite,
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
                score=evidence.scores.composite,
                reason=reason,
            )
            continue
        row.recovery_span = evidence.span
        row.canonical_location = _CanonicalStatementLocation(
            span=evidence.span,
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
            method=f"recovery:{evidence.method}",
            scores=evidence.scores,
            score=evidence.scores.composite,
            runner_up_score=evidence.runner_up_score,
            markdown_start_offset=evidence.span.start,
            markdown_end_offset=evidence.span.end,
            reason=None,
        )


def _recovery_payload(row: _TexRow, markdown_text: str) -> FlattenedStatementPayload:
    assert row.recovery_span is not None
    return FlattenedStatementPayload(
        type=row.statement.canonical_type.title(),
        author_label=row.statement.display_number,
        system_number=None,
        inferred=False,
        statement=markdown_text[row.recovery_span.start : row.recovery_span.end],
        proof=None,
        equations=[],
        references=[],
        index=-1,
        part_file="__tex_reconciliation__.json",
        part_statement_index=row.position,
    )


def _build_union(
    tex_rows: list[_TexRow],
    llm_rows: list[_LlmRow],
    markdown_text: str,
    include_recoveries: bool,
) -> tuple[
    list[FlattenedStatementPayload],
    dict[int, int],
    dict[int, _CanonicalStatementLocation],
]:
    by_slot: dict[int, list[_TexRow]] = defaultdict(list)
    if include_recoveries:
        for row in tex_rows:
            if row.recovery_span is not None and row.insertion_slot is not None:
                by_slot[row.insertion_slot].append(row)
    statements: list[FlattenedStatementPayload] = []
    mapping: dict[int, int] = {}
    locations: dict[int, _CanonicalStatementLocation] = {}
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
        if slot < len(llm_rows):
            llm = llm_rows[slot]
            payload = llm.payload.to_payload()
            payload["index"] = len(statements)
            if llm.tex_index is not None:
                mapping[llm.tex_index] = len(statements)
            if llm.location is not None:
                locations[len(statements)] = llm.location
            statements.append(payload)
    for final_index, payload in enumerate(statements):
        payload["index"] = final_index
        payload["system_number"] = str(final_index + 1)
    return statements, mapping, locations


def _source_precedes(statement: TexStatement, proof: TexProofCandidate) -> bool:
    if statement.document_position is not None and proof.document_position is not None:
        return statement.document_position < proof.document_position
    return statement.source_order < proof.source_order


def _proof_owner(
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
    compatible_types = {"theorem", "claim"} if claim_type == "theorem" else {claim_type}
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
            if normalize_type(statement.canonical_type) in compatible_types:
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
                    normalize_type(statement.canonical_type) in compatible_types
                    and llm.canonical_type in compatible_types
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


def _proof_decisions(
    *,
    tex_result: TexExtractionResult,
    tex_rows: list[_TexRow],
    llm_rows: Sequence[_LlmRow],
    statements: list[FlattenedStatementPayload],
    mapping: Mapping[int, int],
    markdown_text: str,
    policy: ReconciliationPolicy,
    location_index: OcrLocationIndex,
    matching_projection: RenderedTexMatchingProjection,
) -> tuple[list[ProofDecision], list[FlattenedStatementPayload]]:
    decisions: list[ProofDecision] = []
    finalized_span_index = _SpanIndex.build(
        (span, position)
        for position, span in enumerate(
            [row.span for row in llm_rows if row.span is not None]
            + [row.recovery_span for row in tex_rows if row.recovery_span is not None]
        )
    )
    occupied_proof_owners: set[int] = set()
    owner_index_by_id = {row.statement.tex_id: row.position for row in tex_rows}
    for proof in sorted(
        tex_result.proof_candidates, key=lambda item: item.source_order
    ):
        proof_matching_text = matching_projection.proof_text(proof)
        ownership = _proof_owner(proof, tex_rows, llm_rows)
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
        owner_row = tex_rows[owner_index]
        owner_span = (
            TextSpan(
                owner_row.decision.markdown_start_offset,
                owner_row.decision.markdown_end_offset,
            )
            if owner_row.decision.markdown_start_offset is not None
            and owner_row.decision.markdown_end_offset is not None
            else None
        )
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
                NormalizedContent.from_text(proof_matching_text),
                NormalizedContent.from_text(existing),
            )
            compatible = passes_completeness_gate(
                existing_score,
                min_composite=policy.proof_min_composite,
                min_recall=policy.proof_min_recall,
                min_precision=policy.proof_min_precision,
                min_order=policy.proof_min_order,
                min_char=policy.proof_min_char,
                min_length_ratio=policy.proof_min_length_ratio,
                max_length_ratio=policy.proof_max_length_ratio,
            )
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
                    score=existing_score.composite,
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
        location = locate_ocr_content(
            markdown_text,
            proof_matching_text,
            start=owner_span.end,
            kind="proof",
            display_number=owner.display_number,
            policy=policy,
            location_index=location_index,
        )
        best = location.best
        if location.accepted is None:
            decisions.append(
                ProofDecision(
                    proof_id=proof.proof_id,
                    ownership=ownership,
                    owner_tex_index=owner_index,
                    decision="ambiguous"
                    if location.reason == "ambiguous_margin"
                    else "unmatched",
                    owner_final_index=final_index,
                    location_method=best.candidate.method if best else None,
                    score=best.scores.composite if best else None,
                    runner_up_score=location.runner_up.scores.composite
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
                score=location.accepted.scores.composite,
                runner_up_score=(
                    location.runner_up.scores.composite if location.runner_up else None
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
    llm_locations: Mapping[int, _CanonicalStatementLocation | None],
    diagnostics: Sequence[str],
    policy: ReconciliationPolicy | None = None,
) -> ReconciliationResult:
    """Match admitted LLM locations, recover TeX, and attach proofs."""

    selected_policy = policy or ReconciliationPolicy()
    llm_rows = _llm_rows(
        statements,
        markdown_text=markdown_text,
        locations=llm_locations,
    )
    if tex_result is None or tex_result.status not in {"available", "partial"}:
        union, _, statement_locations = _build_union([], llm_rows, markdown_text, False)
        return ReconciliationResult(
            statements=tuple(union),
            tex_to_final_index=(),
            statement_decisions=(),
            proof_decisions=(),
            diagnostics=tuple(diagnostics),
            statement_locations=tuple(sorted(statement_locations.items())),
        )

    matching_projection = build_rendered_tex_matching_projection(tex_result)
    tex_rows: list[_TexRow] = []
    for index, statement in enumerate(tex_result.statements):
        matching_text = matching_projection.statement_text(statement)
        normalized = NormalizedContent.from_text(matching_text)
        tex_rows.append(
            _TexRow(
                position=index,
                statement=statement,
                matching_text=matching_text,
                normalized=normalized,
                decision=_base_statement_decision(index, statement, normalized),
            )
        )
    _claim_exact_matches(tex_rows, llm_rows)
    _claim_fuzzy_matches(tex_rows, llm_rows, selected_policy)
    location_index = build_ocr_location_index(markdown_text)
    _plan_recoveries(tex_rows, llm_rows, markdown_text, selected_policy, location_index)
    union, mapping, statement_locations = _build_union(
        tex_rows,
        llm_rows,
        markdown_text,
        selected_policy.automatic_recovery_enabled,
    )
    proof_decisions, union = _proof_decisions(
        tex_result=tex_result,
        tex_rows=tex_rows,
        llm_rows=llm_rows,
        statements=union,
        mapping=mapping,
        markdown_text=markdown_text,
        policy=selected_policy,
        location_index=location_index,
        matching_projection=matching_projection,
    )
    final_decisions = [
        replace(row.decision, final_index=mapping.get(row.position)) for row in tex_rows
    ]
    return ReconciliationResult(
        statements=tuple(union),
        tex_to_final_index=tuple(sorted(mapping.items())),
        statement_decisions=tuple(final_decisions),
        proof_decisions=tuple(proof_decisions),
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
    )


def _reconcile_admitted_statements(
    statements: Sequence[FlattenedStatement],
    *,
    markdown_text: str,
    tex_result: TexExtractionResult | None,
    llm_locations: Mapping[int, _CanonicalStatementLocation | None],
    policy: ReconciliationPolicy | None = None,
) -> ReconciliationResult:
    """Reconcile locations already admitted by the live extraction boundary."""

    return _reconcile_statements(
        statements,
        markdown_text=markdown_text,
        tex_result=tex_result,
        llm_locations=llm_locations,
        diagnostics=(),
        policy=policy,
    )


__all__ = ["reconcile_statements"]
