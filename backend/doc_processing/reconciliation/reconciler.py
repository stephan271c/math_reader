"""One deterministic TeX/LLM/OCR reconciliation operation."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import PurePosixPath
import re
from typing import Any, cast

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
from doc_processing.references.identity import StructuredTargetIdentity
from doc_processing.statement_span_validation import classify_statement_span_offsets
from doc_processing.text_spans import TextSpan
from doc_processing.tex_source.contracts import (
    ProofOwnershipResolution,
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
    StatementDecision,
    StatementFidelityDecision,
    StatementTextOrigin,
)
from .fidelity import plan_statement_fidelity
from .location import OcrLocationIndex, build_ocr_location_index, locate_ocr_content
from .scoring import has_conflicting_command_evidence


@dataclass(slots=True)
class _LlmRow:
    position: int
    payload: FlattenedStatement
    normalized: PreparedStatementContent
    canonical_type: str | None
    location: CanonicalStatementLocation | None
    tex_index: int | None = None

    @property
    def span(self) -> TextSpan | None:
        return self.location.span if self.location is not None else None


@dataclass(slots=True)
class _TexRow:
    position: int
    statement: TexStatement
    matching_text: str
    normalized: PreparedStatementContent
    decision: StatementDecision
    recovery_span: TextSpan | None = None
    canonical_location: CanonicalStatementLocation | None = None
    insertion_slot: int | None = None
    fidelity_decision: StatementFidelityDecision | None = None
    replacement_text: str | None = None


@dataclass(frozen=True, slots=True)
class _RecoveryEvidence:
    span: TextSpan
    method: str
    scores: ContentMatchScores
    runner_up_score: float | None


@dataclass(frozen=True, slots=True)
class _FuzzyMatchCandidate:
    tex_index: int
    llm_index: int
    scores: ContentMatchScores

    @property
    def score(self) -> float:
        return self.scores.ordered_similarity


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


def _claim_exact_matches(tex_rows: list[_TexRow], llm_rows: list[_LlmRow]) -> None:
    tex_groups: dict[tuple[str, tuple[str, ...]], list[_TexRow]] = defaultdict(list)
    llm_groups: dict[tuple[str, tuple[str, ...]], list[_LlmRow]] = defaultdict(list)
    for row in tex_rows:
        exact_key = row.normalized.exact_key
        if row.decision.decision != "invalid" and exact_key is not None:
            tex_groups[exact_key].append(row)
    for row in llm_rows:
        exact_key = row.normalized.exact_key
        if exact_key is not None:
            llm_groups[exact_key].append(row)
    for exact_key, tex_candidates in tex_groups.items():
        llm_candidates = llm_groups.get(exact_key, [])
        if len(tex_candidates) == 1 and len(llm_candidates) == 1:
            tex = tex_candidates[0]
            llm = llm_candidates[0]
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
            continue
        if tex_candidates and llm_candidates:
            for tex in tex_candidates:
                tex.decision = replace(
                    tex.decision,
                    decision="ambiguous",
                    method="exact",
                    score=1.0,
                    reason="repeated exact content is not a mutual singleton",
                )


def _unique_best(
    candidates: list[_FuzzyMatchCandidate],
) -> _FuzzyMatchCandidate | None:
    ordered = sorted(
        candidates,
        key=lambda candidate: (
            -candidate.score,
            candidate.tex_index,
            candidate.llm_index,
        ),
    )
    if len(ordered) > 1 and ordered[0].score == ordered[1].score:
        return None
    return ordered[0]


def _claim_fuzzy_matches(
    tex_rows: list[_TexRow], llm_rows: list[_LlmRow], policy: ReconciliationPolicy
) -> None:
    by_tex: dict[int, list[_FuzzyMatchCandidate]] = defaultdict(list)
    by_llm: dict[int, list[_FuzzyMatchCandidate]] = defaultdict(list)
    for tex in tex_rows:
        if tex.decision.decision != "unmatched" or tex.decision.method == "exact":
            continue
        for llm in llm_rows:
            if llm.tex_index is not None:
                continue
            if has_conflicting_command_evidence(tex.normalized, llm.normalized):
                continue
            scores = score_content(tex.normalized, llm.normalized)
            if not policy.duplicate_gate.accepts(scores):
                continue
            candidate = _FuzzyMatchCandidate(tex.position, llm.position, scores)
            by_tex[tex.position].append(candidate)
            by_llm[llm.position].append(candidate)

    tex_best = {
        tex_index: _unique_best(candidates) for tex_index, candidates in by_tex.items()
    }
    llm_best = {
        llm_index: _unique_best(candidates) for llm_index, candidates in by_llm.items()
    }
    for tex_index, options in sorted(by_tex.items()):
        tex = tex_rows[tex_index]
        best = tex_best[tex_index]
        ranked = sorted(options, key=lambda candidate: candidate.score, reverse=True)
        if best is None:
            tex.decision = replace(
                tex.decision,
                decision="ambiguous",
                method="fuzzy",
                score=ranked[0].score,
                runner_up_score=ranked[1].score,
                reason="fuzzy candidates have an exact best-score tie",
            )
            continue
        if llm_best[best.llm_index] != best:
            tex.decision = replace(
                tex.decision,
                decision="ambiguous",
                method="fuzzy",
                scores=best.scores,
                score=best.score,
                runner_up_score=ranked[1].score if len(ranked) > 1 else None,
                reason="best fuzzy candidate is not reciprocal",
            )
            continue
        llm = llm_rows[best.llm_index]
        llm.tex_index = tex_index
        tex.canonical_location = llm.location
        tex.decision = replace(
            tex.decision,
            decision="matched",
            llm_index=best.llm_index,
            method="fuzzy",
            scores=best.scores,
            score=best.score,
            runner_up_score=ranked[1].score if len(ranked) > 1 else None,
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
                if decision.reason == "ambiguous_tie"
                else "unmatched",
                method="recovery",
                scores=decision.best.scores if decision.best else None,
                score=(
                    decision.best.scores.ordered_similarity if decision.best else None
                ),
                runner_up_score=(
                    decision.runner_up.scores.ordered_similarity
                    if decision.runner_up
                    else None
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
                score=decision.accepted.scores.ordered_similarity,
                reason="OCR recovery is under an incompatible statement heading",
            )
            continue
        if llm_span_index.overlaps(span):
            row.decision = replace(
                row.decision,
                decision="ambiguous",
                method="recovery",
                scores=decision.accepted.scores,
                score=decision.accepted.scores.ordered_similarity,
                reason="recovery span overlaps finalized statement content",
            )
            continue
        proposed[row.position] = _RecoveryEvidence(
            span,
            candidate.method,
            decision.accepted.scores,
            (
                decision.runner_up.scores.ordered_similarity
                if decision.runner_up
                else None
            ),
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
        row.canonical_location = CanonicalStatementLocation.admit(
            location=LocatedSpan(
                source_span=None,
                document_span=(evidence.span.start, evidence.span.end),
                location_method="exact_raw",
                start_evidence="raw_exact",
                end_evidence="raw_exact",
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
            method=f"recovery:{evidence.method}",
            scores=evidence.scores,
            score=evidence.scores.ordered_similarity,
            runner_up_score=evidence.runner_up_score,
            markdown_start_offset=evidence.span.start,
            markdown_end_offset=evidence.span.end,
            reason=None,
        )


def _fidelity_search_bounds(
    llm_rows: Sequence[_LlmRow],
    llm_index: int,
    markdown_length: int,
) -> tuple[int, int]:
    previous = next(
        (row.span for row in reversed(llm_rows[:llm_index]) if row.span is not None),
        None,
    )
    following = next(
        (row.span for row in llm_rows[llm_index + 1 :] if row.span is not None),
        None,
    )
    start = previous.end if previous is not None else 0
    end = following.start if following is not None else markdown_length
    current = llm_rows[llm_index].span
    if start >= end or (
        current is not None and not (start <= current.start < current.end <= end)
    ):
        raise ValueError("admitted LLM statement locations contradict statement order")
    return start, end


def _plan_fidelity(
    *,
    tex_rows: list[_TexRow],
    llm_rows: list[_LlmRow],
    tex_result: TexExtractionResult,
    markdown_text: str,
    source_trusted: bool,
    policy: ReconciliationPolicy,
    location_index: OcrLocationIndex,
) -> None:
    assert tex_result.source_tree_hash is not None
    for row in tex_rows:
        llm_index = row.decision.llm_index
        if row.decision.decision != "matched" or llm_index is None:
            continue
        llm = llm_rows[llm_index]
        start, end = _fidelity_search_bounds(
            llm_rows,
            llm_index,
            len(markdown_text),
        )
        proposal = plan_statement_fidelity(
            tex_index=row.position,
            statement=row.statement,
            identity_text=row.matching_text,
            projection=tex_result.statement_display_projections.get(
                row.statement.tex_id
            ),
            llm=llm.payload,
            llm_location=llm.location,
            other_llm_spans=tuple(
                other.span
                for other in llm_rows
                if other.position != llm_index and other.span is not None
            ),
            other_record_texts=tuple(
                text
                for other in llm_rows
                if other.position != llm_index
                for text in (other.payload.statement, other.payload.proof)
                if isinstance(text, str) and text.strip()
            ),
            markdown_text=markdown_text,
            search_start=start,
            search_end=end,
            source_tree_hash=tex_result.source_tree_hash,
            source_trusted=source_trusted,
            repair_enabled=policy.automatic_fidelity_repair_enabled,
            policy=policy,
            location_index=location_index,
        )
        row.fidelity_decision = proposal.decision
        row.replacement_text = proposal.replacement_text
        if proposal.decision.action == "replace_from_ocr":
            assert proposal.canonical_location is not None
            row.canonical_location = proposal.canonical_location
        elif proposal.decision.action == "replace_from_tex":
            row.canonical_location = None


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


def _explicit_ocr_author_label(
    markdown_text: str,
    *,
    location: CanonicalStatementLocation | None,
    statement_type: str | None,
    location_index: OcrLocationIndex,
) -> str | None:
    """Read a label only from the structural text immediately before a body."""

    if location is None or statement_type is None:
        return None
    heading = location_index.preceding_heading(location.span.start)
    if (
        heading is not None
        and heading.kind == "statement"
        and heading.label is not None
        and normalize_type(heading.statement_type) == normalize_type(statement_type)
        and heading.body_start <= location.span.start
    ):
        return heading.label

    prefix = markdown_text[max(0, location.span.start - 600) : location.span.start]
    stripped = prefix.rstrip()
    if not stripped:
        return None
    escaped_type = re.escape(statement_type)
    label_pattern = r"(?P<label>[A-Za-z]?\d+(?:\.\d+)*)"
    structural_lead_in = re.search(
        rf"\b(?:formalized|presented|stated|given|described|summarized)\s+"
        rf"(?:as|in)\s+(?:the\s+)?{escaped_type}\s+{label_pattern}"
        r"\s*[.:]?\s*$",
        stripped,
        flags=re.IGNORECASE,
    )
    return structural_lead_in.group("label") if structural_lead_in is not None else None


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
            origins.append("ocr")
        if slot < len(llm_rows):
            llm = llm_rows[slot]
            payload = llm.payload.to_payload()
            payload["index"] = len(statements)
            llm_to_final[llm.position] = len(statements)
            if normalize_label_canonical(payload.get("author_label")) is None:
                ocr_label = _explicit_ocr_author_label(
                    markdown_text,
                    location=llm.location,
                    statement_type=llm.canonical_type,
                    location_index=location_index,
                )
                if ocr_label is not None:
                    payload["author_label"] = ocr_label
            if llm.tex_index is not None:
                tex_row = tex_rows[llm.tex_index]
                mapping[llm.tex_index] = len(statements)
                payload["type"] = tex_row.statement.canonical_type.title()
                if (
                    normalize_label_canonical(payload.get("author_label")) is None
                    and normalize_label_canonical(tex_row.statement.display_number)
                    is not None
                ):
                    # A matched TeX environment is structural identity evidence.
                    # Fill only an omitted visible label; never synthesize from
                    # the generated system number or overwrite an extracted label.
                    assert tex_row.statement.display_number is not None
                    payload["author_label"] = tex_row.statement.display_number.strip()
                if tex_row.replacement_text is not None:
                    payload["statement"] = tex_row.replacement_text
                    payload["equations"] = []
                if tex_row.canonical_location is not None:
                    locations[len(statements)] = tex_row.canonical_location
                if tex_row.fidelity_decision is None:
                    raise ValueError("matched statement has no fidelity decision")
                origin = tex_row.fidelity_decision.final_text_origin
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
    return finalized, origins, mapping, locations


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
) -> tuple[list[ProofDecision], list[ReconciledStatementPayload]]:
    decisions: list[ProofDecision] = []
    finalized_span_index = _SpanIndex.build(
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
    tex_source_trusted: bool = False,
) -> ReconciliationResult:
    """Match admitted LLM locations, recover TeX, and attach proofs."""

    selected_policy = policy or ReconciliationPolicy()
    llm_rows = _llm_rows(
        statements,
        locations=llm_locations,
    )
    location_index = build_ocr_location_index(markdown_text)
    if tex_result is None or tex_result.status not in {"available", "partial"}:
        union, origins, _, statement_locations = _build_union(
            [], llm_rows, markdown_text, False, location_index
        )
        return ReconciliationResult(
            statements=tuple(union),
            statement_text_origins=tuple(origins),
            tex_to_final_index=(),
            statement_decisions=(),
            fidelity_decisions=(),
            proof_decisions=(),
            diagnostics=tuple(diagnostics),
            statement_locations=tuple(sorted(statement_locations.items())),
        )

    matching_projection = build_rendered_tex_matching_projection(tex_result)
    tex_rows: list[_TexRow] = []
    for index, statement in enumerate(tex_result.statements):
        matching_text = matching_projection.statement_text(statement)
        normalized = PreparedStatementContent.from_text(matching_text)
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
    _plan_fidelity(
        tex_rows=tex_rows,
        llm_rows=llm_rows,
        tex_result=tex_result,
        markdown_text=markdown_text,
        source_trusted=tex_source_trusted,
        policy=selected_policy,
        location_index=location_index,
    )
    _plan_recoveries(tex_rows, llm_rows, markdown_text, selected_policy, location_index)
    union, origins, mapping, statement_locations = _build_union(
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
    )
    final_decisions = [
        replace(row.decision, final_index=mapping.get(row.position)) for row in tex_rows
    ]
    final_fidelity_decisions = [
        replace(
            row.fidelity_decision,
            final_index=mapping.get(row.position),
        )
        for row in tex_rows
        if row.fidelity_decision is not None
    ]
    return ReconciliationResult(
        statements=tuple(union),
        statement_text_origins=tuple(origins),
        tex_to_final_index=tuple(sorted(mapping.items())),
        statement_decisions=tuple(final_decisions),
        fidelity_decisions=tuple(final_fidelity_decisions),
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
    tex_source_trusted: bool = False,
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
        tex_source_trusted=tex_source_trusted,
    )


def _reconcile_admitted_statements(
    statements: Sequence[FlattenedStatement],
    *,
    markdown_text: str,
    tex_result: TexExtractionResult | None,
    llm_locations: Mapping[int, CanonicalStatementLocation | None],
    policy: ReconciliationPolicy | None = None,
    tex_source_trusted: bool = False,
) -> ReconciliationResult:
    """Reconcile locations already admitted by the live extraction boundary."""

    return _reconcile_statements(
        statements,
        markdown_text=markdown_text,
        tex_result=tex_result,
        llm_locations=llm_locations,
        diagnostics=(),
        policy=policy,
        tex_source_trusted=tex_source_trusted,
    )


__all__ = ["reconcile_statements"]
