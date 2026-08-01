"""Joint, best-effort statement location with explicit boundary evidence."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import math
from typing import Literal, Self, TypedDict

from doc_processing.matching.evidence import TokenEvidence, collect_token_evidence
from doc_processing.matching.normalization import (
    STATEMENT_OFFSET_PROFILE_ID,
    StatementOffsetTokens,
)
from doc_processing.matching.tokens import find_token_sequence_matches
from doc_processing.statement_location_contracts import (
    BOUNDARY_EVIDENCE_VALUES,
    SHORT_MISMATCH_UNBOUNDED_ANOMALY,
    STATEMENT_LOCATION_METHODS,
    STATEMENT_LOCATION_POLICY_ID,
    BoundaryEvidence,
    StatementLocationMethod,
    is_best_effort_highlight_eligible,
)
from doc_processing.statement_span_validation import (
    StatementSpanValidation,
    classify_statement_span_offsets,
)
from doc_processing.text_spans import TextSpan, clamp_span, trim_text_span

from .extraction_runner import ExtractionPart
from .statement_offsets import (
    StatementRecoverySpanMatch,
    enumerate_statement_recovery_span_matches,
)

SHORT_MISMATCH_SOURCE_TOKEN_LIMIT = 20
_STRUCTURAL_BOUNDARY_EVIDENCE = frozenset(
    {
        "proof_boundary",
        "next_statement",
        "previous_statement",
        "paragraph_boundary",
        "part_boundary",
    }
)


class StatementLocationAuditPayload(TypedDict):
    consumer_eligibility: dict[str, bool]
    content_validation: dict[str, object]
    located_span: dict[str, object]
    normalization_profile_id: str
    policy_id: str
    schema_version: Literal["statement-location-audit-v2"]


@dataclass(frozen=True, slots=True)
class StatementLocationAlternative:
    start: int
    end: int
    method: StatementLocationMethod

    def __post_init__(self) -> None:
        if (
            not isinstance(self.start, int)
            or isinstance(self.start, bool)
            or not isinstance(self.end, int)
            or isinstance(self.end, bool)
            or self.start < 0
            or self.start >= self.end
        ):
            raise ValueError("alternative span must be ordered and non-negative")
        if self.method not in STATEMENT_LOCATION_METHODS or self.method == "unlocated":
            raise ValueError("alternative requires a located method")

    def as_dict(self) -> dict[str, int | str]:
        return {
            "end": self.end,
            "method": self.method,
            "start": self.start,
        }


@dataclass(slots=True, frozen=True)
class LocatedSpan:
    """Best-effort source location; canonical eligibility is a separate decision."""

    source_span: tuple[int, int] | None
    document_span: tuple[int, int] | None
    location_method: StatementLocationMethod = "unlocated"
    start_evidence: BoundaryEvidence = "none"
    end_evidence: BoundaryEvidence = "none"
    structural_bounds: tuple[int, int] | None = None
    token_evidence: TokenEvidence | None = None
    alternatives: tuple[StatementLocationAlternative, ...] = ()
    tie_count: int = 0
    candidate_truncated: bool = False
    anomalies: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.location_method not in STATEMENT_LOCATION_METHODS:
            raise ValueError("unknown statement location method")
        if (
            self.start_evidence not in BOUNDARY_EVIDENCE_VALUES
            or self.end_evidence not in BOUNDARY_EVIDENCE_VALUES
        ):
            raise ValueError("unknown statement boundary evidence")
        for field_name, span in (
            ("source", self.source_span),
            ("document", self.document_span),
        ):
            if span is not None and (
                not isinstance(span, tuple)
                or len(span) != 2
                or any(
                    not isinstance(value, int) or isinstance(value, bool)
                    for value in span
                )
                or span[0] < 0
                or span[0] >= span[1]
            ):
                raise ValueError(f"{field_name} span must be ordered and non-negative")
        if self.structural_bounds is not None:
            if (
                not isinstance(self.structural_bounds, tuple)
                or len(self.structural_bounds) != 2
                or any(
                    not isinstance(value, int) or isinstance(value, bool)
                    for value in self.structural_bounds
                )
                or self.structural_bounds[0] < 0
                or self.structural_bounds[0] > self.structural_bounds[1]
            ):
                raise ValueError("structural bounds must be ordered and non-negative")
        if self.source_span is not None and self.document_span is None:
            raise ValueError("source span requires a document span")
        if self.location_method == "unlocated":
            if self.document_span is not None:
                raise ValueError("unlocated result cannot carry a document span")
            if self.start_evidence != "none" or self.end_evidence != "none":
                raise ValueError("unlocated result cannot carry boundary evidence")
        elif self.document_span is None:
            raise ValueError("located result requires a document span")
        if self.structural_bounds is not None and self.document_span is not None:
            if not (
                self.structural_bounds[0]
                <= self.document_span[0]
                < self.document_span[1]
                <= self.structural_bounds[1]
            ):
                raise ValueError("structural bounds must contain the document span")
        if self.token_evidence is not None and not isinstance(
            self.token_evidence, TokenEvidence
        ):
            raise ValueError("token evidence must use the typed TokenEvidence model")
        if not isinstance(self.alternatives, tuple) or any(
            not isinstance(alternative, StatementLocationAlternative)
            for alternative in self.alternatives
        ):
            raise ValueError("location alternatives must be typed alternatives")
        if (
            not isinstance(self.tie_count, int)
            or isinstance(self.tie_count, bool)
            or self.tie_count < 0
        ):
            raise ValueError("location tie count must be a non-negative integer")
        if not isinstance(self.candidate_truncated, bool):
            raise ValueError("candidate truncated flag must be boolean")
        if len(set(self.anomalies)) != len(self.anomalies) or any(
            not isinstance(anomaly, str) or not anomaly for anomaly in self.anomalies
        ):
            raise ValueError("location anomalies must be unique non-empty strings")

    @property
    def is_prefix_fallback(self) -> bool:
        """Whether the retained method has only a partial/bounded boundary."""
        return self.location_method in {"bounded_one_sided", "weak_interval"}

    @property
    def source_token_count(self) -> int:
        return self.token_evidence.source_token_count if self.token_evidence else 0

    @property
    def matched_ordered_tokens(self) -> int:
        return self.token_evidence.ordered_match_count if self.token_evidence else 0

    @property
    def missing_source_tokens(self) -> int:
        return self.token_evidence.edits.deletions if self.token_evidence else 0

    @property
    def unexplained_markdown_tokens(self) -> int:
        return self.token_evidence.edits.insertions if self.token_evidence else 0

    @property
    def edit_count(self) -> int:
        if self.token_evidence is None:
            return 0
        edits = self.token_evidence.edits
        return edits.insertions + edits.deletions + edits.substitutions

    @property
    def best_effort_eligible(self) -> bool:
        return is_best_effort_highlight_eligible(
            span_present=self.document_span is not None,
            method=self.location_method,
            anomalies=self.anomalies,
        )

    def as_location_dict(self) -> dict[str, object]:
        return {
            "alternatives": [item.as_dict() for item in self.alternatives],
            "anomalies": list(self.anomalies),
            "candidate_truncated": self.candidate_truncated,
            "diagnostics": {
                "edit_count": self.edit_count,
                "matched_ordered_tokens": self.matched_ordered_tokens,
                "missing_source_tokens": self.missing_source_tokens,
                "source_token_count": self.source_token_count,
                "unexplained_markdown_tokens": self.unexplained_markdown_tokens,
            },
            "end": self.document_span[1] if self.document_span else None,
            "end_evidence": self.end_evidence,
            "location_method": self.location_method,
            "start": self.document_span[0] if self.document_span else None,
            "start_evidence": self.start_evidence,
            "structural_bounds": (
                {
                    "start": self.structural_bounds[0],
                    "end": self.structural_bounds[1],
                }
                if self.structural_bounds is not None
                else None
            ),
            "tie_count": self.tie_count,
        }


@dataclass(frozen=True, slots=True)
class CanonicalStatementLocation:
    """A producer-admitted statement location safe for canonical consumers.

    ``LocatedSpan`` remains the sole owner of tuple offsets.  The projections
    here make the admitted document and optional source spans available as the
    shared ``TextSpan`` value type.
    """

    location: LocatedSpan
    validation: StatementSpanValidation

    def __post_init__(self) -> None:
        if not statement_location_is_canonical(self.location, self.validation):
            raise ValueError(
                "canonical statement location requires an accepted canonical span"
            )

    @classmethod
    def admit(
        cls,
        location: LocatedSpan,
        validation: StatementSpanValidation,
    ) -> Self | None:
        if not statement_location_is_canonical(location, validation):
            return None
        return cls(location=location, validation=validation)

    @classmethod
    def from_exact_document_span(
        cls,
        markdown_text: str,
        span: TextSpan,
        *,
        anomalies: tuple[str, ...] = (),
    ) -> Self:
        """Admit one internally bounded exact slice of a Markdown document."""

        if not isinstance(span, TextSpan):
            raise TypeError("exact document span must use TextSpan")
        if span.start < 0 or span.start >= span.end:
            raise ValueError("exact document span must be non-empty and ordered")
        if span.end > len(markdown_text):
            raise ValueError("exact document span is outside the Markdown buffer")
        location = LocatedSpan(
            source_span=None,
            document_span=(span.start, span.end),
            location_method="exact_raw",
            start_evidence="raw_exact",
            end_evidence="raw_exact",
            anomalies=anomalies,
        )
        validation = classify_statement_span_offsets(
            document_markdown=markdown_text,
            statement_text=markdown_text[span.start : span.end],
            start=span.start,
            end=span.end,
        )
        admitted = cls.admit(location, validation)
        if admitted is None:
            raise ValueError("exact document span could not be admitted canonically")
        return admitted

    @property
    def span(self) -> TextSpan:
        document_span = self.location.document_span
        if document_span is None:  # Protected by admission; narrows for typing.
            raise AssertionError("canonical location lost its document span")
        return TextSpan(*document_span)

    @property
    def source_span(self) -> TextSpan | None:
        source_span = self.location.source_span
        return TextSpan(*source_span) if source_span is not None else None


@dataclass(frozen=True, slots=True)
class StatementLocationRequest:
    statement_text: str
    extraction_part: ExtractionPart | None
    proof_text: str | None = None


@dataclass(frozen=True, slots=True)
class _LocationCandidate:
    source_span: tuple[int, int]
    document_span: tuple[int, int]
    method: StatementLocationMethod
    start_evidence: BoundaryEvidence
    end_evidence: BoundaryEvidence
    token_evidence: TokenEvidence
    strategy: str

    @property
    def is_prefix_fallback(self) -> bool:
        return self.method in {"bounded_one_sided", "weak_interval"}


_METHOD_RANK = {
    "exact_raw": 5,
    "exact_normalized": 4,
    "aligned_two_sided": 3,
    "bounded_one_sided": 2,
    "weak_interval": 1,
    "unlocated": 0,
}
_MAX_APPROXIMATE_CANDIDATES = 256


class ExtractionSpanMismatchError(ValueError):
    """Raised when part-scoped extracted text resolves outside its source chunk."""


def _scope(
    request: StatementLocationRequest,
    document_markdown: str,
) -> tuple[str, int, int, int]:
    part = request.extraction_part
    if part is None:
        return document_markdown, 0, 0, len(document_markdown)
    return part.source_text, part.source_start, part.source_start, part.source_end


def _boundary_evidence_for_strategy(
    strategy: str,
) -> tuple[BoundaryEvidence, BoundaryEvidence, StatementLocationMethod]:
    if strategy == "direct":
        return "raw_exact", "raw_exact", "exact_raw"
    if strategy == "case_insensitive_direct":
        return (
            "case_insensitive_exact",
            "case_insensitive_exact",
            "exact_normalized",
        )
    if strategy == "compact_whitespace":
        return "whitespace_exact", "whitespace_exact", "exact_normalized"
    if strategy == "normalized_full":
        return "normalized_token", "normalized_token", "exact_normalized"
    return "prefix_anchor", "matched_interval", "weak_interval"


def _candidate_from_match(
    match: StatementRecoverySpanMatch,
    *,
    source_text: str,
    source_base: int,
    statement_profile: StatementOffsetTokens,
) -> _LocationCandidate:
    start, end = match.span
    candidate_profile = StatementOffsetTokens.from_text(source_text[start:end])
    start_evidence, end_evidence, method = _boundary_evidence_for_strategy(
        match.strategy
    )
    return _LocationCandidate(
        source_span=(start, end),
        document_span=(source_base + start, source_base + end),
        method=method,
        start_evidence=start_evidence,
        end_evidence=end_evidence,
        token_evidence=collect_token_evidence(
            statement_profile.values,
            candidate_profile.values,
        ),
        strategy=match.strategy,
    )


def _two_sided_candidates(
    *,
    source_text: str,
    source_base: int,
    statement_profile: StatementOffsetTokens,
) -> list[_LocationCandidate]:
    source_profile = StatementOffsetTokens.from_text(source_text)
    source_values = source_profile.values
    statement_values = statement_profile.values
    if len(statement_values) < 7 or not source_values:
        return []

    candidates: list[_LocationCandidate] = []
    for anchor_count in (8, 6, 4, 3):
        if len(statement_values) < anchor_count * 2 + 1:
            continue
        prefix = statement_values[:anchor_count]
        suffix = statement_values[-anchor_count:]
        prefix_matches = find_token_sequence_matches(source_values, prefix)
        suffix_matches = find_token_sequence_matches(source_values, suffix)
        for prefix_start, prefix_end in prefix_matches:
            for suffix_start, suffix_end in suffix_matches:
                if suffix_start < prefix_end:
                    continue
                candidate_count = suffix_end - prefix_start
                if candidate_count > len(statement_values) * 3 + 24:
                    continue
                raw_start = source_profile.tokens[prefix_start].raw_start
                raw_end = source_profile.tokens[suffix_end - 1].raw_end
                evidence = collect_token_evidence(
                    statement_values,
                    source_values[prefix_start:suffix_end],
                )
                if evidence.ordered_match_count < max(
                    anchor_count * 2,
                    math.ceil(len(statement_values) * 0.55),
                ):
                    continue
                candidates.append(
                    _LocationCandidate(
                        source_span=(raw_start, raw_end),
                        document_span=(source_base + raw_start, source_base + raw_end),
                        method="aligned_two_sided",
                        start_evidence="prefix_anchor",
                        end_evidence="suffix_anchor",
                        token_evidence=evidence,
                        strategy=f"two_sided_{anchor_count}",
                    )
                )
        if candidates:
            break
    return candidates


def _semi_global_window(
    query: tuple[str, ...],
    candidate: tuple[str, ...],
) -> tuple[int, int] | None:
    """Align the whole query to one candidate substring with free outer edges."""
    if not query or not candidate:
        return None
    # Each cell is (edit cost, negative exact matches, alignment start).
    previous = [(0, 0, index) for index in range(len(candidate) + 1)]
    for query_index, query_value in enumerate(query, start=1):
        current: list[tuple[int, int, int]] = [(query_index * 2, 0, 0)]
        for candidate_index, candidate_value in enumerate(candidate, start=1):
            substitution_cost = int(query_value != candidate_value) * 2
            diagonal = (
                previous[candidate_index - 1][0] + substitution_cost,
                previous[candidate_index - 1][1] - int(substitution_cost == 0),
                previous[candidate_index - 1][2],
            )
            deletion = (
                previous[candidate_index][0] + 2,
                previous[candidate_index][1],
                previous[candidate_index][2],
            )
            insertion = (
                current[candidate_index - 1][0] + 1,
                current[candidate_index - 1][1],
                current[candidate_index - 1][2],
            )
            current.append(min(diagonal, deletion, insertion))
        previous = current

    best_end = min(
        range(1, len(previous)),
        key=lambda end: (
            previous[end][0],
            previous[end][1],
            abs((end - previous[end][2]) - len(query)),
            previous[end][2],
            end,
        ),
    )
    start = previous[best_end][2]
    return (start, best_end) if start < best_end else None


def _semi_global_candidates(
    *,
    source_text: str,
    source_base: int,
    statement_profile: StatementOffsetTokens,
) -> tuple[list[_LocationCandidate], bool]:
    source_profile = StatementOffsetTokens.from_text(source_text)
    source_values = source_profile.values
    query = statement_profile.values
    if len(query) < 3 or not source_values:
        return [], False

    occurrences: dict[str, list[int]] = {}
    for index, value in enumerate(source_values):
        occurrences.setdefault(value, []).append(index)
    anchor_options = [
        (len(occurrences.get(value, ())), query_index, value)
        for query_index, value in enumerate(query)
        if occurrences.get(value)
    ]
    if not anchor_options:
        return [], False
    _count, query_anchor_index, anchor_value = min(anchor_options)
    slack = max(8, len(query) // 2)
    candidates: list[_LocationCandidate] = []
    anchor_indices = occurrences[anchor_value]
    truncated = len(anchor_indices) > _MAX_APPROXIMATE_CANDIDATES
    for anchor_index in anchor_indices[:_MAX_APPROXIMATE_CANDIDATES]:
        window_start = max(0, anchor_index - query_anchor_index - slack)
        window_end = min(
            len(source_values),
            window_start + len(query) * 2 + slack * 2,
        )
        aligned = _semi_global_window(query, source_values[window_start:window_end])
        if aligned is None:
            continue
        token_start = window_start + aligned[0]
        token_end = window_start + aligned[1]
        evidence = collect_token_evidence(query, source_values[token_start:token_end])
        if (
            evidence.ordered_match_count < max(3, math.ceil(len(query) * 0.45))
            or evidence.candidate_precision < 0.30
        ):
            continue
        raw_start = source_profile.tokens[token_start].raw_start
        raw_end = source_profile.tokens[token_end - 1].raw_end
        first_supported = query[0] in source_values[token_start:token_end]
        last_supported = query[-1] in source_values[token_start:token_end]
        method: StatementLocationMethod = (
            "aligned_two_sided"
            if first_supported and last_supported
            else "weak_interval"
        )
        candidates.append(
            _LocationCandidate(
                source_span=(raw_start, raw_end),
                document_span=(source_base + raw_start, source_base + raw_end),
                method=method,
                start_evidence=(
                    "ordered_alignment" if first_supported else "matched_interval"
                ),
                end_evidence=(
                    "ordered_alignment" if last_supported else "matched_interval"
                ),
                token_evidence=evidence,
                strategy="semi_global",
            )
        )
    return candidates, truncated


def _candidate_key(candidate: _LocationCandidate) -> tuple[int, int, int, int, int]:
    evidence = candidate.token_evidence
    total_edits = (
        evidence.edits.deletions
        + evidence.edits.insertions
        + evidence.edits.substitutions
    )
    return (
        _METHOD_RANK[candidate.method],
        -total_edits,
        -evidence.edits.insertions,
        -evidence.edits.substitutions,
        evidence.ordered_match_count,
    )


def _deduplicated_candidates(
    request: StatementLocationRequest,
    document_markdown: str,
) -> tuple[list[_LocationCandidate], bool]:
    source_text, source_base, _scope_start, _scope_end = _scope(
        request, document_markdown
    )
    profile = StatementOffsetTokens.from_text(request.statement_text)
    by_span: dict[tuple[int, int], _LocationCandidate] = {}
    exact_matches = enumerate_statement_recovery_span_matches(
        source_text,
        request.statement_text,
    )
    if request.extraction_part is not None and not any(
        not match.is_prefix_fallback for match in exact_matches
    ):
        document_matches = enumerate_statement_recovery_span_matches(
            document_markdown,
            request.statement_text,
        )
        outside_full = next(
            (
                match
                for match in document_matches
                if not match.is_prefix_fallback
                and not (
                    request.extraction_part.source_start <= match.span[0]
                    and match.span[1] <= request.extraction_part.source_end
                )
            ),
            None,
        )
        if outside_full is not None:
            preview = " ".join(request.statement_text.strip().split())[:120]
            raise ExtractionSpanMismatchError(
                f"Extraction part {request.extraction_part.part_name} "
                f"({request.extraction_part.source_chunk_id}) statement text was not "
                "found in its source chunk but appears in the document at "
                f"{outside_full.span}; preview={preview!r}"
            )
    raw_candidates = [
        _candidate_from_match(
            match,
            source_text=source_text,
            source_base=source_base,
            statement_profile=profile,
        )
        for match in exact_matches
    ]
    semi_global, semi_global_truncated = _semi_global_candidates(
        source_text=source_text,
        source_base=source_base,
        statement_profile=profile,
    )
    approximate = [
        *_two_sided_candidates(
            source_text=source_text,
            source_base=source_base,
            statement_profile=profile,
        ),
        *semi_global,
    ]
    approximate.sort(key=_candidate_key, reverse=True)
    truncated = semi_global_truncated or len(approximate) > _MAX_APPROXIMATE_CANDIDATES
    proof_starts: tuple[int, ...] = ()
    if request.proof_text and request.proof_text.strip():
        proof_starts = tuple(
            sorted(
                {
                    source_base + match.span[0]
                    for match in enumerate_statement_recovery_span_matches(
                        source_text,
                        request.proof_text,
                    )
                    if not match.is_prefix_fallback
                }
            )
        )
    for candidate in [*raw_candidates, *approximate[:_MAX_APPROXIMATE_CANDIDATES]]:
        if any(
            candidate.document_span[0] <= proof_start < candidate.document_span[1]
            for proof_start in proof_starts
        ):
            continue
        previous = by_span.get(candidate.document_span)
        if previous is None or _candidate_key(candidate) > _candidate_key(previous):
            by_span[candidate.document_span] = candidate
    return (
        sorted(
            by_span.values(),
            key=lambda item: (
                item.document_span[0],
                item.document_span[1],
                # Strategy is not location evidence; it is the final stable
                # tie-break when two generator paths produce equal spans.
                item.strategy,
            ),
        ),
        truncated,
    )


def _sequence_key(
    sequence: tuple[_LocationCandidate | None, ...],
) -> tuple[int, ...]:
    """Lexicographic evidence objective, deliberately not a weighted score.

    Exact/raw islands dominate normalized, aligned, bounded, and weak intervals;
    ties prefer fewer explicit edits, more ordered matches, and stable earlier
    offsets. This makes the reason for every monotonic choice inspectable in the
    emitted method and token/edit diagnostics.
    """
    candidates = [candidate for candidate in sequence if candidate is not None]
    counts = {
        method: sum(candidate.method == method for candidate in candidates)
        for method in _METHOD_RANK
    }
    return (
        counts["exact_raw"],
        counts["exact_normalized"],
        counts["aligned_two_sided"],
        counts["bounded_one_sided"],
        counts["weak_interval"],
        -sum(
            item.token_evidence.edits.deletions
            + item.token_evidence.edits.insertions
            + item.token_evidence.edits.substitutions
            for item in candidates
        ),
        -sum(item.token_evidence.edits.deletions for item in candidates),
        -sum(item.token_evidence.edits.insertions for item in candidates),
        -sum(item.token_evidence.edits.substitutions for item in candidates),
        sum(item.token_evidence.ordered_match_count for item in candidates),
        len(candidates),
        -sum(item.document_span[0] for item in candidates),
    )


def _select_monotonic(
    candidates_by_statement: list[list[_LocationCandidate]],
) -> tuple[_LocationCandidate | None, ...]:
    """Anchor strong islands and jointly fill their noncrossing ordered gaps."""

    @lru_cache(maxsize=None)
    def solve(
        statement_index: int,
        next_offset: int,
    ) -> tuple[_LocationCandidate | None, ...]:
        if statement_index >= len(candidates_by_statement):
            return ()
        best = (None,) + solve(statement_index + 1, next_offset)
        best_key = _sequence_key(best)
        for candidate in candidates_by_statement[statement_index]:
            if candidate.document_span[0] < next_offset:
                continue
            sequence = (candidate,) + solve(
                statement_index + 1,
                candidate.document_span[1],
            )
            key = _sequence_key(sequence)
            if key > best_key:
                best = sequence
                best_key = key
        return best

    return solve(0, 0)


def _paragraph_bounds(
    text: str,
    *,
    start: int,
    end: int,
    lower: int,
    upper: int,
) -> tuple[int, int]:
    previous_break = text.rfind("\n\n", lower, start)
    paragraph_start = lower if previous_break < 0 else previous_break + 2
    next_break = text.find("\n\n", end, upper)
    paragraph_end = upper if next_break < 0 else next_break
    trimmed = trim_text_span(text, paragraph_start, paragraph_end)
    if trimmed is not None:
        span = trimmed[0]
        return span.start, span.end
    # Paragraph bounds permit an empty interval; the shared trimming helper
    # intentionally does not. Preserve the prior empty-at-end representation.
    empty_offset = clamp_span(paragraph_start, paragraph_end, len(text)).end
    return empty_offset, empty_offset


def _proof_start(
    request: StatementLocationRequest,
    document_markdown: str,
    *,
    after: int,
    before: int,
) -> int | None:
    if not request.proof_text or not request.proof_text.strip():
        return None
    source_text, source_base, _scope_start, _scope_end = _scope(
        request, document_markdown
    )
    local_after = max(0, after - source_base)
    local_before = max(local_after, before - source_base)
    matches = enumerate_statement_recovery_span_matches(
        source_text,
        request.proof_text,
        start_at=local_after,
        end_at=local_before,
    )
    return source_base + matches[0].span[0] if matches else None


def _complete_structural_boundaries(
    *,
    request: StatementLocationRequest,
    candidate: _LocationCandidate,
    document_markdown: str,
    lower: int,
    upper: int,
) -> _LocationCandidate:
    """Complete weak edges within proof, neighbor, paragraph, and part bounds."""
    start, end = candidate.document_span
    proof_start = _proof_start(
        request,
        document_markdown,
        after=start,
        before=upper,
    )
    hard_upper = min(upper, proof_start) if proof_start is not None else upper
    if end > hard_upper:
        trimmed = trim_text_span(
            document_markdown,
            max(lower, start),
            hard_upper,
        )
        if trimmed is None:
            return candidate
        clipped_span = trimmed[0]
        clipped_start, clipped_end = clipped_span.start, clipped_span.end
        statement_values = StatementOffsetTokens.from_text(
            request.statement_text
        ).values
        clipped_values = StatementOffsetTokens.from_text(
            document_markdown[clipped_start:clipped_end]
        ).values
        source_base = (
            request.extraction_part.source_start if request.extraction_part else 0
        )
        candidate = replace(
            candidate,
            source_span=(clipped_start - source_base, clipped_end - source_base),
            document_span=(clipped_start, clipped_end),
            method="bounded_one_sided",
            end_evidence=(
                "proof_boundary" if proof_start is not None else "next_statement"
            ),
            token_evidence=collect_token_evidence(statement_values, clipped_values),
        )
        start, end = clipped_start, clipped_end
    elif candidate.method == "aligned_two_sided":
        punctuated_end = end
        while (
            punctuated_end < hard_upper
            and not document_markdown[punctuated_end].isalnum()
            and not document_markdown[punctuated_end].isspace()
        ):
            punctuated_end += 1
        if punctuated_end > end:
            source_base = (
                request.extraction_part.source_start if request.extraction_part else 0
            )
            candidate = replace(
                candidate,
                source_span=(start - source_base, punctuated_end - source_base),
                document_span=(start, punctuated_end),
            )
            end = punctuated_end
    paragraph_start, paragraph_end = _paragraph_bounds(
        document_markdown,
        start=start,
        end=end,
        lower=lower,
        upper=hard_upper,
    )

    extend_start = candidate.is_prefix_fallback and paragraph_start < start
    extend_end = candidate.is_prefix_fallback and end < paragraph_end
    # A full query can itself be a trailing/leading LLM omission. Only widen it
    # inside its paragraph, never across a proof, neighbor, or part boundary.
    if not candidate.is_prefix_fallback and candidate.method in {
        "exact_raw",
        "exact_normalized",
    }:
        extend_start = bool(document_markdown[paragraph_start:start].strip())
        extend_end = bool(document_markdown[end:paragraph_end].strip())
    proposed_start = paragraph_start if extend_start else start
    proposed_end = paragraph_end if extend_end else end
    if proposed_start == start and proposed_end == end:
        return candidate

    statement_values = StatementOffsetTokens.from_text(request.statement_text).values
    candidate_values = StatementOffsetTokens.from_text(
        document_markdown[proposed_start:proposed_end]
    ).values
    evidence = collect_token_evidence(statement_values, candidate_values)
    if (
        evidence.ordered_match_count < max(3, math.ceil(len(statement_values) * 0.55))
        or evidence.candidate_precision < 0.40
        or len(candidate_values) > len(statement_values) * 3 + 24
    ):
        return candidate

    source_base = request.extraction_part.source_start if request.extraction_part else 0
    if (
        evidence.candidate_token_count == candidate.token_evidence.candidate_token_count
        and evidence.ordered_match_count == candidate.token_evidence.ordered_match_count
    ):
        # Normalized token spans exclude trailing punctuation. Expanding only
        # across token-free punctuation/whitespace preserves the evidence tier.
        return replace(
            candidate,
            source_span=(proposed_start - source_base, proposed_end - source_base),
            document_span=(proposed_start, proposed_end),
            token_evidence=evidence,
        )

    if extend_start:
        start_evidence: BoundaryEvidence = (
            "previous_statement"
            if paragraph_start == lower and lower > 0
            else "paragraph_boundary"
        )
    else:
        start_evidence = candidate.start_evidence
    if extend_end:
        reaches_proof = (
            proof_start is not None
            and not document_markdown[paragraph_end:proof_start].strip()
        )
        reaches_upper = not document_markdown[paragraph_end:upper].strip()
        if reaches_proof:
            end_evidence: BoundaryEvidence = "proof_boundary"
        elif reaches_upper:
            end_evidence = (
                "next_statement" if upper < len(document_markdown) else "part_boundary"
            )
        else:
            end_evidence = "paragraph_boundary"
    else:
        end_evidence = candidate.end_evidence
    return replace(
        candidate,
        source_span=(proposed_start - source_base, proposed_end - source_base),
        document_span=(proposed_start, proposed_end),
        method="bounded_one_sided",
        start_evidence=start_evidence,
        end_evidence=end_evidence,
        token_evidence=evidence,
    )


def _located_from_candidate(
    candidate: _LocationCandidate | None,
    *,
    structural_bounds: tuple[int, int],
    alternatives: tuple[StatementLocationAlternative, ...],
    tie_count: int,
    candidate_truncated: bool,
) -> LocatedSpan:
    if candidate is None:
        return LocatedSpan(
            source_span=None,
            document_span=None,
            structural_bounds=structural_bounds,
            alternatives=alternatives,
            tie_count=tie_count,
            candidate_truncated=candidate_truncated,
        )
    evidence = candidate.token_evidence
    return LocatedSpan(
        source_span=candidate.source_span,
        document_span=candidate.document_span,
        location_method=candidate.method,
        start_evidence=candidate.start_evidence,
        end_evidence=candidate.end_evidence,
        structural_bounds=structural_bounds,
        token_evidence=evidence,
        alternatives=alternatives,
        tie_count=tie_count,
        candidate_truncated=candidate_truncated,
    )


def locate_statement_spans_joint(
    requests: list[StatementLocationRequest],
    *,
    document_markdown: str,
) -> list[LocatedSpan]:
    """Choose noncrossing statement occurrences jointly in document order."""
    candidate_results = [
        _deduplicated_candidates(request, document_markdown) for request in requests
    ]
    candidates_by_statement = [result[0] for result in candidate_results]
    selected = list(_select_monotonic(candidates_by_statement))

    completed: list[_LocationCandidate | None] = list(selected)
    for index, candidate in enumerate(selected):
        if candidate is None:
            continue
        request = requests[index]
        _source_text, _source_base, scope_start, scope_end = _scope(
            request, document_markdown
        )
        previous_end = next(
            (
                item.document_span[1]
                for item in reversed(completed[:index])
                if item is not None
            ),
            scope_start,
        )
        next_start = next(
            (
                item.document_span[0]
                for item in selected[index + 1 :]
                if item is not None
            ),
            scope_end,
        )
        lower = max(scope_start, previous_end)
        upper = min(scope_end, next_start)
        completed[index] = _complete_structural_boundaries(
            request=request,
            candidate=candidate,
            document_markdown=document_markdown,
            lower=lower,
            upper=upper,
        )

    output: list[LocatedSpan] = []
    for index, (request, candidate) in enumerate(zip(requests, completed, strict=True)):
        _source_text, _source_base, scope_start, scope_end = _scope(
            request, document_markdown
        )
        candidates = candidates_by_statement[index]
        ordered = sorted(candidates, key=_candidate_key, reverse=True)
        alternatives = tuple(
            StatementLocationAlternative(
                start=item.document_span[0],
                end=item.document_span[1],
                method=item.method,
            )
            for item in ordered
            if candidate is None or item.document_span != candidate.document_span
        )[:5]
        selected_key = _candidate_key(candidate) if candidate is not None else None
        tie_count = (
            sum(_candidate_key(item) == selected_key for item in candidates)
            if selected_key is not None
            else 0
        )
        output.append(
            _located_from_candidate(
                candidate,
                structural_bounds=(scope_start, scope_end),
                alternatives=alternatives,
                tie_count=tie_count,
                candidate_truncated=candidate_results[index][1],
            )
        )
    return output


def content_validation_payload(
    validation: StatementSpanValidation,
) -> dict[str, object]:
    if validation.kind == "exact":
        classification = "exact"
    elif validation.kind == "compact_whitespace":
        classification = "normalized"
    elif validation.kind == "fuzzy":
        classification = "near_equivalent"
    elif validation.kind == "partial":
        classification = "partial"
    elif validation.kind == "invalid_offsets":
        classification = "omitted"
    elif validation.len_ratio is not None and validation.len_ratio > 1.0:
        classification = "over_wide"
    else:
        classification = "mismatch"
    return {
        "accepted": validation.accepted,
        "candidate_precision": validation.token_precision,
        "character_similarity": validation.char_similarity,
        "classification": classification,
        "length_ratio": validation.len_ratio,
        "reason": validation.reason,
        "source_recall": validation.token_recall,
        "strict_validation_kind": validation.kind,
    }


def statement_location_is_canonical(
    location: LocatedSpan,
    validation: StatementSpanValidation,
) -> bool:
    return (
        location.document_span is not None
        and location.location_method
        in {"exact_raw", "exact_normalized", "aligned_two_sided"}
        and validation.accepted
    )


def apply_statement_highlight_safety_guard(
    location: LocatedSpan,
    validation: StatementSpanValidation,
) -> LocatedSpan:
    """Persist the reviewed statement-only guard without discarding evidence."""

    has_structural_boundary = bool(
        {location.start_evidence, location.end_evidence} & _STRUCTURAL_BOUNDARY_EVIDENCE
    )
    unsafe = (
        location.token_evidence is not None
        and location.source_token_count <= SHORT_MISMATCH_SOURCE_TOKEN_LIMIT
        and validation.kind == "mismatch"
        and not has_structural_boundary
    )
    anomalies = set(location.anomalies)
    if unsafe:
        anomalies.add(SHORT_MISMATCH_UNBOUNDED_ANOMALY)
    if anomalies == set(location.anomalies):
        return location
    return replace(location, anomalies=tuple(sorted(anomalies)))


def statement_location_audit_payload(
    location: LocatedSpan,
    validation: StatementSpanValidation,
    *,
    highlight_scope: Literal["statement", "proof"] = "statement",
) -> StatementLocationAuditPayload:
    if highlight_scope == "statement":
        location = apply_statement_highlight_safety_guard(location, validation)
    return {
        "consumer_eligibility": {
            "best_effort_highlight": location.best_effort_eligible,
            "canonical_offsets": statement_location_is_canonical(location, validation),
        },
        "content_validation": content_validation_payload(validation),
        "located_span": location.as_location_dict(),
        "normalization_profile_id": STATEMENT_OFFSET_PROFILE_ID,
        "policy_id": STATEMENT_LOCATION_POLICY_ID,
        "schema_version": "statement-location-audit-v2",
    }


__all__ = [
    "CanonicalStatementLocation",
    "SHORT_MISMATCH_SOURCE_TOKEN_LIMIT",
    "SHORT_MISMATCH_UNBOUNDED_ANOMALY",
    "STATEMENT_LOCATION_POLICY_ID",
    "ExtractionSpanMismatchError",
    "LocatedSpan",
    "StatementLocationAlternative",
    "StatementLocationAuditPayload",
    "StatementLocationRequest",
    "apply_statement_highlight_safety_guard",
    "content_validation_payload",
    "locate_statement_spans_joint",
    "statement_location_audit_payload",
    "statement_location_is_canonical",
]
