"""Joint, best-effort statement location with explicit boundary evidence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
import math
import re
from typing import Literal, Self, TypedDict

from doc_processing.latex_utils.references.normalization import normalize_type
from doc_processing.matching.evidence import TokenEvidence, collect_token_evidence
from doc_processing.matching.normalization import STATEMENT_OFFSET_PROFILE_ID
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
from .prepared_statement_search import (
    PreparedStatementSearchContext,
    PreparedStatementSearchQuery,
    PreparedStatementSearchScope,
)
from .statement_offsets import (
    StatementRecoverySpanMatch,
    enumerate_full_exact_span_matches,
    enumerate_light_exact_span_matches,
    enumerate_offset_token_exact_span_matches,
    enumerate_prefix_recovery_span_matches,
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
class StatementRowLocationResult:
    """Pipeline-owned location evidence for one extracted statement row.

    The prepared scope is retained by identity so later stages can reuse its
    projections and indexes.  A canonical projection, when present, must be a
    projection of this result's exact selected location and validation objects.
    """

    statement_text: str
    location: LocatedSpan
    validation: StatementSpanValidation
    canonical_location: CanonicalStatementLocation | None
    prepared_scope: PreparedStatementSearchScope
    proof_occurrence_spans: tuple[tuple[int, int], ...] = ()
    proof_global_occurrence_count: int = 0
    abstention_reason: str | None = None
    proof_text: str | None = None
    proof_location: LocatedSpan | None = None
    preceding_statement_end: int | None = None
    next_statement_start: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.statement_text, str):
            raise TypeError("statement text must be a string")
        if not isinstance(self.location, LocatedSpan):
            raise TypeError("row location must use LocatedSpan")
        if not isinstance(self.validation, StatementSpanValidation):
            raise TypeError("row validation must use StatementSpanValidation")
        if not isinstance(self.prepared_scope, PreparedStatementSearchScope):
            raise TypeError("row prepared scope must use PreparedStatementSearchScope")
        if self.canonical_location is not None:
            if not isinstance(self.canonical_location, CanonicalStatementLocation):
                raise TypeError(
                    "canonical row location must use CanonicalStatementLocation"
                )
            if (
                self.canonical_location.location is not self.location
                or self.canonical_location.validation is not self.validation
            ):
                raise ValueError(
                    "canonical row location must project the selected location "
                    "and validation"
                )
        elif statement_location_is_canonical(self.location, self.validation):
            raise ValueError(
                "canonical selected location requires a canonical row projection"
            )

        if not isinstance(self.proof_occurrence_spans, tuple):
            raise TypeError("proof occurrence spans must be a tuple")
        if any(
            not isinstance(span, tuple) or len(span) != 2
            for span in self.proof_occurrence_spans
        ):
            raise ValueError("proof occurrences must be two-endpoint spans")
        if any(
            not isinstance(endpoint, int) or isinstance(endpoint, bool)
            for span in self.proof_occurrence_spans
            for endpoint in span
        ):
            raise ValueError("proof occurrence spans require integer endpoints")
        if (
            tuple(sorted(set(self.proof_occurrence_spans)))
            != self.proof_occurrence_spans
        ):
            raise ValueError("proof occurrence spans must be sorted and unique")
        if any(
            start < self.prepared_scope.document_start
            or start >= end
            or end > self.prepared_scope.document_end
            for start, end in self.proof_occurrence_spans
        ):
            raise ValueError("proof occurrence spans must be inside the prepared scope")
        if (
            not isinstance(self.proof_global_occurrence_count, int)
            or isinstance(self.proof_global_occurrence_count, bool)
            or self.proof_global_occurrence_count < 0
        ):
            raise ValueError("global proof occurrence count must be non-negative")
        if self.abstention_reason is not None and (
            not isinstance(self.abstention_reason, str)
            or not self.abstention_reason.strip()
        ):
            raise ValueError("abstention reason must be a non-empty string")
        if self.proof_text is not None and not isinstance(self.proof_text, str):
            raise TypeError("proof text must be a string or None")
        if self.proof_location is not None and not isinstance(
            self.proof_location, LocatedSpan
        ):
            raise TypeError("proof location must use LocatedSpan")
        for boundary in (self.preceding_statement_end, self.next_statement_start):
            if boundary is not None and (
                not isinstance(boundary, int)
                or isinstance(boundary, bool)
                or boundary < 0
            ):
                raise ValueError("proof boundaries must be non-negative integers")


@dataclass(frozen=True, slots=True)
class StatementLocationRequest:
    statement_text: str
    extraction_part: ExtractionPart | None
    proof_text: str | None = None


@dataclass(slots=True)
class StatementLocationWorkCounters:
    """Deterministic tier work for tests and performance regressions."""

    light_exact_queries: int = 0
    token_exact_queries: int = 0
    structural_queries: int = 0
    fuzzy_queries: int = 0
    semi_global_alignments: int = 0
    proof_light_exact_queries: int = 0
    proof_token_exact_queries: int = 0
    evidence_computations: int = 0
    evidence_cache_hits: int = 0


_EvidenceCache = dict[tuple[int, int, str, int, int], TokenEvidence]


def _cached_token_evidence(
    scope: PreparedStatementSearchScope,
    query: PreparedStatementSearchQuery,
    *,
    raw_start: int,
    raw_end: int,
    cache: _EvidenceCache,
    counters: StatementLocationWorkCounters,
) -> TokenEvidence:
    key = (id(scope), id(query), query.profile_id, raw_start, raw_end)
    cached = cache.get(key)
    if cached is not None:
        counters.evidence_cache_hits += 1
        return cached
    evidence = collect_token_evidence(
        query.token_values,
        scope.token_values_in(raw_start, raw_end),
    )
    cache[key] = evidence
    counters.evidence_computations += 1
    return evidence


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


def _prepared_scope(
    request: StatementLocationRequest,
    document_markdown: str,
    context: PreparedStatementSearchContext,
) -> PreparedStatementSearchScope:
    part = request.extraction_part
    if part is None:
        return context.prepare_scope(
            scope_id="document", raw_text=document_markdown, document_start=0
        )
    return context.prepare_scope(
        scope_id=f"part:{part.part_name}:{part.source_chunk_id}",
        raw_text=part.source_text,
        document_start=part.source_start,
    )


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
    scope: PreparedStatementSearchScope,
    statement_query: PreparedStatementSearchQuery,
    evidence_cache: _EvidenceCache,
    counters: StatementLocationWorkCounters,
) -> _LocationCandidate:
    start, end = match.span
    start_evidence, end_evidence, method = _boundary_evidence_for_strategy(
        match.strategy
    )
    return _LocationCandidate(
        source_span=(start, end),
        document_span=(scope.document_start + start, scope.document_start + end),
        method=method,
        start_evidence=start_evidence,
        end_evidence=end_evidence,
        token_evidence=_cached_token_evidence(
            scope,
            statement_query,
            raw_start=start,
            raw_end=end,
            cache=evidence_cache,
            counters=counters,
        ),
        strategy=match.strategy,
    )


def _two_sided_candidates(
    *,
    scope: PreparedStatementSearchScope,
    statement_query: PreparedStatementSearchQuery,
    raw_start: int = 0,
    raw_end: int | None = None,
    evidence_cache: _EvidenceCache,
    counters: StatementLocationWorkCounters,
) -> list[_LocationCandidate]:
    source_values = scope.token_values
    statement_values = statement_query.token_values
    if len(statement_values) < 7 or not source_values:
        return []
    start_token, end_token = scope.token_range(
        raw_start, len(scope.raw_text) if raw_end is None else raw_end
    )

    candidates: list[_LocationCandidate] = []
    seen_token_spans: set[tuple[int, int]] = set()
    for anchor_count in (8, 6, 4, 3):
        if len(statement_values) < anchor_count * 2 + 1:
            continue
        prefix = statement_values[:anchor_count]
        suffix = statement_values[-anchor_count:]
        prefix_matches = find_token_sequence_matches(
            source_values, prefix, start_token=start_token, end_token=end_token
        )
        suffix_matches = find_token_sequence_matches(
            source_values, suffix, start_token=start_token, end_token=end_token
        )
        for prefix_start, prefix_end in prefix_matches:
            for suffix_start, suffix_end in suffix_matches:
                if suffix_start < prefix_end:
                    continue
                candidate_count = suffix_end - prefix_start
                if candidate_count > len(statement_values) * 3 + 24:
                    continue
                token_span = (prefix_start, suffix_end)
                if token_span in seen_token_spans:
                    continue
                seen_token_spans.add(token_span)
                raw_start, raw_end = scope.raw_span_for_token_range(
                    prefix_start, suffix_end
                )
                evidence = _cached_token_evidence(
                    scope,
                    statement_query,
                    raw_start=raw_start,
                    raw_end=raw_end,
                    cache=evidence_cache,
                    counters=counters,
                )
                if evidence.ordered_match_count < max(
                    anchor_count * 2,
                    math.ceil(len(statement_values) * 0.55),
                ):
                    continue
                candidates.append(
                    _LocationCandidate(
                        source_span=(raw_start, raw_end),
                        document_span=(
                            scope.document_start + raw_start,
                            scope.document_start + raw_end,
                        ),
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
    scope: PreparedStatementSearchScope,
    statement_query: PreparedStatementSearchQuery,
    raw_start: int = 0,
    raw_end: int | None = None,
    counters: StatementLocationWorkCounters | None = None,
    evidence_cache: _EvidenceCache,
) -> tuple[list[_LocationCandidate], bool]:
    source_values = scope.token_values
    query = statement_query.token_values
    if len(query) < 3 or not source_values:
        return [], False
    start_token, end_token = scope.token_range(
        raw_start, len(scope.raw_text) if raw_end is None else raw_end
    )

    anchor_options = [
        (
            len(
                scope.posting_positions(
                    value, start_token=start_token, end_token=end_token
                )
            ),
            query_index,
            value,
        )
        for query_index, value in enumerate(query)
        if scope.posting_positions(value, start_token=start_token, end_token=end_token)
    ]
    if not anchor_options:
        return [], False
    _count, query_anchor_index, anchor_value = min(anchor_options)
    slack = max(8, len(query) // 2)
    candidates: list[_LocationCandidate] = []
    anchor_indices = scope.posting_positions(
        anchor_value, start_token=start_token, end_token=end_token
    )
    truncated = len(anchor_indices) > _MAX_APPROXIMATE_CANDIDATES
    seen_windows: set[tuple[int, int]] = set()
    seen_token_spans: set[tuple[int, int]] = set()
    for anchor_index in anchor_indices[:_MAX_APPROXIMATE_CANDIDATES]:
        window_start = max(start_token, anchor_index - query_anchor_index - slack)
        window_end = min(
            end_token,
            window_start + len(query) * 2 + slack * 2,
        )
        window = (window_start, window_end)
        if window in seen_windows:
            continue
        seen_windows.add(window)
        if counters is not None:
            counters.semi_global_alignments += 1
        aligned = _semi_global_window(query, source_values[window_start:window_end])
        if aligned is None:
            continue
        token_start = window_start + aligned[0]
        token_end = window_start + aligned[1]
        token_span = (token_start, token_end)
        if token_span in seen_token_spans:
            continue
        seen_token_spans.add(token_span)
        assert counters is not None
        raw_start, raw_end = scope.raw_span_for_token_range(token_start, token_end)
        evidence = _cached_token_evidence(
            scope,
            statement_query,
            raw_start=raw_start,
            raw_end=raw_end,
            cache=evidence_cache,
            counters=counters,
        )
        if (
            evidence.ordered_match_count < max(3, math.ceil(len(query) * 0.45))
            or evidence.candidate_precision < 0.30
        ):
            continue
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
                document_span=(
                    scope.document_start + raw_start,
                    scope.document_start + raw_end,
                ),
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


def _proof_occurrence_spans(
    request: StatementLocationRequest,
    scope: PreparedStatementSearchScope,
    *,
    context: PreparedStatementSearchContext,
    counters: StatementLocationWorkCounters,
) -> tuple[tuple[int, int], ...]:
    if not request.proof_text or not request.proof_text.strip():
        return ()
    proof_query = context.prepare_query(request.proof_text)
    counters.proof_light_exact_queries += 1
    counters.proof_token_exact_queries += 1
    return tuple(
        (
            scope.document_start + match.span[0],
            scope.document_start + match.span[1],
        )
        for match in enumerate_full_exact_span_matches(scope, proof_query)
    )


def _deduplicate_candidates(
    matches: list[_LocationCandidate],
    *,
    proof_starts: tuple[int, ...],
) -> list[_LocationCandidate]:
    by_span: dict[tuple[int, int], _LocationCandidate] = {}
    for candidate in matches:
        if any(
            candidate.document_span[0] <= proof_start < candidate.document_span[1]
            for proof_start in proof_starts
        ):
            continue
        previous = by_span.get(candidate.document_span)
        if previous is None or _candidate_key(candidate) > _candidate_key(previous):
            by_span[candidate.document_span] = candidate
    return sorted(
        by_span.values(),
        key=lambda item: (
            item.document_span[0],
            item.document_span[1],
            item.strategy,
        ),
    )


def _candidates_from_matches(
    matches: tuple[StatementRecoverySpanMatch, ...],
    *,
    scope: PreparedStatementSearchScope,
    query: PreparedStatementSearchQuery,
    proof_starts: tuple[int, ...],
    evidence_cache: _EvidenceCache,
    counters: StatementLocationWorkCounters,
) -> list[_LocationCandidate]:
    return _deduplicate_candidates(
        [
            _candidate_from_match(
                match,
                scope=scope,
                statement_query=query,
                evidence_cache=evidence_cache,
                counters=counters,
            )
            for match in matches
        ],
        proof_starts=proof_starts,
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


def _select_monotonic_by_scope(
    candidates_by_statement: list[list[_LocationCandidate]],
    scopes: Sequence[PreparedStatementSearchScope],
) -> tuple[_LocationCandidate | None, ...]:
    """Select monotonically within each originating prepared source scope."""

    selected: list[_LocationCandidate | None] = [
        None for _candidates in candidates_by_statement
    ]
    indices_by_scope: dict[tuple[str, int, int], list[int]] = {}
    for index, scope in enumerate(scopes):
        key = (scope.scope_id, scope.document_start, scope.document_end)
        indices_by_scope.setdefault(key, []).append(index)
    for indices in indices_by_scope.values():
        scoped = _select_monotonic(
            [candidates_by_statement[index] for index in indices]
        )
        for index, candidate in zip(indices, scoped, strict=True):
            selected[index] = candidate
    return tuple(selected)


def _spans_overlap(first: tuple[int, int], second: tuple[int, int]) -> bool:
    return first[0] < second[1] and second[0] < first[1]


def _candidate_is_canonical(
    statement_index: int,
    request: StatementLocationRequest,
    candidate: _LocationCandidate,
    document_markdown: str,
    validation_cache: dict[tuple[int, tuple[int, int]], StatementSpanValidation],
) -> bool:
    location = LocatedSpan(
        source_span=candidate.source_span,
        document_span=candidate.document_span,
        location_method=candidate.method,
        start_evidence=candidate.start_evidence,
        end_evidence=candidate.end_evidence,
        token_evidence=candidate.token_evidence,
    )
    cache_key = (statement_index, candidate.document_span)
    validation = validation_cache.get(cache_key)
    if validation is None:
        validation = classify_statement_span_offsets(
            document_markdown=document_markdown,
            statement_text=request.statement_text,
            start=candidate.document_span[0],
            end=candidate.document_span[1],
        )
        validation_cache[cache_key] = validation
    return statement_location_is_canonical(location, validation)


def _hard_anchors(
    requests: list[StatementLocationRequest],
    candidates_by_statement: list[list[_LocationCandidate]],
    *,
    scopes: Sequence[PreparedStatementSearchScope],
    surfaces: Sequence[object],
    document_markdown: str,
    validation_cache: dict[tuple[int, tuple[int, int]], StatementSpanValidation],
    already_reserved: Mapping[int, _LocationCandidate] | None = None,
) -> dict[int, _LocationCandidate]:
    """Return complete-scope, mutually unique, canonical exact anchors.

    Anchor admission is stricter than terminal exact evidence. A proposal can
    remain audit-only when ordered neighbors prevent its admission while still
    vetoing weaker-tier search for that row.
    """

    reserved = dict(already_reserved or {})
    surface_counts = {surface: surfaces.count(surface) for surface in set(surfaces)}
    proposals: list[list[_LocationCandidate]] = [[] for _request in requests]
    for index, (request, candidates) in enumerate(
        zip(requests, candidates_by_statement, strict=True)
    ):
        if index in reserved or len(candidates) != 1:
            continue
        candidate = candidates[0]
        if surface_counts[surfaces[index]] != 1:
            continue
        if not _candidate_is_canonical(
            index,
            request,
            candidate,
            document_markdown,
            validation_cache,
        ):
            continue
        proposals[index] = [candidate]

    return _select_stage_candidates(
        proposals,
        selected=reserved,
        scopes=scopes,
    )


def _select_stage_candidates(
    candidates_by_statement: list[list[_LocationCandidate]],
    *,
    selected: Mapping[int, _LocationCandidate],
    scopes: Sequence[PreparedStatementSearchScope],
) -> dict[int, _LocationCandidate]:
    """Progressively admit unique winners within accepted ordered neighbors."""
    output = dict(selected)
    while True:
        unique_winners: list[list[_LocationCandidate]] = []
        for index, (scope, candidates) in enumerate(
            zip(scopes, candidates_by_statement, strict=True)
        ):
            if index in output:
                unique_winners.append([])
                continue
            interval = _permitted_local_interval(index, scope, output)
            if interval is None:
                unique_winners.append([])
                continue
            lower = scope.document_start + interval[0]
            upper = scope.document_start + interval[1]
            compatible = [
                candidate
                for candidate in candidates
                if lower
                <= candidate.document_span[0]
                < candidate.document_span[1]
                <= upper
            ]
            if not compatible:
                unique_winners.append([])
                continue
            best_key = max(_candidate_key(candidate) for candidate in compatible)
            winners = [
                candidate
                for candidate in compatible
                if _candidate_key(candidate) == best_key
            ]
            unique_winners.append(winners if len(winners) == 1 else [])

        proposed_span_owners: dict[tuple[int, int], list[int]] = {}
        for index, winners in enumerate(unique_winners):
            if winners:
                span = winners[0].document_span
                proposed_span_owners.setdefault(span, []).append(index)
        for owners in proposed_span_owners.values():
            if len(owners) <= 1:
                continue
            best_key = max(_candidate_key(unique_winners[index][0]) for index in owners)
            best_owners = [
                index
                for index in owners
                if _candidate_key(unique_winners[index][0]) == best_key
            ]
            for index in owners:
                if len(best_owners) != 1 or index != best_owners[0]:
                    unique_winners[index] = []

        additions = {
            index: candidate
            for index, candidate in enumerate(
                _select_monotonic_by_scope(unique_winners, scopes)
            )
            if candidate is not None
        }
        if not additions:
            return output
        output.update(additions)


def _permitted_local_interval(
    statement_index: int,
    scope: PreparedStatementSearchScope,
    accepted: Mapping[int, _LocationCandidate],
) -> tuple[int, int] | None:
    lower = scope.document_start
    upper = scope.document_end
    for index, candidate in accepted.items():
        start, end = candidate.document_span
        if not (scope.document_start <= start < end <= scope.document_end):
            continue
        if index < statement_index:
            lower = max(lower, end)
        elif index > statement_index:
            upper = min(upper, start)
    if lower >= upper:
        return None
    return lower - scope.document_start, upper - scope.document_start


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


_VISIBLE_STATEMENT_HEADING_RE = re.compile(
    r"^\s*(?P<type>[A-Za-z]+)\s+[A-Za-z]?\d+(?:\.\d+)*[.):]?\s*$"
)


def _is_visible_statement_heading(text: str) -> bool:
    match = _VISIBLE_STATEMENT_HEADING_RE.fullmatch(text)
    return match is not None and normalize_type(match.group("type")) is not None


def _complete_structural_boundaries(
    *,
    request: StatementLocationRequest,
    candidate: _LocationCandidate,
    document_markdown: str,
    context: PreparedStatementSearchContext,
    lower: int,
    upper: int,
    proof_occurrence_spans: tuple[tuple[int, int], ...],
    evidence_cache: _EvidenceCache,
    counters: StatementLocationWorkCounters,
) -> _LocationCandidate:
    """Complete weak edges within proof, neighbor, paragraph, and part bounds."""
    start, end = candidate.document_span
    proof_start = next(
        (
            proof_start
            for proof_start, proof_end in proof_occurrence_spans
            if start <= proof_start < proof_end <= upper
        ),
        None,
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
        scope = _prepared_scope(request, document_markdown, context)
        statement_query = context.prepare_query(request.statement_text)
        local_start = clipped_start - scope.document_start
        local_end = clipped_end - scope.document_start
        source_base = scope.document_start
        candidate = replace(
            candidate,
            source_span=(clipped_start - source_base, clipped_end - source_base),
            document_span=(clipped_start, clipped_end),
            method="bounded_one_sided",
            end_evidence=(
                "proof_boundary" if proof_start is not None else "next_statement"
            ),
            token_evidence=_cached_token_evidence(
                scope,
                statement_query,
                raw_start=local_start,
                raw_end=local_end,
                cache=evidence_cache,
                counters=counters,
            ),
        )
        start, end = clipped_start, clipped_end
    elif candidate.method in {"aligned_two_sided", "exact_normalized"}:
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
    if not candidate.is_prefix_fallback and candidate.method in {
        "exact_raw",
        "exact_normalized",
    }:
        leading_text = document_markdown[paragraph_start:start].rstrip()
        trailing_text = document_markdown[end:paragraph_end].strip()
        extend_start = (
            bool(leading_text)
            and leading_text[-1] in ".!?:"
            and not _is_visible_statement_heading(leading_text)
        )
        extend_end = bool(trailing_text)
    proposed_start = paragraph_start if extend_start else start
    proposed_end = paragraph_end if extend_end else end
    if proposed_start == start and proposed_end == end:
        return candidate

    scope = _prepared_scope(request, document_markdown, context)
    statement_query = context.prepare_query(request.statement_text)
    statement_values = statement_query.token_values
    candidate_values = scope.token_values_in(
        proposed_start - scope.document_start,
        proposed_end - scope.document_start,
    )
    evidence = _cached_token_evidence(
        scope,
        statement_query,
        raw_start=proposed_start - scope.document_start,
        raw_end=proposed_end - scope.document_start,
        cache=evidence_cache,
        counters=counters,
    )
    if (
        evidence.ordered_match_count < max(3, math.ceil(len(statement_values) * 0.55))
        or evidence.candidate_precision < 0.40
        or len(candidate_values) > len(statement_values) * 3 + 24
    ):
        return candidate

    source_base = scope.document_start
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


def _locate_statement_rows_and_spans(
    requests: list[StatementLocationRequest],
    *,
    document_markdown: str,
    search_context: PreparedStatementSearchContext | None = None,
    work_counters: StatementLocationWorkCounters | None = None,
) -> tuple[list[LocatedSpan], list[StatementRowLocationResult]]:
    """Locate statements with exact-first locking and bounded fallback tiers."""
    context = search_context or PreparedStatementSearchContext()
    counters = work_counters or StatementLocationWorkCounters()
    evidence_cache: _EvidenceCache = {}
    scopes = [
        _prepared_scope(request, document_markdown, context) for request in requests
    ]
    queries = [context.prepare_query(request.statement_text) for request in requests]
    light_surfaces = [
        (scope.scope_id, scope.document_start, query.light_text)
        for scope, query in zip(scopes, queries, strict=True)
    ]
    token_surfaces = [
        (scope.scope_id, scope.document_start, query.token_values)
        for scope, query in zip(scopes, queries, strict=True)
    ]
    proof_spans_by_statement = [
        _proof_occurrence_spans(
            request,
            scope,
            context=context,
            counters=counters,
        )
        for request, scope in zip(requests, scopes, strict=True)
    ]
    proof_starts_by_statement = [
        tuple(start for start, _end in spans) for spans in proof_spans_by_statement
    ]
    document_proof_scope: PreparedStatementSearchScope | None = None
    proof_global_occurrence_counts: list[int] = []
    for request, local_spans in zip(requests, proof_spans_by_statement, strict=True):
        if (
            request.extraction_part is None
            or local_spans
            or not request.proof_text
            or not request.proof_text.strip()
        ):
            proof_global_occurrence_counts.append(len(local_spans))
            continue
        if document_proof_scope is None:
            document_proof_scope = context.prepare_scope(
                scope_id="document",
                raw_text=document_markdown,
                document_start=0,
            )
        proof_global_occurrence_counts.append(
            len(
                _proof_occurrence_spans(
                    request,
                    document_proof_scope,
                    context=context,
                    counters=counters,
                )
            )
        )
    candidate_history: list[list[_LocationCandidate]] = [[] for _request in requests]
    truncated_by_statement = [False for _request in requests]
    validation_cache: dict[tuple[int, tuple[int, int]], StatementSpanValidation] = {}

    light_candidates: list[list[_LocationCandidate]] = []
    for scope, query, proof_starts in zip(
        scopes, queries, proof_starts_by_statement, strict=True
    ):
        counters.light_exact_queries += 1
        candidates = _candidates_from_matches(
            enumerate_light_exact_span_matches(scope, query),
            scope=scope,
            query=query,
            proof_starts=proof_starts,
            evidence_cache=evidence_cache,
            counters=counters,
        )
        light_candidates.append(candidates)
    hard_anchors = _hard_anchors(
        requests,
        light_candidates,
        scopes=scopes,
        surfaces=light_surfaces,
        document_markdown=document_markdown,
        validation_cache=validation_cache,
    )
    for index, candidates in enumerate(light_candidates):
        candidate_history[index].extend(candidates)

    selected = _select_stage_candidates(
        light_candidates,
        selected=hard_anchors,
        scopes=scopes,
    )

    token_candidates: list[list[_LocationCandidate]] = [[] for _request in requests]
    for index, (scope, query, proof_starts) in enumerate(
        zip(scopes, queries, proof_starts_by_statement, strict=True)
    ):
        # Light candidate presence is terminal even when monotonic selection did
        # not admit it; token equivalence must not manufacture a weaker substitute.
        if index in selected or light_candidates[index]:
            continue
        counters.token_exact_queries += 1
        token_candidates[index] = _candidates_from_matches(
            enumerate_offset_token_exact_span_matches(scope, query),
            scope=scope,
            query=query,
            proof_starts=proof_starts,
            evidence_cache=evidence_cache,
            counters=counters,
        )
        candidate_history[index] = _deduplicate_candidates(
            [*candidate_history[index], *token_candidates[index]],
            proof_starts=proof_starts,
        )

    token_anchor_candidates: list[list[_LocationCandidate]] = []
    for index, candidates in enumerate(token_candidates):
        token_anchor_candidates.append(
            [
                candidate
                for candidate in candidates
                if not light_candidates[index]
                if not any(
                    other_index != index
                    and any(
                        _spans_overlap(candidate.document_span, light.document_span)
                        for light in other_light_candidates
                    )
                    for other_index, other_light_candidates in enumerate(
                        light_candidates
                    )
                )
            ]
        )
    hard_anchors.update(
        _hard_anchors(
            requests,
            token_anchor_candidates,
            scopes=scopes,
            surfaces=token_surfaces,
            document_markdown=document_markdown,
            validation_cache=validation_cache,
            already_reserved=selected,
        )
    )
    selected = _select_stage_candidates(
        token_candidates,
        selected=hard_anchors,
        scopes=scopes,
    )

    exact_rows = {
        index for index, candidates in enumerate(candidate_history) if candidates
    }
    cross_part_exact_rows: set[int] = set()
    document_scope: PreparedStatementSearchScope | None = None
    for index, (request, scope, query) in enumerate(
        zip(requests, scopes, queries, strict=True)
    ):
        if request.extraction_part is None or index in exact_rows:
            continue
        if document_scope is None:
            document_scope = context.prepare_scope(
                scope_id="document",
                raw_text=document_markdown,
                document_start=0,
            )
        counters.light_exact_queries += 1
        outside_matches = enumerate_light_exact_span_matches(document_scope, query)
        if not outside_matches:
            counters.token_exact_queries += 1
            outside_matches = enumerate_offset_token_exact_span_matches(
                document_scope,
                query,
            )
        outside_candidates = _candidates_from_matches(
            outside_matches,
            scope=document_scope,
            query=query,
            proof_starts=(),
            evidence_cache=evidence_cache,
            counters=counters,
        )
        outside_candidates = [
            candidate
            for candidate in outside_candidates
            if not (
                scope.document_start
                <= candidate.document_span[0]
                < candidate.document_span[1]
                <= scope.document_end
            )
        ]
        if not outside_candidates:
            continue
        cross_part_exact_rows.add(index)
        candidate_history[index] = _deduplicate_candidates(
            [*candidate_history[index], *outside_candidates],
            proof_starts=(),
        )

    structural_candidates: list[list[_LocationCandidate]] = [
        [] for _request in requests
    ]
    while True:
        before_count = len(selected)
        for index, (scope, query, proof_starts) in enumerate(
            zip(scopes, queries, proof_starts_by_statement, strict=True)
        ):
            # `exact_rows` includes rejected exact proposals by policy, so those
            # rows remain unlocated instead of seeking a structural substitute.
            if (
                index in selected
                or index in exact_rows
                or index in cross_part_exact_rows
            ):
                continue
            interval = _permitted_local_interval(index, scope, selected)
            if interval is None:
                continue
            counters.structural_queries += 1
            prefix_candidates = _candidates_from_matches(
                enumerate_prefix_recovery_span_matches(
                    scope,
                    query,
                    context=context,
                    start_at=interval[0],
                    end_at=interval[1],
                ),
                scope=scope,
                query=query,
                proof_starts=proof_starts,
                evidence_cache=evidence_cache,
                counters=counters,
            )
            candidates = _deduplicate_candidates(
                [
                    *prefix_candidates,
                    *_two_sided_candidates(
                        scope=scope,
                        statement_query=query,
                        raw_start=interval[0],
                        raw_end=interval[1],
                        evidence_cache=evidence_cache,
                        counters=counters,
                    ),
                ],
                proof_starts=proof_starts,
            )
            structural_candidates[index] = _deduplicate_candidates(
                [*structural_candidates[index], *candidates],
                proof_starts=proof_starts,
            )
            candidate_history[index] = _deduplicate_candidates(
                [*candidate_history[index], *candidates],
                proof_starts=proof_starts,
            )
        selected = _select_stage_candidates(
            structural_candidates,
            selected=selected,
            scopes=scopes,
        )
        if len(selected) == before_count:
            break

    structural_selected = dict(selected)
    selected = {
        index: candidate
        for index, candidate in selected.items()
        if candidate.method not in {"weak_interval", "bounded_one_sided"}
    }

    fuzzy_candidates: list[list[_LocationCandidate]] = [[] for _request in requests]
    while True:
        before_count = len(selected)
        for index, (scope, query, proof_starts) in enumerate(
            zip(scopes, queries, proof_starts_by_statement, strict=True)
        ):
            # Terminal exact evidence also vetoes fuzzy/semi-global alternatives
            # when ordered admission rejected the stronger proposal.
            if (
                index in selected
                or index in exact_rows
                or index in cross_part_exact_rows
            ):
                continue
            interval = _permitted_local_interval(index, scope, selected)
            if interval is None:
                continue
            counters.fuzzy_queries += 1
            semi_global, semi_global_truncated = _semi_global_candidates(
                scope=scope,
                statement_query=query,
                raw_start=interval[0],
                raw_end=interval[1],
                counters=counters,
                evidence_cache=evidence_cache,
            )
            approximate = list(semi_global)
            approximate.sort(key=_candidate_key, reverse=True)
            truncated_by_statement[index] = (
                truncated_by_statement[index]
                or semi_global_truncated
                or len(approximate) > _MAX_APPROXIMATE_CANDIDATES
            )
            candidates = _deduplicate_candidates(
                approximate[:_MAX_APPROXIMATE_CANDIDATES],
                proof_starts=proof_starts,
            )
            fuzzy_candidates[index] = _deduplicate_candidates(
                [*fuzzy_candidates[index], *candidates],
                proof_starts=proof_starts,
            )
            candidate_history[index] = _deduplicate_candidates(
                [*candidate_history[index], *candidates],
                proof_starts=proof_starts,
            )
        selected = _select_stage_candidates(
            fuzzy_candidates,
            selected=selected,
            scopes=scopes,
        )
        if len(selected) == before_count:
            break
    structural_fallbacks = [
        candidates if index in structural_selected else []
        for index, candidates in enumerate(structural_candidates)
    ]
    selected = _select_stage_candidates(
        structural_fallbacks,
        selected=selected,
        scopes=scopes,
    )

    selected_list = [selected.get(index) for index in range(len(requests))]
    completed: list[_LocationCandidate | None] = list(selected_list)
    for index, candidate in enumerate(selected_list):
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
                for item in selected_list[index + 1 :]
                if item is not None
            ),
            scope_end,
        )
        lower = max(scope_start, previous_end)
        upper = min(scope_end, next_start)
        if lower >= upper:
            continue
        completed[index] = _complete_structural_boundaries(
            request=request,
            candidate=candidate,
            document_markdown=document_markdown,
            context=context,
            lower=lower,
            upper=upper,
            proof_occurrence_spans=proof_spans_by_statement[index],
            evidence_cache=evidence_cache,
            counters=counters,
        )

    output: list[LocatedSpan] = []
    for index, (request, candidate) in enumerate(zip(requests, completed, strict=True)):
        _source_text, _source_base, scope_start, scope_end = _scope(
            request, document_markdown
        )
        candidates = candidate_history[index]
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
        if selected_key is not None:
            tie_count = sum(_candidate_key(item) == selected_key for item in candidates)
        elif candidates:
            best_key = max(_candidate_key(item) for item in candidates)
            tie_count = sum(_candidate_key(item) == best_key for item in candidates)
        else:
            tie_count = 0
        output.append(
            _located_from_candidate(
                candidate,
                structural_bounds=(scope_start, scope_end),
                alternatives=alternatives,
                tie_count=tie_count,
                candidate_truncated=truncated_by_statement[index],
            )
        )
    row_results: list[StatementRowLocationResult] = []
    for index, (
        request,
        location,
        scope,
        proof_occurrence_spans,
        proof_global_occurrence_count,
    ) in enumerate(
        zip(
            requests,
            output,
            scopes,
            proof_spans_by_statement,
            proof_global_occurrence_counts,
            strict=True,
        )
    ):
        validation = (
            validation_cache.get((index, location.document_span))
            if location.document_span is not None
            else None
        )
        if validation is None:
            validation = classify_statement_span_offsets(
                document_markdown=document_markdown,
                statement_text=request.statement_text,
                start=location.document_span[0] if location.document_span else None,
                end=location.document_span[1] if location.document_span else None,
            )
        canonical_location = CanonicalStatementLocation.admit(location, validation)
        row_results.append(
            StatementRowLocationResult(
                statement_text=request.statement_text,
                location=location,
                validation=validation,
                canonical_location=canonical_location,
                prepared_scope=scope,
                proof_occurrence_spans=proof_occurrence_spans,
                proof_global_occurrence_count=proof_global_occurrence_count,
                proof_text=request.proof_text,
                abstention_reason=(
                    None
                    if canonical_location is not None
                    else "unlocated"
                    if location.document_span is None
                    else "noncanonical_location"
                ),
            )
        )
    return output, row_results


def locate_statement_spans_joint(
    requests: list[StatementLocationRequest],
    *,
    document_markdown: str,
    search_context: PreparedStatementSearchContext | None = None,
    work_counters: StatementLocationWorkCounters | None = None,
) -> list[LocatedSpan]:
    locations, _row_results = _locate_statement_rows_and_spans(
        requests,
        document_markdown=document_markdown,
        search_context=search_context,
        work_counters=work_counters,
    )
    return locations


def locate_statement_rows_joint(
    requests: list[StatementLocationRequest],
    *,
    document_markdown: str,
    search_context: PreparedStatementSearchContext | None = None,
    work_counters: StatementLocationWorkCounters | None = None,
) -> list[StatementRowLocationResult]:
    """Return the pipeline-owned location, validation, and prepared evidence."""

    _locations, row_results = _locate_statement_rows_and_spans(
        requests,
        document_markdown=document_markdown,
        search_context=search_context,
        work_counters=work_counters,
    )
    return row_results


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
    "StatementRowLocationResult",
    "StatementLocationWorkCounters",
    "apply_statement_highlight_safety_guard",
    "content_validation_payload",
    "locate_statement_rows_joint",
    "locate_statement_spans_joint",
    "statement_location_audit_payload",
    "statement_location_is_canonical",
]
