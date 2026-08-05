"""Joint, best-effort statement location with explicit boundary evidence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
import math
import re
from typing import Self

from doc_processing.latex_utils.references.normalization import normalize_type
from doc_processing.matching.evidence import TokenEvidence
from doc_processing.matching.tokens import find_token_sequence_matches
from doc_processing.statement_location_contracts import (
    BOUNDARY_EVIDENCE_VALUES,
    STATEMENT_LOCATION_METHODS,
    BoundaryEvidence,
    StatementLocationMethod,
    is_best_effort_highlight_eligible,
)
from doc_processing.statement_span_validation import (
    StatementSpanValidation,
    classify_statement_span_offsets,
)
from doc_processing.text_spans import TextSpan, clamp_span, trim_text_span

from . import location_evidence
from .contracts import ExtractionPart
from .prepared_statement_search import (
    PreparedStatementSearchContext,
    PreparedStatementSearchQuery,
    PreparedStatementSearchScope,
)
from .proof_assignment import (
    ProofOwnerDecision,
    ProofOwnerRequest,
    assign_part_local_proofs,
    proof_candidate_hazard_spans,
)
from .statement_offsets import (
    StatementRecoveryCandidate,
    StatementRecoveryCandidateResult,
    enumerate_prefix_recovery_span_matches,
    enumerate_statement_recovery_candidates,
    statement_recovery_candidate_from_match,
)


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
        if not location_evidence.statement_location_is_canonical(
            self.location, self.validation
        ):
            raise ValueError(
                "canonical statement location requires an accepted canonical span"
            )

    @classmethod
    def admit(
        cls,
        location: LocatedSpan,
        validation: StatementSpanValidation,
    ) -> Self | None:
        if not location_evidence.statement_location_is_canonical(location, validation):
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
    proof_candidate_result: StatementRecoveryCandidateResult = (
        StatementRecoveryCandidateResult(())
    )
    proof_global_occurrence_count: int = 0
    abstention_reason: str | None = None
    proof_text: str | None = None
    proof_location: LocatedSpan | None = None
    proof_decision: ProofOwnerDecision | None = None
    owner_type: str | None = None
    owner_label: str | None = None
    statement_atoms: tuple[location_evidence.StatementLocationAtom, ...] = ()
    proof_atoms: tuple[location_evidence.StatementLocationAtom, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.statement_text, str):
            raise TypeError("statement text must be a string")
        if not isinstance(self.location, LocatedSpan):
            raise TypeError("row location must use LocatedSpan")
        if not isinstance(self.validation, StatementSpanValidation):
            raise TypeError("row validation must use StatementSpanValidation")
        if not isinstance(self.prepared_scope, PreparedStatementSearchScope):
            raise TypeError("row prepared scope must use PreparedStatementSearchScope")
        if not isinstance(
            self.proof_candidate_result, StatementRecoveryCandidateResult
        ):
            raise TypeError(
                "proof candidates must use StatementRecoveryCandidateResult"
            )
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
        elif location_evidence.statement_location_is_canonical(
            self.location, self.validation
        ):
            raise ValueError(
                "canonical selected location requires a canonical row projection"
            )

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
        if self.owner_type is not None and not isinstance(self.owner_type, str):
            raise TypeError("proof owner type must be a string or None")
        if self.owner_label is not None and not isinstance(self.owner_label, str):
            raise TypeError("proof owner label must be a string or None")
        if self.proof_location is not None and not isinstance(
            self.proof_location, LocatedSpan
        ):
            raise TypeError("proof location must use LocatedSpan")
        if self.proof_decision is not None and not isinstance(
            self.proof_decision, ProofOwnerDecision
        ):
            raise TypeError("proof decision must use ProofOwnerDecision")
        if any(
            not isinstance(atom, location_evidence.StatementLocationAtom)
            or atom.source_kind != "statement"
            for atom in self.statement_atoms
        ):
            raise TypeError("statement atoms must use statement location atoms")
        if any(
            not isinstance(atom, location_evidence.StatementLocationAtom)
            or atom.source_kind != "proof"
            for atom in self.proof_atoms
        ):
            raise TypeError("proof atoms must use proof location atoms")


@dataclass(frozen=True, slots=True)
class StatementLocationRequest:
    statement_text: str
    extraction_part: ExtractionPart | None
    proof_text: str | None = None
    owner_type: str | None = None
    owner_label: str | None = None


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
    search_context: PreparedStatementSearchContext,
) -> TokenEvidence:
    key = (id(scope), id(query), query.profile_id, raw_start, raw_end)
    cached = cache.get(key)
    if cached is not None:
        counters.evidence_cache_hits += 1
        return cached
    evidence = search_context.token_evidence.collect(
        query.token_values,
        scope.token_values_in(raw_start, raw_end),
    )
    cache[key] = evidence
    counters.evidence_computations += 1
    return evidence


_LocationCandidate = StatementRecoveryCandidate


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


def _candidate_key(
    candidate: _LocationCandidate,
) -> tuple[int, int, int, int, int, int]:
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
        2
        if candidate.strategy.startswith("exact_fragment_")
        else 1
        if candidate.strategy.startswith("fuzzy_fragment_")
        else 0,
    )


def _proof_candidates(
    request: StatementLocationRequest,
    scope: PreparedStatementSearchScope,
    *,
    context: PreparedStatementSearchContext,
    counters: StatementLocationWorkCounters,
) -> StatementRecoveryCandidateResult:
    if not request.proof_text or not request.proof_text.strip():
        return StatementRecoveryCandidateResult(())
    proof_query = context.prepare_query(request.proof_text)
    counters.proof_light_exact_queries += 1
    counters.proof_token_exact_queries += 1
    return enumerate_statement_recovery_candidates(
        scope,
        proof_query,
        search_context=context,
        use_proof_endpoint_fast_path=True,
    )


def _strongest_proof_candidate_spans(
    result: StatementRecoveryCandidateResult,
) -> tuple[tuple[int, int], ...]:
    return proof_candidate_hazard_spans(result)


def _proof_location_from_decision(
    decision: ProofOwnerDecision,
    request: ProofOwnerRequest,
) -> LocatedSpan:
    candidate = decision.selected_candidate
    alternatives = tuple(
        StatementLocationAlternative(
            start=item.document_span[0],
            end=item.document_span[1],
            method=item.method,
        )
        for item in request.candidate_result.candidates
        if candidate is None or item.document_span != candidate.document_span
    )[:5]
    structural_bounds = (
        request.prepared_scope.document_start,
        request.prepared_scope.document_end,
    )
    if candidate is None:
        return LocatedSpan(
            source_span=None,
            document_span=None,
            structural_bounds=structural_bounds,
            alternatives=alternatives,
            tie_count=decision.tie_count,
            candidate_truncated=decision.candidate_truncated,
            anomalies=(decision.reason,),
        )
    return LocatedSpan(
        source_span=candidate.source_span,
        document_span=candidate.document_span,
        location_method=candidate.method,
        start_evidence=candidate.start_evidence,
        end_evidence=candidate.end_evidence,
        structural_bounds=structural_bounds,
        token_evidence=candidate.token_evidence,
        alternatives=alternatives,
        tie_count=decision.tie_count,
        candidate_truncated=decision.candidate_truncated,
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
        if previous is None or (
            _candidate_key(candidate),
            candidate.is_fragment,
        ) > (
            _candidate_key(previous),
            previous.is_fragment,
        ):
            by_span[candidate.document_span] = candidate
    return sorted(
        by_span.values(),
        key=lambda item: (
            item.document_span[0],
            item.document_span[1],
            item.strategy,
        ),
    )


@dataclass(frozen=True, slots=True)
class _MonotonicSelectionState:
    objective: tuple[int, ...]
    candidate: _LocationCandidate | None
    next_offset: int


def _candidate_objective(candidate: _LocationCandidate) -> tuple[int, ...]:
    """Return one candidate's additive contribution to the sequence objective."""
    edits = candidate.token_evidence.edits
    return (
        int(candidate.method == "exact_raw"),
        int(candidate.method == "exact_normalized"),
        int(candidate.method == "aligned_two_sided"),
        int(candidate.method == "bounded_one_sided"),
        int(candidate.method == "weak_interval"),
        -(edits.deletions + edits.insertions + edits.substitutions),
        -edits.deletions,
        -edits.insertions,
        -edits.substitutions,
        candidate.token_evidence.ordered_match_count,
        1,
        -candidate.document_span[0],
    )


def _select_monotonic(
    candidates_by_statement: list[list[_LocationCandidate]],
) -> tuple[_LocationCandidate | None, ...]:
    """Fill noncrossing gaps with compact objectives and one reconstruction."""

    @lru_cache(maxsize=None)
    def solve(
        statement_index: int,
        next_offset: int,
    ) -> _MonotonicSelectionState:
        if statement_index >= len(candidates_by_statement):
            return _MonotonicSelectionState((0,) * 12, None, next_offset)
        suffix = solve(statement_index + 1, next_offset)
        best = _MonotonicSelectionState(suffix.objective, None, next_offset)
        for candidate in candidates_by_statement[statement_index]:
            if candidate.document_span[0] < next_offset:
                continue
            suffix = solve(
                statement_index + 1,
                candidate.document_span[1],
            )
            contribution = _candidate_objective(candidate)
            objective = tuple(
                value + suffix_value
                for value, suffix_value in zip(
                    contribution,
                    suffix.objective,
                    strict=True,
                )
            )
            if objective > best.objective:
                best = _MonotonicSelectionState(
                    objective,
                    candidate,
                    candidate.document_span[1],
                )
        return best

    selected: list[_LocationCandidate | None] = []
    next_offset = 0
    for statement_index in range(len(candidates_by_statement)):
        state = solve(statement_index, next_offset)
        selected.append(state.candidate)
        next_offset = state.next_offset
    return tuple(selected)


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
    return location_evidence.statement_location_is_canonical(location, validation)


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
            interval = _permitted_local_interval(
                index,
                scope,
                output,
                scopes=scopes,
            )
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
            if len(winners) != 1:
                unique_winners.append([])
                continue
            winner = winners[0]
            if winner.is_fragment:
                local_values = scope.token_values_in(*winner.source_span)
                if (
                    local_values
                    and len(
                        find_token_sequence_matches(scope.token_values, local_values)
                    )
                    > 1
                ):
                    unique_winners.append([])
                    continue
                disjoint_alternatives = [
                    candidate
                    for candidate in compatible
                    if candidate is not winner
                    and not _spans_overlap(
                        winner.document_span,
                        candidate.document_span,
                    )
                ]
                if disjoint_alternatives:
                    runner_up = max(disjoint_alternatives, key=_candidate_key)
                    required_margin = max(
                        2,
                        math.ceil(winner.token_evidence.ordered_match_count * 0.10),
                    )
                    if (
                        winner.token_evidence.ordered_match_count
                        - runner_up.token_evidence.ordered_match_count
                        < required_margin
                    ):
                        unique_winners.append([])
                        continue
            unique_winners.append([winner])

        proposed_span_owners: dict[tuple[str, int, int, int, int], list[int]] = {}
        for index, winners in enumerate(unique_winners):
            if winners:
                span = winners[0].document_span
                scope_key = location_evidence.prepared_scope_key(scopes[index])
                proposed_span_owners.setdefault((*scope_key, *span), []).append(index)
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

        for left_index, left in enumerate(unique_winners):
            if not left or not left[0].is_fragment:
                continue
            for right_index in range(left_index + 1, len(unique_winners)):
                right = unique_winners[right_index]
                if (
                    not right
                    or not right[0].is_fragment
                    or scopes[left_index] is not scopes[right_index]
                    or not _spans_overlap(
                        left[0].document_span,
                        right[0].document_span,
                    )
                ):
                    continue
                left.clear()
                right.clear()
                break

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
    *,
    scopes: Sequence[PreparedStatementSearchScope],
) -> tuple[int, int] | None:
    lower = scope.document_start
    upper = scope.document_end
    for index, candidate in accepted.items():
        if location_evidence.prepared_scope_key(
            scopes[index]
        ) != location_evidence.prepared_scope_key(scope):
            continue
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
    proof_candidate_spans: tuple[tuple[int, int], ...],
    evidence_cache: _EvidenceCache,
    counters: StatementLocationWorkCounters,
) -> _LocationCandidate:
    """Complete weak edges within proof, neighbor, paragraph, and part bounds."""
    start, end = candidate.document_span
    proof_start = next(
        (
            proof_start
            for proof_start, proof_end in proof_candidate_spans
            if start <= proof_start < proof_end <= upper
        ),
        None,
    )
    hard_upper = min(upper, proof_start) if proof_start is not None else upper
    if candidate.is_fragment:
        if (
            proof_start is not None
            and end <= proof_start
            and not document_markdown[end:proof_start].strip()
        ):
            return replace(candidate, end_evidence="proof_boundary")
        return candidate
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
            span=(clipped_start - source_base, clipped_end - source_base),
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
                search_context=context,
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
                span=(start - source_base, punctuated_end - source_base),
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
        search_context=context,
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
            span=(proposed_start - source_base, proposed_end - source_base),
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
        span=(proposed_start - source_base, proposed_end - source_base),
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
    proof_owner_peers: Sequence[ProofOwnerRequest] = (),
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
    proof_candidates_by_statement = [
        _proof_candidates(
            request,
            scope,
            context=context,
            counters=counters,
        )
        for request, scope in zip(requests, scopes, strict=True)
    ]
    proof_spans_by_statement = [
        _strongest_proof_candidate_spans(result)
        for result in proof_candidates_by_statement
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
                _strongest_proof_candidate_spans(
                    _proof_candidates(
                        request,
                        document_proof_scope,
                        context=context,
                        counters=counters,
                    )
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
        candidates = _deduplicate_candidates(
            list(
                enumerate_statement_recovery_candidates(
                    scope,
                    query,
                    tiers=frozenset({"light_exact"}),
                    search_context=context,
                ).candidates
            ),
            proof_starts=proof_starts,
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
        token_candidates[index] = _deduplicate_candidates(
            list(
                enumerate_statement_recovery_candidates(
                    scope,
                    query,
                    tiers=frozenset({"token_exact"}),
                    search_context=context,
                ).candidates
            ),
            proof_starts=proof_starts,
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
        outside_candidates = list(
            enumerate_statement_recovery_candidates(
                document_scope,
                query,
                tiers=frozenset({"light_exact"}),
                search_context=context,
            ).candidates
        )
        if not outside_candidates:
            counters.token_exact_queries += 1
            outside_candidates = list(
                enumerate_statement_recovery_candidates(
                    document_scope,
                    query,
                    tiers=frozenset({"token_exact"}),
                    search_context=context,
                ).candidates
            )
        counters.evidence_computations += len(outside_candidates)
        outside_candidates = _deduplicate_candidates(
            outside_candidates,
            proof_starts=(),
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
            interval = _permitted_local_interval(
                index,
                scope,
                selected,
                scopes=scopes,
            )
            if interval is None:
                continue
            counters.structural_queries += 1
            shared_structural = enumerate_statement_recovery_candidates(
                scope,
                query,
                start_at=interval[0],
                end_at=interval[1],
                tiers=frozenset({"exact_fragment", "two_sided"}),
                search_context=context,
            )
            exact_fragment_candidates = [
                candidate
                for candidate in shared_structural.candidates
                if candidate.tier == "exact_fragment"
            ]
            two_sided_candidates = [
                candidate
                for candidate in shared_structural.candidates
                if candidate.tier == "two_sided"
            ]
            prefix_candidates = _deduplicate_candidates(
                [
                    statement_recovery_candidate_from_match(
                        scope,
                        query,
                        match,
                        tier="exact_fragment",
                        token_evidence=_cached_token_evidence(
                            scope,
                            query,
                            raw_start=match.span[0],
                            raw_end=match.span[1],
                            cache=evidence_cache,
                            counters=counters,
                            search_context=context,
                        ),
                        search_context=context,
                    )
                    for match in enumerate_prefix_recovery_span_matches(
                        scope,
                        query,
                        context=context,
                        start_at=interval[0],
                        end_at=interval[1],
                    )
                ],
                proof_starts=proof_starts,
            )
            candidates = _deduplicate_candidates(
                [
                    *exact_fragment_candidates,
                    *prefix_candidates,
                    *two_sided_candidates,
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
    # Keep two-sided proposals as structural fallbacks, but let the semi-global
    # stage recover independently trustworthy internal support islands.
    selected = {
        index: candidate
        for index, candidate in selected.items()
        if candidate.method not in {"weak_interval", "bounded_one_sided"}
        and candidate.tier != "two_sided"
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
            interval = _permitted_local_interval(
                index,
                scope,
                selected,
                scopes=scopes,
            )
            if interval is None:
                continue
            counters.fuzzy_queries += 1
            shared_approximate = enumerate_statement_recovery_candidates(
                scope,
                query,
                start_at=interval[0],
                end_at=interval[1],
                max_approximate_candidates=_MAX_APPROXIMATE_CANDIDATES,
                tiers=frozenset({"semi_global", "fuzzy_fragment"}),
                search_context=context,
            )
            approximate = list(shared_approximate.candidates)
            if approximate:
                counters.semi_global_alignments += 1
            approximate.sort(key=_candidate_key, reverse=True)
            truncated_by_statement[index] = (
                truncated_by_statement[index]
                or shared_approximate.candidate_truncated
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
                for previous_index, item in reversed(list(enumerate(completed[:index])))
                if item is not None
                and location_evidence.prepared_scope_key(scopes[previous_index])
                == location_evidence.prepared_scope_key(scopes[index])
            ),
            scope_start,
        )
        next_start = next(
            (
                item.document_span[0]
                for next_index, item in enumerate(
                    selected_list[index + 1 :], start=index + 1
                )
                if item is not None
                and location_evidence.prepared_scope_key(scopes[next_index])
                == location_evidence.prepared_scope_key(scopes[index])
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
            proof_candidate_spans=proof_spans_by_statement[index],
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
            best_candidates = [
                item for item in candidates if _candidate_key(item) == best_key
            ]
            fragment_occurrence_counts = [
                len(
                    find_token_sequence_matches(
                        scopes[index].token_values,
                        scopes[index].token_values_in(*item.source_span),
                    )
                )
                for item in best_candidates
                if item.is_fragment and scopes[index].token_values_in(*item.source_span)
            ]
            tie_count = max([tie_count, *fragment_occurrence_counts])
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
        proof_candidate_result,
        proof_global_occurrence_count,
    ) in enumerate(
        zip(
            requests,
            output,
            scopes,
            proof_candidates_by_statement,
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
        statement_atoms = location_evidence.atoms_for_selected_candidate(
            completed[index],
            location,
            source_kind="statement",
            canonical=canonical_location is not None,
            scope=scope,
            query=queries[index],
            search_context=context,
        )
        row_results.append(
            StatementRowLocationResult(
                statement_text=request.statement_text,
                location=location,
                validation=validation,
                canonical_location=canonical_location,
                prepared_scope=scope,
                proof_candidate_result=proof_candidate_result,
                proof_global_occurrence_count=proof_global_occurrence_count,
                proof_text=request.proof_text,
                owner_type=request.owner_type,
                owner_label=request.owner_label,
                statement_atoms=statement_atoms,
                abstention_reason=(
                    None
                    if canonical_location is not None
                    else "unlocated"
                    if location.document_span is None
                    else "noncanonical_location"
                ),
            )
        )
    # Every statement owner participates in the canonical identity map, even
    # when it supplied no proof payload.  Explicit headings remain negative
    # evidence for other owners in that case.
    owner_requests = [
        ProofOwnerRequest(
            owner_index=index,
            prepared_scope=result.prepared_scope,
            proof_text=request.proof_text or "",
            owner_span=result.location.document_span,
            owner_type=request.owner_type,
            owner_label=request.owner_label,
            candidate_result=result.proof_candidate_result,
            outside_part_occurrence_count=result.proof_global_occurrence_count,
        )
        for index, (request, result) in enumerate(
            zip(requests, row_results, strict=True)
        )
    ]
    all_owner_requests = [*owner_requests, *proof_owner_peers]
    if all_owner_requests:
        all_decisions = assign_part_local_proofs(all_owner_requests)
        decisions = all_decisions[: len(owner_requests)]
        by_index: dict[
            int,
            tuple[LocatedSpan, tuple[location_evidence.StatementLocationAtom, ...]],
        ] = {}
        proof_decisions_by_index: dict[int, ProofOwnerDecision] = {}
        for proof_request, decision in zip(owner_requests, decisions, strict=True):
            if not proof_request.proof_text.strip():
                continue
            proof_location = _proof_location_from_decision(decision, proof_request)
            proof_validation = classify_statement_span_offsets(
                document_markdown=document_markdown,
                statement_text=proof_request.proof_text,
                start=(
                    proof_location.document_span[0]
                    if proof_location.document_span is not None
                    else None
                ),
                end=(
                    proof_location.document_span[1]
                    if proof_location.document_span is not None
                    else None
                ),
            )
            proof_atoms = location_evidence.atoms_for_selected_candidate(
                decision.selected_candidate,
                proof_location,
                source_kind="proof",
                canonical=location_evidence.statement_location_is_canonical(
                    proof_location, proof_validation
                ),
                scope=proof_request.prepared_scope,
                query=context.prepare_query(proof_request.proof_text),
                search_context=context,
            )
            by_index[proof_request.owner_index] = (proof_location, proof_atoms)
            proof_decisions_by_index[proof_request.owner_index] = decision
        row_results = [
            replace(
                result,
                proof_location=(by_index[index][0] if index in by_index else None),
                proof_atoms=(by_index[index][1] if index in by_index else ()),
                proof_decision=proof_decisions_by_index.get(index),
            )
            for index, result in enumerate(row_results)
        ]
    row_results = location_evidence.resolve_part_local_atom_conflicts(
        row_results, context=context
    )
    return output, row_results


def locate_statement_spans_joint(
    requests: list[StatementLocationRequest],
    *,
    document_markdown: str,
    search_context: PreparedStatementSearchContext | None = None,
    work_counters: StatementLocationWorkCounters | None = None,
    proof_owner_peers: Sequence[ProofOwnerRequest] = (),
) -> list[LocatedSpan]:
    locations, _row_results = _locate_statement_rows_and_spans(
        requests,
        document_markdown=document_markdown,
        search_context=search_context,
        work_counters=work_counters,
        proof_owner_peers=proof_owner_peers,
    )
    return locations


def locate_statement_rows_joint(
    requests: list[StatementLocationRequest],
    *,
    document_markdown: str,
    search_context: PreparedStatementSearchContext | None = None,
    work_counters: StatementLocationWorkCounters | None = None,
    proof_owner_peers: Sequence[ProofOwnerRequest] = (),
) -> list[StatementRowLocationResult]:
    """Return the pipeline-owned location, validation, and prepared evidence."""

    _locations, row_results = _locate_statement_rows_and_spans(
        requests,
        document_markdown=document_markdown,
        search_context=search_context,
        work_counters=work_counters,
        proof_owner_peers=proof_owner_peers,
    )
    return row_results


__all__ = [
    "CanonicalStatementLocation",
    "ExtractionSpanMismatchError",
    "LocatedSpan",
    "StatementLocationAlternative",
    "StatementLocationRequest",
    "StatementRowLocationResult",
    "StatementLocationWorkCounters",
    "locate_statement_rows_joint",
    "locate_statement_spans_joint",
]
