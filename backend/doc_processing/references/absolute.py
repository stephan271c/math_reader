from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Literal

from doc_processing.latex_utils.references.labels import parse_typed_label_suffix
from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical as normalize_label,
    normalize_type,
)
from doc_processing.latex_utils.references.parsing import (
    parse_assumption_labels,
    parse_sub_locator,
)
from doc_processing.latex_utils.statements.normalization import normalize_statement_text
from doc_processing.layout.artifacts.bbox_index import is_formula_classified_bbox_block
from doc_processing.matching.content import (
    ContentGateThresholds,
    score_content,
)
from doc_processing.references.identity import (
    AbsoluteReferenceIdentity,
    StructuredTargetIdentity,
)
from doc_processing.references.equation_locator import parse_equation_locator

from .classification import is_citation_reference
from .context import ResolutionContext, StatementRegistryNamespace
from .contracts import InternalReferenceResolverStatementPayload
from .equation_link import equation_link_is_bbox_only
from .equations import _link_equation_reference
from .resolution_state import ReferenceResolutionState
from .resolution_diagnostics import ABSOLUTE_RESOLUTION_DIAGNOSTIC_VERSION
from .stats import ResolutionStats

Direction = Literal["preceding", "following"]
LocalityBasis = Literal["offset", "line", "index"]

_PRECEDING_CUE = re.compile(
    r"\b(?:previous|previously|preceding|above|earlier|prior|former)\b",
    re.IGNORECASE,
)
_FOLLOWING_CUE = re.compile(
    r"\b(?:following|below|next|subsequent|later|latter)\b",
    re.IGNORECASE,
)
_PROOF_DUPLICATE_GATE = ContentGateThresholds(8, 0.92, 0.92, 0.92)


@dataclass(frozen=True, slots=True)
class CandidateResolutionDecision:
    chosen_index: int | None
    reason: str
    diagnostics: tuple[dict[str, Any], ...]


@dataclass(frozen=True, slots=True)
class CandidateLocality:
    basis: LocalityBasis
    source_coordinate: int
    source_coordinate_origin: str


@dataclass(frozen=True, slots=True)
class _CandidateCluster:
    representative_index: int
    member_indices: tuple[int, ...]


def choose_nearest_candidate(source_index: int, candidates: list[int]) -> int | None:
    """Legacy primary selection for references that intentionally resolve in bulk."""

    if not candidates:
        return None
    return min(
        candidates, key=lambda candidate: (abs(candidate - source_index), candidate)
    )


def _resolution_state_from_indices(
    *,
    indices: list[int],
    source_statement: InternalReferenceResolverStatementPayload,
    context: ResolutionContext,
    preferred_primary: int | None = None,
    method: str | None = None,
    candidate_resolutions: tuple[dict[str, Any], ...] = (),
    sub_locator: str | None = None,
) -> ReferenceResolutionState:
    index_set = set(indices)
    primary_index = (
        preferred_primary
        if preferred_primary is not None and preferred_primary in index_set
        else choose_nearest_candidate(source_statement["index"], indices)
    )
    resolved_type: str | None = None
    if primary_index is not None:
        primary_statement = context.statement_by_index[primary_index]
        statement_type = primary_statement.get("type")
        resolved_type = statement_type if isinstance(statement_type, str) else None

    return ReferenceResolutionState(
        indices=tuple(indices),
        primary_index=primary_index,
        resolved_type=resolved_type,
        method=method,
        candidate_resolutions=candidate_resolutions,
        sub_locator=sub_locator,
    )


def _strict_int_or_none(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    return value if isinstance(value, int) else None


def _statement_label(
    statement: InternalReferenceResolverStatementPayload,
    namespace: StatementRegistryNamespace,
) -> str | None:
    return normalize_label(statement.get(namespace))


def _typed_label_suffix_match(
    statement: InternalReferenceResolverStatementPayload,
    *,
    namespace: StatementRegistryNamespace,
    parsed_type: str | None,
    parsed_label: str | None,
) -> bool:
    if not parsed_type or not parsed_label:
        return False
    raw_label = _statement_label(statement, namespace)
    if raw_label is None:
        return False
    return parse_typed_label_suffix(raw_label) == (parsed_type, parsed_label)


def _locations_overlap(
    first: InternalReferenceResolverStatementPayload,
    second: InternalReferenceResolverStatementPayload,
) -> bool:
    first_start = _strict_int_or_none(first.get("markdown_start_offset"))
    first_end = _strict_int_or_none(first.get("markdown_end_offset"))
    second_start = _strict_int_or_none(second.get("markdown_start_offset"))
    second_end = _strict_int_or_none(second.get("markdown_end_offset"))
    if None not in (first_start, first_end, second_start, second_end):
        assert first_start is not None
        assert first_end is not None
        assert second_start is not None
        assert second_end is not None
        return first_start < second_end and second_start < first_end

    first_start_line = _strict_int_or_none(first.get("markdown_start_line"))
    first_end_line = _strict_int_or_none(first.get("markdown_end_line"))
    second_start_line = _strict_int_or_none(second.get("markdown_start_line"))
    second_end_line = _strict_int_or_none(second.get("markdown_end_line"))
    if None in (
        first_start_line,
        first_end_line,
        second_start_line,
        second_end_line,
    ):
        return False
    assert first_start_line is not None
    assert first_end_line is not None
    assert second_start_line is not None
    assert second_end_line is not None
    return first_start_line <= second_end_line and second_start_line <= first_end_line


def _same_trustworthy_span(
    first: InternalReferenceResolverStatementPayload,
    second: InternalReferenceResolverStatementPayload,
) -> bool:
    first_span = (
        _strict_int_or_none(first.get("markdown_start_offset")),
        _strict_int_or_none(first.get("markdown_end_offset")),
    )
    second_span = (
        _strict_int_or_none(second.get("markdown_start_offset")),
        _strict_int_or_none(second.get("markdown_end_offset")),
    )
    return None not in first_span and first_span == second_span


def _same_semantic_occurrence(
    first_index: int,
    second_index: int,
    context: ResolutionContext,
) -> bool:
    cache_key = (min(first_index, second_index), max(first_index, second_index))
    cached = context.semantic_occurrence_cache.get(cache_key)
    if cached is not None:
        context.absolute_reference_work_counts.semantic_pair_cache_hits += 1
        return cached

    context.absolute_reference_work_counts.semantic_pair_evaluations += 1
    first = context.statement_by_index[first_index]
    second = context.statement_by_index[second_index]
    if _same_trustworthy_span(first, second):
        equivalent = True
    elif bool(
        (first_content := context.statement_norms.get(first_index, ""))
        and first_content == context.statement_norms.get(second_index, "")
        and _locations_overlap(first, second)
    ):
        equivalent = True
    else:
        equivalent = _same_proven_statement_proof_identity(
            first_index,
            second_index,
            context,
        )
    context.semantic_occurrence_cache[cache_key] = equivalent
    return equivalent


def _same_proven_statement_proof_identity(
    first_index: int,
    second_index: int,
    context: ResolutionContext,
) -> bool:
    """Recognize only structurally identified statement/proof projections."""

    first = context.statement_by_index[first_index]
    second = context.statement_by_index[second_index]
    first_type = normalize_type(first.get("type"))
    second_type = normalize_type(second.get("type"))
    first_label = normalize_label(first.get("author_label"))
    second_label = normalize_label(second.get("author_label"))
    if (
        first_type is None
        or first_type != second_type
        or first_label is None
        or first_label != second_label
    ):
        return False
    assert second_type is not None
    assert second_label is not None

    first_has_proof = bool(str(first.get("proof") or "").strip())
    second_has_proof = bool(str(second.get("proof") or "").strip())
    if _is_explicit_proof_projection(
        first,
        first_type,
        first_label,
        normalized_content=context.statement_norms.get(first_index, ""),
    ):
        return first_has_proof
    if _is_explicit_proof_projection(
        second,
        second_type,
        second_label,
        normalized_content=context.statement_norms.get(second_index, ""),
    ):
        return second_has_proof
    if first_has_proof == second_has_proof:
        return False

    scores = score_content(
        context.prepared_statement_content(first_index),
        context.prepared_statement_content(second_index),
    )
    return _PROOF_DUPLICATE_GATE.accepts(scores)


def _is_explicit_proof_projection(
    statement: InternalReferenceResolverStatementPayload,
    statement_type: str,
    author_label: str,
    *,
    normalized_content: str,
) -> bool:
    if not str(statement.get("proof") or "").strip():
        return False
    proof_heading = normalize_statement_text(
        f"Proof of {statement_type} {author_label}"
    )
    return normalized_content == proof_heading or (
        "stated in main text" in normalized_content
        and "proof provided here" in normalized_content
    )


def _collapse_semantic_candidates(
    candidate_indices: tuple[int, ...],
    context: ResolutionContext,
) -> tuple[_CandidateCluster, ...]:
    cache_key = tuple(sorted(set(candidate_indices)))
    cached = context.semantic_cluster_cache.get(cache_key)
    if cached is not None:
        context.absolute_reference_work_counts.semantic_cluster_cache_hits += 1
        return tuple(
            _CandidateCluster(
                representative_index=min(members),
                member_indices=members,
            )
            for members in cached
        )

    context.absolute_reference_work_counts.semantic_cluster_builds += 1
    parents = {index: index for index in cache_key}

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(first: int, second: int) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            parents[max(first_root, second_root)] = min(first_root, second_root)

    for position, first_index in enumerate(cache_key):
        for second_index in cache_key[position + 1 :]:
            if _same_semantic_occurrence(first_index, second_index, context):
                union(first_index, second_index)

    members_by_root: dict[int, list[int]] = {}
    for candidate_index in cache_key:
        members_by_root.setdefault(find(candidate_index), []).append(candidate_index)
    clusters = tuple(
        _CandidateCluster(
            representative_index=min(members),
            member_indices=tuple(sorted(members)),
        )
        for _, members in sorted(members_by_root.items())
    )
    context.semantic_cluster_cache[cache_key] = tuple(
        cluster.member_indices for cluster in clusters
    )
    return clusters


def _unique_text_position(haystack: object, needle: object) -> int | None:
    if not isinstance(haystack, str) or not isinstance(needle, str) or not needle:
        return None
    folded_haystack = haystack.casefold()
    folded_needle = needle.casefold()
    first = folded_haystack.find(folded_needle)
    if first < 0 or folded_haystack.find(folded_needle, first + 1) >= 0:
        return None
    return first


def _mention_coordinate(
    reference: dict[str, Any],
    source_statement: InternalReferenceResolverStatementPayload,
    *,
    basis: Literal["offset", "line"],
) -> tuple[int | None, str]:
    raw = reference.get("raw")
    for text_field, start_field, origin in (
        (
            "statement",
            f"markdown_start_{'offset' if basis == 'offset' else 'line'}",
            "derived_statement_mention",
        ),
        (
            "proof",
            f"proof_markdown_start_{'offset' if basis == 'offset' else 'line'}",
            "derived_proof_mention",
        ),
    ):
        relative_position = _unique_text_position(source_statement.get(text_field), raw)
        base = _strict_int_or_none(source_statement.get(start_field))
        if relative_position is None or base is None:
            continue
        if basis == "offset":
            return base + relative_position, origin
        source_text = source_statement.get(text_field)
        assert isinstance(source_text, str)
        return base + source_text[:relative_position].count("\n"), origin

    fallback_field = (
        "markdown_start_offset" if basis == "offset" else "markdown_start_line"
    )
    fallback = _strict_int_or_none(source_statement.get(fallback_field))
    return fallback, "statement_start"


def _common_locality(
    *,
    reference: dict[str, Any],
    source_statement: InternalReferenceResolverStatementPayload,
    clusters: tuple[_CandidateCluster, ...],
    statement_by_index: dict[int, InternalReferenceResolverStatementPayload],
) -> CandidateLocality:
    source_offset, offset_origin = _mention_coordinate(
        reference, source_statement, basis="offset"
    )
    candidate_offsets = [
        _strict_int_or_none(
            statement_by_index[cluster.representative_index].get(
                "markdown_start_offset"
            )
        )
        for cluster in clusters
    ]
    if source_offset is not None and all(
        value is not None for value in candidate_offsets
    ):
        return CandidateLocality("offset", source_offset, offset_origin)

    source_line, line_origin = _mention_coordinate(
        reference, source_statement, basis="line"
    )
    candidate_lines = [
        _strict_int_or_none(
            statement_by_index[cluster.representative_index].get("markdown_start_line")
        )
        for cluster in clusters
    ]
    if source_line is not None and all(value is not None for value in candidate_lines):
        return CandidateLocality("line", source_line, line_origin)

    return CandidateLocality("index", source_statement["index"], "statement_index")


def _candidate_coordinate(
    statement: InternalReferenceResolverStatementPayload,
    basis: LocalityBasis,
) -> int:
    if basis == "offset":
        coordinate = _strict_int_or_none(statement.get("markdown_start_offset"))
    elif basis == "line":
        coordinate = _strict_int_or_none(statement.get("markdown_start_line"))
    else:
        coordinate = statement["index"]
    if coordinate is None:
        raise ValueError(f"candidate is missing selected locality basis {basis!r}")
    return coordinate


def _direction_cue(raw: object) -> Direction | None:
    if not isinstance(raw, str):
        return None
    preceding = bool(_PRECEDING_CUE.search(raw))
    following = bool(_FOLLOWING_CUE.search(raw))
    if preceding == following:
        return None
    return "preceding" if preceding else "following"


def _resolution_diagnostic_envelope(
    *,
    parsed_type: str | None,
    parsed_label: str | None,
    clusters: tuple[_CandidateCluster, ...],
    ranked_clusters: tuple[_CandidateCluster, ...],
    chosen_index: int | None,
    reason: str,
    namespace: str,
    matching_fields: tuple[str, ...],
    locality: CandidateLocality | None,
    direction: Direction | None,
    self_removed_indices: tuple[int, ...],
    statement_by_index: dict[int, InternalReferenceResolverStatementPayload],
    tie_breaker: str | None,
    direction_used: bool = False,
) -> dict[str, Any]:
    rank_by_index = {
        cluster.representative_index: rank
        for rank, cluster in enumerate(ranked_clusters, start=1)
    }
    distances: dict[int, int] = {}
    if locality is not None:
        distances = {
            cluster.representative_index: _candidate_coordinate(
                statement_by_index[cluster.representative_index], locality.basis
            )
            - locality.source_coordinate
            for cluster in clusters
        }
    ordered_distances = [
        abs(distances[cluster.representative_index])
        for cluster in ranked_clusters
        if cluster.representative_index in distances
    ]
    runner_up_gap = (
        ordered_distances[1] - ordered_distances[0]
        if len(ordered_distances) > 1
        else None
    )
    candidates: list[dict[str, Any]] = []
    for cluster in sorted(
        clusters,
        key=lambda item: rank_by_index.get(item.representative_index, 10**9),
    ):
        index = cluster.representative_index
        statement = statement_by_index[index]
        signed_distance = distances.get(index)
        typed_suffix_match = False
        if namespace == "author_label":
            typed_suffix_match = _typed_label_suffix_match(
                statement,
                namespace="author_label",
                parsed_type=parsed_type,
                parsed_label=parsed_label,
            )
        elif namespace == "system_number":
            typed_suffix_match = _typed_label_suffix_match(
                statement,
                namespace="system_number",
                parsed_type=parsed_type,
                parsed_label=parsed_label,
            )
        rejection_reason: str | None = None
        if index != chosen_index:
            if direction_used and direction is not None and signed_distance is not None:
                candidate_direction: Direction = (
                    "preceding" if signed_distance < 0 else "following"
                )
                rejection_reason = (
                    "direction_mismatch"
                    if candidate_direction != direction
                    else "lower_rank"
                )
            else:
                rejection_reason = "lower_rank"
        candidates.append(
            {
                "index": index,
                "type": statement.get("type"),
                "typed_label_suffix_match": typed_suffix_match,
                "semantic_cluster_indices": list(cluster.member_indices),
                "signed_distance": signed_distance,
                "rank": rank_by_index.get(index, 1),
                "rejection_reason": rejection_reason,
            }
        )
    return {
        "schema_version": ABSOLUTE_RESOLUTION_DIAGNOSTIC_VERSION,
        "identity": {
            "namespace": namespace,
            "matching_fields": list(matching_fields),
            "parsed_type": parsed_type,
            "parsed_label": parsed_label,
        },
        "mention_context": {
            "locality_basis": locality.basis if locality is not None else None,
            "locality_origin": (
                locality.source_coordinate_origin if locality is not None else None
            ),
            "direction": direction,
        },
        "guards": {
            "self_removed_indices": list(self_removed_indices),
            "uniform_locality": locality is not None or len(clusters) <= 1,
        },
        "outcome": {
            "selected_index": chosen_index,
            "reason": reason,
            "tie_breaker": tie_breaker,
            "runner_up_gap": runner_up_gap,
        },
        "candidates": candidates,
    }


def _resolve_candidate_choice(
    *,
    reference: dict[str, Any],
    source_statement: InternalReferenceResolverStatementPayload,
    context: ResolutionContext,
    candidate_indices: tuple[int, ...],
    namespace: str,
    matching_fields: tuple[str, ...],
    unique_reason: str,
    parsed_type: str | None,
    parsed_label: str | None,
) -> CandidateResolutionDecision:
    statement_by_index = context.statement_by_index
    existing_candidates = tuple(
        sorted({index for index in candidate_indices if index in statement_by_index})
    )
    if not existing_candidates:
        diagnostic = _resolution_diagnostic_envelope(
            parsed_type=parsed_type,
            parsed_label=parsed_label,
            clusters=(),
            ranked_clusters=(),
            chosen_index=None,
            reason="not_found",
            namespace=namespace,
            matching_fields=matching_fields,
            locality=None,
            direction=_direction_cue(reference.get("raw")),
            self_removed_indices=(),
            statement_by_index=statement_by_index,
            tie_breaker=None,
        )
        return CandidateResolutionDecision(
            chosen_index=None,
            reason="not_found",
            diagnostics=(diagnostic,),
        )

    clustering_indices = tuple(
        sorted({*existing_candidates, source_statement["index"]})
    )
    all_clusters = _collapse_semantic_candidates(clustering_indices, context)
    source_cluster = next(
        (
            cluster
            for cluster in all_clusters
            if source_statement["index"] in cluster.member_indices
        ),
        None,
    )
    self_removed = (
        tuple(
            index
            for index in source_cluster.member_indices
            if index in existing_candidates
        )
        if source_cluster is not None
        else ()
    )
    clusters = tuple(
        cluster for cluster in all_clusters if cluster is not source_cluster
    )
    if not clusters:
        reason = "self_only" if self_removed else "not_found"
        diagnostic = _resolution_diagnostic_envelope(
            parsed_type=parsed_type,
            parsed_label=parsed_label,
            clusters=(),
            ranked_clusters=(),
            chosen_index=None,
            reason=reason,
            namespace=namespace,
            matching_fields=matching_fields,
            locality=None,
            direction=_direction_cue(reference.get("raw")),
            self_removed_indices=self_removed,
            statement_by_index=statement_by_index,
            tie_breaker=None,
        )
        return CandidateResolutionDecision(
            chosen_index=None,
            reason=reason,
            diagnostics=(diagnostic,),
        )
    if len(clusters) == 1:
        chosen = clusters[0].representative_index
        diagnostic = _resolution_diagnostic_envelope(
            parsed_type=parsed_type,
            parsed_label=parsed_label,
            clusters=clusters,
            ranked_clusters=clusters,
            chosen_index=chosen,
            reason=unique_reason,
            namespace=namespace,
            matching_fields=matching_fields,
            locality=None,
            direction=_direction_cue(reference.get("raw")),
            self_removed_indices=self_removed,
            statement_by_index=statement_by_index,
            tie_breaker=None,
        )
        return CandidateResolutionDecision(
            chosen_index=chosen,
            reason=unique_reason,
            diagnostics=(diagnostic,),
        )

    locality = _common_locality(
        reference=reference,
        source_statement=source_statement,
        clusters=clusters,
        statement_by_index=statement_by_index,
    )
    signed_distances = {
        cluster.representative_index: _candidate_coordinate(
            statement_by_index[cluster.representative_index], locality.basis
        )
        - locality.source_coordinate
        for cluster in clusters
    }
    direction = _direction_cue(reference.get("raw"))
    direction_pool = clusters
    direction_used = False
    if direction is not None:
        directed = tuple(
            cluster
            for cluster in clusters
            if (
                signed_distances[cluster.representative_index] < 0
                if direction == "preceding"
                else signed_distances[cluster.representative_index] > 0
            )
        )
        if directed:
            direction_pool = directed
            direction_used = len(directed) != len(clusters)

    ranked_pool = tuple(
        sorted(
            direction_pool,
            key=lambda cluster: (
                abs(signed_distances[cluster.representative_index]),
                0 if signed_distances[cluster.representative_index] < 0 else 1,
                _candidate_coordinate(
                    statement_by_index[cluster.representative_index], locality.basis
                ),
                cluster.representative_index,
            ),
        )
    )
    remaining = tuple(
        cluster for cluster in clusters if cluster not in set(ranked_pool)
    )
    ranked = ranked_pool + tuple(
        sorted(
            remaining,
            key=lambda cluster: (
                abs(signed_distances[cluster.representative_index]),
                cluster.representative_index,
            ),
        )
    )
    chosen = ranked[0].representative_index
    minimum_distance = abs(signed_distances[chosen])
    tied = tuple(
        cluster
        for cluster in direction_pool
        if abs(signed_distances[cluster.representative_index]) == minimum_distance
    )
    tie_breaker: str | None = None
    if direction_used:
        reason = "duplicate_direction_tiebreak"
        tie_breaker = f"explicit_{direction}"
    elif len(tied) > 1 and {
        signed_distances[cluster.representative_index] < 0 for cluster in tied
    } == {False, True}:
        reason = "duplicate_direction_tiebreak"
        tie_breaker = "preceding_on_equal_distance"
    elif len(tied) > 1:
        reason = "deterministic_tie_break"
        tie_breaker = "stable_document_order"
    else:
        reason = f"duplicate_nearest_{locality.basis}"

    diagnostic = _resolution_diagnostic_envelope(
        parsed_type=parsed_type,
        parsed_label=parsed_label,
        clusters=clusters,
        ranked_clusters=ranked,
        chosen_index=chosen,
        reason=reason,
        namespace=namespace,
        matching_fields=matching_fields,
        locality=locality,
        direction=direction,
        self_removed_indices=self_removed,
        statement_by_index=statement_by_index,
        tie_breaker=tie_breaker,
        direction_used=direction_used,
    )
    return CandidateResolutionDecision(
        chosen_index=chosen,
        reason=reason,
        diagnostics=(diagnostic,),
    )


def _state_for_decisions(
    *,
    decisions: list[CandidateResolutionDecision],
    source_statement: InternalReferenceResolverStatementPayload,
    context: ResolutionContext,
    sub_locator: str | None,
) -> ReferenceResolutionState | None:
    resolved_indices: list[int] = []
    diagnostics: list[dict[str, Any]] = []
    methods: list[str] = []
    for decision in decisions:
        diagnostics.extend(decision.diagnostics)
        if decision.chosen_index is not None:
            resolved_indices.append(decision.chosen_index)
            methods.append(decision.reason)
    if not resolved_indices:
        return None
    method = next(
        (
            item
            for item in methods
            if item
            not in {
                "exact_unique_author_label",
                "exact_remapped_target",
                "system_number_fallback",
            }
        ),
        methods[0],
    )
    return _resolution_state_from_indices(
        indices=list(dict.fromkeys(resolved_indices)),
        source_statement=source_statement,
        context=context,
        preferred_primary=resolved_indices[0],
        method=method,
        candidate_resolutions=tuple(diagnostics),
        sub_locator=sub_locator,
    )


def _diagnostics_for_decisions(
    decisions: list[CandidateResolutionDecision],
) -> tuple[dict[str, Any], ...]:
    return tuple(
        diagnostic for decision in decisions for diagnostic in decision.diagnostics
    )


def _resolve_primary_absolute_reference(
    ref_copy: dict[str, Any],
    *,
    statement: InternalReferenceResolverStatementPayload,
    context: ResolutionContext,
) -> tuple[ReferenceResolutionState, AbsoluteReferenceIdentity]:
    reference_identity = AbsoluteReferenceIdentity.from_reference_payload(ref_copy)
    sub_locator = parse_sub_locator(ref_copy.get("raw"))
    ref_copy.pop("resolution_confidence", None)
    ref_copy.pop("mention_markdown_offset", None)
    ref_copy.pop("mention_markdown_line", None)

    if is_citation_reference(ref_copy):
        state = ReferenceResolutionState(
            indices=(),
            primary_index=None,
            resolved_type=None,
            method="external_locator",
            sub_locator=sub_locator,
        )
        state.apply_to_payload(ref_copy)
        return state, reference_identity

    parsed_type = reference_identity.statement_type
    parsed_label = reference_identity.parsed_label
    attempted_decisions: list[CandidateResolutionDecision] = []
    author_labels: list[str] = []
    if parsed_type == "assumption":
        author_labels = [
            label
            for raw_label in parse_assumption_labels(ref_copy.get("raw"))
            if (label := normalize_label(raw_label)) is not None
        ]
    elif parsed_label is not None:
        author_labels = [parsed_label]

    if parsed_type is not None and author_labels:
        author_decisions: list[CandidateResolutionDecision] = []
        for label in author_labels:
            candidates = context.statement_identities.candidates(
                namespace="author_label",
                statement_type=parsed_type,
                label=label,
            )
            if not candidates:
                continue
            decision = _resolve_candidate_choice(
                reference=ref_copy,
                source_statement=statement,
                context=context,
                candidate_indices=candidates,
                namespace="author_label",
                matching_fields=("canonical_type", "author_label"),
                unique_reason="exact_unique_author_label",
                parsed_type=parsed_type,
                parsed_label=parsed_label,
            )
            author_decisions.append(decision)
        attempted_decisions.extend(author_decisions)
        author_state = _state_for_decisions(
            decisions=author_decisions,
            source_statement=statement,
            context=context,
            sub_locator=sub_locator,
        )
        if author_state is not None:
            author_state.apply_to_payload(ref_copy)
            return author_state, reference_identity
        if any(decision.reason == "self_only" for decision in author_decisions):
            state = ReferenceResolutionState(
                indices=(),
                primary_index=None,
                resolved_type=None,
                method="self_only",
                candidate_resolutions=_diagnostics_for_decisions(author_decisions),
                sub_locator=sub_locator,
            )
            state.apply_to_payload(ref_copy)
            return state, reference_identity

    structured_target = StructuredTargetIdentity.from_reference_payload(ref_copy)
    if structured_target is not None and structured_target.status != "not_found":
        target_candidates = (
            (structured_target.statement_index,)
            if structured_target.statement_index is not None
            else structured_target.candidate_statement_indices
        )
        target_candidates = context.existing_statement_indices(target_candidates)
        target_decision = _resolve_candidate_choice(
            reference=ref_copy,
            source_statement=statement,
            context=context,
            candidate_indices=target_candidates,
            namespace="remapped_target",
            matching_fields=("target_identity.statement_index",),
            unique_reason="exact_remapped_target",
            parsed_type=parsed_type,
            parsed_label=parsed_label,
        )
        attempted_decisions.append(target_decision)
        target_state = _state_for_decisions(
            decisions=[target_decision],
            source_statement=statement,
            context=context,
            sub_locator=sub_locator,
        )
        if target_state is not None:
            target_state.apply_to_payload(ref_copy)
            return target_state, reference_identity
        if target_decision.reason == "self_only":
            state = ReferenceResolutionState(
                indices=(),
                primary_index=None,
                resolved_type=None,
                method="self_only",
                candidate_resolutions=target_decision.diagnostics,
                sub_locator=sub_locator,
            )
            state.apply_to_payload(ref_copy)
            return state, reference_identity

    system_decisions: list[CandidateResolutionDecision] = []
    if parsed_type is not None and author_labels:
        for label in author_labels:
            candidates = context.statement_identities.candidates(
                namespace="system_number",
                statement_type=parsed_type,
                label=label,
            )
            if not candidates:
                continue
            decision = _resolve_candidate_choice(
                reference=ref_copy,
                source_statement=statement,
                context=context,
                candidate_indices=candidates,
                namespace="system_number",
                matching_fields=("canonical_type", "system_number"),
                unique_reason="system_number_fallback",
                parsed_type=parsed_type,
                parsed_label=parsed_label,
            )
            system_decisions.append(decision)
        attempted_decisions.extend(system_decisions)
        system_state = _state_for_decisions(
            decisions=system_decisions,
            source_statement=statement,
            context=context,
            sub_locator=sub_locator,
        )
        if system_state is not None:
            system_state.apply_to_payload(ref_copy)
            return system_state, reference_identity

    state = ReferenceResolutionState(
        indices=(),
        primary_index=None,
        resolved_type=None,
        method=(
            "self_only"
            if any(decision.reason == "self_only" for decision in system_decisions)
            else "not_found"
        ),
        candidate_resolutions=_diagnostics_for_decisions(attempted_decisions),
        sub_locator=sub_locator,
    )
    state.apply_to_payload(ref_copy)
    return state, reference_identity


def resolve_single_absolute_reference(
    ref_copy: dict[str, Any],
    *,
    statement: InternalReferenceResolverStatementPayload,
    context: ResolutionContext,
    stats: ResolutionStats,
    link_equation_bboxes: bool,
    bbox_near_window: int,
    bbox_global_fallback: bool,
    bbox_anchor_topk: int,
) -> tuple[ReferenceResolutionState, AbsoluteReferenceIdentity]:
    state, reference_identity = _resolve_primary_absolute_reference(
        ref_copy,
        statement=statement,
        context=context,
    )

    if state.method == "external_locator":
        return state, reference_identity

    provisional_locator = (
        parse_equation_locator(ref_copy.get("raw"), equation_typed=True)
        if ref_copy.get("equation_reference") is not True
        else None
    )
    if (
        provisional_locator is not None
        and provisional_locator.surface_kind == "bare_parenthetical"
    ):
        label = provisional_locator.canonical_label
        bbox_index = context.bbox_index if link_equation_bboxes else None
        formula_paren_corroboration = bool(
            bbox_index
            and any(
                is_formula_classified_bbox_block(bbox_index["blocks"][position])
                for position in bbox_index["paren_eq_to_blocks"].get(label, [])
            )
        )
        corroborated = bool(context.equation_statement_registry.get(label)) or bool(
            bbox_index
            and (bbox_index["tag_to_blocks"].get(label) or formula_paren_corroboration)
        )
        if corroborated:
            ref_copy["equation_reference"] = True
            ref_copy["equation_labels"] = [label]

    if ref_copy.get("equation_reference"):
        parsed_type = reference_identity.statement_type or normalize_type(
            ref_copy.get("_parsed_type")
        )
        prefer_statement_target = bool(
            parsed_type
            or (
                reference_identity.target_label
                and not ref_copy.get("equation_reference")
            )
        )
        linked_indices = _link_equation_reference(
            ref_copy,
            statement=statement,
            context=context,
            stats=stats,
            bbox_near_window=bbox_near_window,
            bbox_global_fallback=bbox_global_fallback,
            bbox_anchor_topk=bbox_anchor_topk,
            allow_statement_links=not prefer_statement_target,
            locate_geometry=link_equation_bboxes,
        )

        combined = (
            set(state.indices) if prefer_statement_target else set(linked_indices)
        )
        combined_indices = sorted(combined)
        state = _resolution_state_from_indices(
            indices=combined_indices,
            source_statement=statement,
            context=context,
            preferred_primary=state.primary_index,
            method=state.method,
            candidate_resolutions=state.candidate_resolutions,
            sub_locator=state.sub_locator,
        )
        state.apply_to_payload(ref_copy)

        if (
            prefer_statement_target
            and not combined
            and equation_link_is_bbox_only(ref_copy.get("equation_link"))
        ):
            state = ReferenceResolutionState(
                indices=state.indices,
                primary_index=state.primary_index,
                resolved_type=state.resolved_type,
                method="equation_fallback_rejected_statement_preferred",
                candidate_resolutions=state.candidate_resolutions,
                sub_locator=state.sub_locator,
            )
            state.apply_to_payload(ref_copy)
    return state, reference_identity
