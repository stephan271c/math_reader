"""Extraction-time statement and proof location evidence policy."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
import logging
import math
from typing import TYPE_CHECKING, Literal, TypedDict

from doc_processing.layout.layout_region_types import LineRegion, PdfRegion
from doc_processing.matching.tokens import find_token_sequence_matches
from doc_processing.statement_location_contracts import (
    ProductionGeometrySlice,
    ProductionStatementLocation,
    ProductionTextLocation,
)
from doc_processing.statement_span_validation import StatementSpanValidation
from doc_processing.text_spans import TextSpan

from .statement_location_contracts import (
    BOUNDARY_EVIDENCE_VALUES,
    MAX_LOCATION_EVIDENCE_ATOMS,
    SHORT_MISMATCH_UNBOUNDED_ANOMALY,
    STATEMENT_LOCATION_METHODS,
    STATEMENT_LOCATION_POLICY_ID,
    STATEMENT_LOCATION_SCHEMA_VERSION,
    BoundaryEvidence,
    LocationAtomSourceKind,
    StatementLocationMethod,
    is_atomic_chunk_protection_eligible,
    location_atom_dedup_key,
    location_atom_document_order_key,
    location_atom_strength_key,
)

from .prepared_statement_search import (
    PreparedStatementSearchContext,
    PreparedStatementSearchQuery,
    PreparedStatementSearchScope,
    prepared_scope_key,
)
from .statement_offsets import StatementRecoveryCandidate

if TYPE_CHECKING:
    from .statement_location import SpanLocationEvidence, StatementRowLocationResult


SHORT_MISMATCH_SOURCE_TOKEN_LIMIT = 20
LocationAtomFragmentShape = Literal["prefix", "suffix", "internal"]
logger = logging.getLogger(__name__)

_STRUCTURAL_BOUNDARY_EVIDENCE = frozenset(
    {
        "proof_boundary",
        "next_statement",
        "previous_statement",
        "paragraph_boundary",
        "part_boundary",
    }
)


class StatementLocationSpanPayload(TypedDict):
    start_offset: int
    end_offset: int


class ProductionTextLocationPayload(TypedDict):
    source_kind: LocationAtomSourceKind
    source_order: int
    span: StatementLocationSpanPayload
    role: Literal["canonical", "best_effort"]
    navigation: bool
    atomic_chunk_protection: bool


class ProductionGeometrySlicePayload(TypedDict):
    text_location_index: int
    span: StatementLocationSpanPayload
    pdf_regions: list[PdfRegion]
    line_regions: list[LineRegion]


class StatementLocationPayload(TypedDict):
    schema_version: Literal["statement-location-v1"]
    text_locations: list[ProductionTextLocationPayload]
    geometry_slices: list[ProductionGeometrySlicePayload]


@dataclass(frozen=True, slots=True)
class StatementLocationAtom:
    """One tight, independently consumable statement or proof location atom."""

    source_kind: LocationAtomSourceKind
    span: TextSpan
    method: StatementLocationMethod
    start_evidence: BoundaryEvidence
    end_evidence: BoundaryEvidence
    canonical: bool
    fragment_shape: LocationAtomFragmentShape | None
    source_order: int
    anomalies: tuple[str, ...] = ()
    tie_count: int = 1
    candidate_truncated: bool = False
    pdf_regions: tuple[PdfRegion, ...] = ()
    line_regions: tuple[LineRegion, ...] = ()

    def __post_init__(self) -> None:
        if self.source_kind not in {"statement", "proof"}:
            raise ValueError("location atom requires a known source kind")
        if not isinstance(self.span, TextSpan) or self.span.start >= self.span.end:
            raise ValueError("location atom requires a non-empty TextSpan")
        if self.method not in STATEMENT_LOCATION_METHODS or self.method == "unlocated":
            raise ValueError("location atom requires a located method")
        if (
            self.start_evidence not in BOUNDARY_EVIDENCE_VALUES
            or self.end_evidence not in BOUNDARY_EVIDENCE_VALUES
        ):
            raise ValueError("location atom requires known boundary evidence")
        if self.fragment_shape not in {None, "prefix", "suffix", "internal"}:
            raise ValueError("location atom requires a known fragment shape")
        if (
            not isinstance(self.source_order, int)
            or isinstance(self.source_order, bool)
            or self.source_order < 0
        ):
            raise ValueError("location atom source order must be non-negative")
        if (
            not isinstance(self.tie_count, int)
            or isinstance(self.tie_count, bool)
            or self.tie_count < 0
        ):
            raise ValueError("location atom tie count must be non-negative")
        if len(set(self.anomalies)) != len(self.anomalies):
            raise ValueError("location atom anomalies must be unique")

    @property
    def atomic_chunk_protection(self) -> bool:
        return is_atomic_chunk_protection_eligible(
            span_present=True,
            method=self.method,
            anomalies=self.anomalies,
            tie_count=self.tie_count,
            candidate_truncated=self.candidate_truncated,
        )

    def as_payload(self) -> dict[str, object]:
        return {
            "anomalies": list(self.anomalies),
            "atomic_chunk_protection": self.atomic_chunk_protection,
            "boundary_evidence": {
                "end": self.end_evidence,
                "start": self.start_evidence,
            },
            "candidate_truncated": self.candidate_truncated,
            "canonical": self.canonical,
            "fragment_shape": self.fragment_shape,
            "line_regions": list(self.line_regions),
            "method": self.method,
            "pdf_regions": list(self.pdf_regions),
            "source_kind": self.source_kind,
            "source_order": self.source_order,
            "span": {
                "end_offset": self.span.end,
                "start_offset": self.span.start,
            },
            "tie_count": self.tie_count,
        }


@dataclass(frozen=True, slots=True)
class PartLocalAtomProjection:
    """Final statement authority and unprojected proof atoms for one owner."""

    prepared_scope: PreparedStatementSearchScope
    proof_text: str | None
    statement_atoms: tuple[StatementLocationAtom, ...]
    proof_atoms: tuple[StatementLocationAtom, ...]


def _atom_strength_key(atom: StatementLocationAtom) -> tuple[int, int, int]:
    return (
        *location_atom_strength_key(canonical=atom.canonical, method=atom.method),
        atom.source_order,
    )


def normalize_statement_location_atoms(
    atoms: Sequence[StatementLocationAtom],
    *,
    part_key: tuple[str, int, int] | None = None,
) -> tuple[StatementLocationAtom, ...]:
    """Deduplicate, deterministically bound, and order safe atom proposals."""

    by_span: dict[tuple[LocationAtomSourceKind, int, int], StatementLocationAtom] = {}
    for atom in atoms:
        key = location_atom_dedup_key(
            source_kind=atom.source_kind,
            start=atom.span.start,
            end=atom.span.end,
        )
        current = by_span.get(key)
        if current is None or _atom_strength_key(atom) < _atom_strength_key(current):
            by_span[key] = atom
    retained = sorted(
        by_span.values(),
        key=lambda atom: (
            *_atom_strength_key(atom),
            *location_atom_document_order_key(
                source_kind=atom.source_kind,
                start=atom.span.start,
                end=atom.span.end,
            ),
        ),
    )[:MAX_LOCATION_EVIDENCE_ATOMS]
    overflow_count = len(by_span) - len(retained)
    if overflow_count:
        logger.warning(
            "Location atom proposals exceeded the durable bound: "
            "part_key=%s source_kind=%s overflow_count=%d retained_count=%d",
            part_key or ("unknown", 0, 0),
            ",".join(sorted({atom.source_kind for atom in by_span.values()})),
            overflow_count,
            len(retained),
        )
    return tuple(
        sorted(
            retained,
            key=lambda atom: (
                *location_atom_document_order_key(
                    source_kind=atom.source_kind,
                    start=atom.span.start,
                    end=atom.span.end,
                ),
                *_atom_strength_key(atom),
            ),
        )
    )


def _minimum_atom_support(query_token_count: int) -> int:
    return min(8, max(6, math.ceil(query_token_count * 0.20)))


def _primary_location_atom(
    location: SpanLocationEvidence,
    *,
    source_kind: LocationAtomSourceKind,
    canonical: bool,
    fragment_shape: LocationAtomFragmentShape | None,
    source_order: int = 0,
) -> StatementLocationAtom | None:
    if location.document_span is None or location.location_method == "unlocated":
        return None
    atom = StatementLocationAtom(
        source_kind=source_kind,
        span=TextSpan(*location.document_span),
        method=location.location_method,
        start_evidence=location.start_evidence,
        end_evidence=location.end_evidence,
        canonical=canonical,
        fragment_shape=fragment_shape,
        source_order=source_order,
        anomalies=location.anomalies,
        tie_count=location.tie_count,
        candidate_truncated=location.candidate_truncated,
    )
    return atom if canonical or atom.atomic_chunk_protection else None


def _supported_island_atoms(
    candidate: StatementRecoveryCandidate,
    *,
    source_kind: LocationAtomSourceKind,
    scope: PreparedStatementSearchScope,
    query: PreparedStatementSearchQuery,
    search_context: PreparedStatementSearchContext,
) -> tuple[StatementLocationAtom, ...]:
    group = candidate.alignment_group
    if group is None or len(group.supported_islands) < 2 or candidate.tier_truncated:
        return ()
    minimum_support = _minimum_atom_support(len(query.token_values))
    atoms: list[StatementLocationAtom] = []
    for island in group.supported_islands:
        if len(island.supported_pairs) < minimum_support:
            continue
        local_values = scope.token_values[
            island.source_token_span[0] : island.source_token_span[1]
        ]
        if not local_values:
            continue
        occurrence_count = len(
            find_token_sequence_matches(scope.token_values, local_values)
        )
        if occurrence_count != 1:
            continue
        evidence = search_context.token_evidence.collect(
            query.token_values,
            local_values,
        )
        if (
            evidence.ordered_match_count < minimum_support
            or evidence.candidate_precision < 0.85
        ):
            continue
        first_query = island.query_token_span[0]
        last_query = island.query_token_span[1] - 1
        fragment_shape: LocationAtomFragmentShape
        if first_query == 0:
            fragment_shape = "prefix"
        elif last_query == len(query.token_values) - 1:
            fragment_shape = "suffix"
        else:
            fragment_shape = "internal"
        atom = StatementLocationAtom(
            source_kind=source_kind,
            span=TextSpan(
                scope.document_start + island.span[0],
                scope.document_start + island.span[1],
            ),
            method="weak_interval",
            start_evidence=(
                "ordered_alignment"
                if fragment_shape != "suffix"
                else "matched_interval"
            ),
            end_evidence=(
                "ordered_alignment"
                if fragment_shape != "prefix"
                else "matched_interval"
            ),
            canonical=False,
            fragment_shape=fragment_shape,
            source_order=island.source_order,
            tie_count=occurrence_count,
        )
        if atom.atomic_chunk_protection:
            atoms.append(atom)
    return tuple(atoms)


def atoms_for_selected_candidate(
    candidate: StatementRecoveryCandidate | None,
    location: SpanLocationEvidence,
    *,
    source_kind: LocationAtomSourceKind,
    canonical: bool,
    scope: PreparedStatementSearchScope,
    query: PreparedStatementSearchQuery,
    search_context: PreparedStatementSearchContext,
) -> tuple[StatementLocationAtom, ...]:
    atoms: list[StatementLocationAtom] = []
    if canonical:
        primary = _primary_location_atom(
            location,
            source_kind=source_kind,
            canonical=True,
            fragment_shape=None,
        )
        if primary is not None:
            atoms.append(primary)
    islands = (
        _supported_island_atoms(
            candidate,
            source_kind=source_kind,
            scope=scope,
            query=query,
            search_context=search_context,
        )
        if candidate is not None
        else ()
    )
    if islands:
        atoms.extend(islands)
    elif not canonical:
        primary = _primary_location_atom(
            location,
            source_kind=source_kind,
            canonical=False,
            fragment_shape=candidate.fragment_shape if candidate is not None else None,
        )
        if primary is not None:
            atoms.append(primary)
    return normalize_statement_location_atoms(
        atoms,
        part_key=prepared_scope_key(scope),
    )


def _spans_overlap(first: TextSpan, second: TextSpan) -> bool:
    return first.start < second.end and second.start < first.end


def _subtract_statement_spans(
    proof_span: TextSpan,
    statement_spans: Sequence[TextSpan],
) -> tuple[TextSpan, ...]:
    """Subtract a small sorted set of half-open spans without rebuilding a hull."""

    residuals = [proof_span]
    for statement_span in sorted(
        statement_spans, key=lambda span: (span.start, span.end)
    ):
        next_residuals: list[TextSpan] = []
        for residual in residuals:
            if not _spans_overlap(residual, statement_span):
                next_residuals.append(residual)
                continue
            if residual.start < statement_span.start:
                next_residuals.append(
                    TextSpan(residual.start, min(residual.end, statement_span.start))
                )
            if statement_span.end < residual.end:
                next_residuals.append(
                    TextSpan(max(residual.start, statement_span.end), residual.end)
                )
        residuals = next_residuals
        if not residuals:
            break
    return tuple(residuals)


def _qualified_proof_residual(
    atom: StatementLocationAtom,
    residual: TextSpan,
    *,
    scope: PreparedStatementSearchScope,
    query: PreparedStatementSearchQuery,
    search_context: PreparedStatementSearchContext,
) -> StatementLocationAtom | None:
    local_start = residual.start - scope.document_start
    local_end = residual.end - scope.document_start
    if not 0 <= local_start < local_end <= len(scope.raw_text):
        return None
    token_start, token_end = scope.token_range(local_start, local_end)
    local_values = scope.token_values[token_start:token_end]
    minimum_support = _minimum_atom_support(len(query.token_values))
    if len(local_values) < minimum_support:
        return None
    occurrence_count = len(
        find_token_sequence_matches(scope.token_values, local_values)
    )
    if occurrence_count != 1:
        return None
    evidence = search_context.token_evidence.collect(
        query.token_values,
        local_values,
    )
    if (
        evidence.ordered_match_count < minimum_support
        or evidence.candidate_precision < 0.85
    ):
        return None

    fragment_shape: LocationAtomFragmentShape
    if residual.start == atom.span.start:
        fragment_shape = "prefix"
    elif residual.end == atom.span.end:
        fragment_shape = "suffix"
    else:
        fragment_shape = "internal"
    projected = StatementLocationAtom(
        source_kind="proof",
        span=residual,
        method="weak_interval",
        start_evidence=(
            atom.start_evidence
            if residual.start == atom.span.start
            else "ordered_alignment"
        ),
        end_evidence=(
            atom.end_evidence if residual.end == atom.span.end else "ordered_alignment"
        ),
        canonical=False,
        fragment_shape=fragment_shape,
        source_order=atom.source_order,
        anomalies=atom.anomalies,
        tie_count=occurrence_count,
        candidate_truncated=atom.candidate_truncated,
    )
    return projected if projected.atomic_chunk_protection else None


def project_part_local_proof_atoms(
    rows: Sequence[PartLocalAtomProjection],
    *,
    context: PreparedStatementSearchContext,
) -> tuple[tuple[StatementLocationAtom, ...], ...]:
    """Project unowned proof fragments around final same-part statements."""

    resolved = [row.proof_atoms for row in rows]
    indices_by_scope: dict[tuple[str, int, int], list[int]] = {}
    for owner_index, row in enumerate(rows):
        indices_by_scope.setdefault(prepared_scope_key(row.prepared_scope), []).append(
            owner_index
        )

    for part_key, owner_indices in indices_by_scope.items():
        canonical_statements = [
            (owner_index, atom)
            for owner_index in owner_indices
            for atom in rows[owner_index].statement_atoms
            if atom.canonical
        ]
        overlap_count = 0
        removed_character_count = 0
        retained_residual_count = 0
        for owner_index in owner_indices:
            row = rows[owner_index]
            if not row.proof_atoms or not row.proof_text:
                continue
            query = context.prepare_query(row.proof_text)
            projected_atoms: list[StatementLocationAtom] = []
            for atom in row.proof_atoms:
                if atom.canonical:
                    projected_atoms.append(atom)
                    continue
                blockers = [
                    statement_atom.span
                    for statement_owner, statement_atom in canonical_statements
                    if statement_owner != owner_index
                    and _spans_overlap(atom.span, statement_atom.span)
                ]
                if not blockers:
                    projected_atoms.append(atom)
                    continue
                overlap_count += len(blockers)
                residuals = _subtract_statement_spans(atom.span, blockers)
                removed_character_count += (atom.span.end - atom.span.start) - sum(
                    residual.end - residual.start for residual in residuals
                )
                retained: list[StatementLocationAtom] = []
                for residual in residuals:
                    residual_atom = _qualified_proof_residual(
                        atom,
                        residual,
                        scope=row.prepared_scope,
                        query=query,
                        search_context=context,
                    )
                    if residual_atom is not None:
                        retained.append(residual_atom)
                retained_residual_count += len(retained)
                projected_atoms.extend(retained)
            resolved[owner_index] = normalize_statement_location_atoms(
                projected_atoms,
                part_key=part_key,
            )
        if overlap_count:
            logger.info(
                "Projected part-local location atom conflicts: "
                "part_key=%s source_kind=proof overlap_count=%d "
                "removed_character_count=%d retained_residual_count=%d",
                part_key,
                overlap_count,
                removed_character_count,
                retained_residual_count,
            )
    return tuple(resolved)


def resolve_part_local_atom_conflicts(
    row_results: Sequence[StatementRowLocationResult],
    *,
    context: PreparedStatementSearchContext,
) -> list[StatementRowLocationResult]:
    """Project weak proof atoms around other owners' canonical statements."""

    projected = project_part_local_proof_atoms(
        tuple(
            PartLocalAtomProjection(
                prepared_scope=result.prepared_scope,
                proof_text=result.proof_text,
                statement_atoms=result.statement_atoms,
                proof_atoms=result.proof_atoms,
            )
            for result in row_results
        ),
        context=context,
    )
    return [
        replace(result, proof_atoms=proof_atoms)
        for result, proof_atoms in zip(row_results, projected, strict=True)
    ]


def statement_location_is_canonical(
    location: SpanLocationEvidence,
    validation: StatementSpanValidation,
) -> bool:
    return (
        location.document_span is not None
        and location.location_method
        in {"exact_raw", "exact_normalized", "aligned_two_sided"}
        and validation.accepted
    )


def apply_statement_highlight_safety_guard(
    location: SpanLocationEvidence,
    validation: StatementSpanValidation,
) -> SpanLocationEvidence:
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


def _atom_is_independently_safe(atom: StatementLocationAtom) -> bool:
    """Require every safety fact before granting a production capability."""

    return is_atomic_chunk_protection_eligible(
        span_present=True,
        method=atom.method,
        anomalies=atom.anomalies,
        tie_count=atom.tie_count,
        candidate_truncated=atom.candidate_truncated,
    )


def project_statement_location_for_production(
    atoms: Sequence[StatementLocationAtom],
    *,
    source_kind: LocationAtomSourceKind,
    canonical_offsets: tuple[int, int] | None,
) -> ProductionStatementLocation:
    """Publish a canonical span or every independently safe supported atom."""

    selected = select_primary_location_atom(
        atoms,
        source_kind=source_kind,
        canonical_offsets=canonical_offsets,
    )
    if selected is None:
        return ProductionStatementLocation()

    normalized_atoms = normalize_statement_location_atoms(atoms)
    text_atoms = (
        (selected,)
        if selected.canonical
        else tuple(
            atom
            for atom in normalized_atoms
            if not atom.canonical and _atom_is_independently_safe(atom)
        )
    )
    geometry_owners = (
        tuple(
            (0, atom)
            for atom in normalized_atoms
            if _atom_is_independently_safe(atom)
            and selected.span.start <= atom.span.start
            and atom.span.end <= selected.span.end
            and (atom.pdf_regions or atom.line_regions)
        )
        if selected.canonical
        else tuple(
            (index, atom)
            for index, atom in enumerate(text_atoms)
            if atom.pdf_regions or atom.line_regions
        )
    )
    return ProductionStatementLocation(
        text_locations=tuple(
            ProductionTextLocation(
                source_kind=source_kind,
                source_order=atom.source_order,
                span=atom.span,
                role="canonical" if atom.canonical else "best_effort",
                navigation=True,
                atomic_chunk_protection=True,
            )
            for atom in text_atoms
        ),
        geometry_slices=tuple(
            ProductionGeometrySlice(
                text_location_index=index,
                span=atom.span,
                pdf_regions=atom.pdf_regions,
                line_regions=atom.line_regions,
            )
            for index, atom in geometry_owners
        ),
    )


def select_primary_location_atom(
    atoms: Sequence[StatementLocationAtom],
    *,
    source_kind: LocationAtomSourceKind,
    canonical_offsets: tuple[int, int] | None,
) -> StatementLocationAtom | None:
    """Prefer the complete location, else the strongest safe contiguous atom."""

    normalized_atoms = normalize_statement_location_atoms(atoms)
    if any(atom.source_kind != source_kind for atom in normalized_atoms):
        raise ValueError("location atoms must match the production source kind")

    canonical_atoms = [atom for atom in normalized_atoms if atom.canonical]
    if canonical_offsets is None:
        if canonical_atoms:
            raise ValueError("canonical evidence requires canonical offsets")
    else:
        canonical_span = TextSpan(*canonical_offsets)
        if len(canonical_atoms) != 1 or canonical_atoms[0].span != canonical_span:
            raise ValueError("canonical evidence must agree exactly with its offsets")
        if canonical_atoms[0].method not in {
            "exact_raw",
            "exact_normalized",
            "aligned_two_sided",
        }:
            raise ValueError("canonical evidence requires a canonical rich method")

    if canonical_atoms:
        canonical_atom = canonical_atoms[0]
        if _atom_is_independently_safe(canonical_atom):
            return canonical_atom

    safe_atoms = sorted(
        (
            atom
            for atom in normalized_atoms
            if not atom.canonical and _atom_is_independently_safe(atom)
        ),
        key=lambda atom: (
            *_atom_strength_key(atom),
            atom.span.start,
            atom.span.end,
        ),
    )
    return safe_atoms[0] if safe_atoms else None


def _span_payload(span: TextSpan) -> StatementLocationSpanPayload:
    return {"start_offset": span.start, "end_offset": span.end}


def _production_location_payload(
    location: ProductionStatementLocation,
) -> StatementLocationPayload:
    return {
        "schema_version": "statement-location-v1",
        "text_locations": [
            {
                "source_kind": text_location.source_kind,
                "source_order": text_location.source_order,
                "span": _span_payload(text_location.span),
                "role": text_location.role,
                "navigation": text_location.navigation,
                "atomic_chunk_protection": (text_location.atomic_chunk_protection),
            }
            for text_location in location.text_locations
        ],
        "geometry_slices": [
            {
                "text_location_index": geometry.text_location_index,
                "span": _span_payload(geometry.span),
                "pdf_regions": list(geometry.pdf_regions),
                "line_regions": list(geometry.line_regions),
            }
            for geometry in location.geometry_slices
        ],
    }


def rich_statement_location_payload(
    location: SpanLocationEvidence,
    validation: StatementSpanValidation,
    *,
    highlight_scope: Literal["statement", "proof"] = "statement",
    atoms: Sequence[StatementLocationAtom] = (),
) -> dict[str, object]:
    """Serialize rich extraction evidence for diagnostics, never publication."""

    if highlight_scope == "statement":
        location = apply_statement_highlight_safety_guard(location, validation)
    expected_source_kind: LocationAtomSourceKind = highlight_scope
    normalized_atoms = normalize_statement_location_atoms(atoms)
    if any(atom.source_kind != expected_source_kind for atom in normalized_atoms):
        raise ValueError("location atoms must match their evidence source kind")
    canonical = statement_location_is_canonical(location, validation)
    canonical_atoms = [atom for atom in normalized_atoms if atom.canonical]
    if canonical_atoms and (
        not canonical
        or location.document_span is None
        or len(canonical_atoms) != 1
        or canonical_atoms[0].span != TextSpan(*location.document_span)
    ):
        raise ValueError("canonical location atom must match canonical row evidence")
    return {
        "atoms": [atom.as_payload() for atom in normalized_atoms],
        "policy_id": STATEMENT_LOCATION_POLICY_ID,
        "schema_version": STATEMENT_LOCATION_SCHEMA_VERSION,
    }


def statement_location_payload(
    location: SpanLocationEvidence,
    validation: StatementSpanValidation,
    *,
    highlight_scope: Literal["statement", "proof"] = "statement",
    atoms: Sequence[StatementLocationAtom] = (),
) -> StatementLocationPayload:
    if highlight_scope == "statement":
        location = apply_statement_highlight_safety_guard(location, validation)
    expected_source_kind: LocationAtomSourceKind = highlight_scope
    finalized_atoms = tuple(
        replace(
            atom,
            anomalies=tuple(sorted(set(atom.anomalies) | set(location.anomalies))),
            tie_count=max(atom.tie_count, location.tie_count),
            candidate_truncated=(
                atom.candidate_truncated or location.candidate_truncated
            ),
        )
        if location.document_span is not None
        and atom.span == TextSpan(*location.document_span)
        else atom
        for atom in atoms
    )
    normalized_atoms = normalize_statement_location_atoms(finalized_atoms)
    if any(atom.source_kind != expected_source_kind for atom in normalized_atoms):
        raise ValueError("location atoms must match their evidence source kind")
    canonical = statement_location_is_canonical(location, validation)
    canonical_atoms = [atom for atom in normalized_atoms if atom.canonical]
    if canonical and not canonical_atoms:
        assert location.document_span is not None
        normalized_atoms = normalize_statement_location_atoms(
            (
                *normalized_atoms,
                StatementLocationAtom(
                    source_kind=expected_source_kind,
                    span=TextSpan(*location.document_span),
                    method=location.location_method,
                    start_evidence=location.start_evidence,
                    end_evidence=location.end_evidence,
                    canonical=True,
                    fragment_shape=None,
                    source_order=0,
                    anomalies=location.anomalies,
                    tie_count=location.tie_count,
                    candidate_truncated=location.candidate_truncated,
                ),
            )
        )
    projected = project_statement_location_for_production(
        normalized_atoms,
        source_kind=expected_source_kind,
        canonical_offsets=location.document_span if canonical else None,
    )
    return _production_location_payload(projected)


__all__ = [
    "SHORT_MISMATCH_SOURCE_TOKEN_LIMIT",
    "LocationAtomFragmentShape",
    "LocationAtomSourceKind",
    "PartLocalAtomProjection",
    "StatementLocationAtom",
    "StatementLocationPayload",
    "apply_statement_highlight_safety_guard",
    "atoms_for_selected_candidate",
    "normalize_statement_location_atoms",
    "project_part_local_proof_atoms",
    "project_statement_location_for_production",
    "select_primary_location_atom",
    "rich_statement_location_payload",
    "resolve_part_local_atom_conflicts",
    "statement_location_is_canonical",
    "statement_location_payload",
]
