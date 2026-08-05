"""Typed, compact statement-location evidence owned by the application.

The v4 payload retains a bounded collection of independently safe location
atoms. Canonical offsets remain separate row columns; atom canonical flags only
describe evidence and are validated against those columns at admission. SQL
reads mechanically reconstruct the application-owned compact representation.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal, Self, TypedDict, cast

from app.documents.regions import (
    AppLineRegion,
    AppLineRegionPayload,
    AppPdfRegion,
    AppPdfRegionPayload,
    hydrate_line_regions_from_canonical_payload,
    hydrate_pdf_regions_from_canonical_payload,
    line_regions_to_payload,
    normalize_line_regions_for_app,
    normalize_pdf_regions_for_app,
    pdf_regions_to_payload,
)
from app.statement_index.contracts import StatementIndexContractError
from doc_processing.statement_location_contracts import (
    BOUNDARY_EVIDENCE_VALUES,
    MAX_LOCATION_ATOM_REGIONS,
    MAX_LOCATION_EVIDENCE_ATOMS,
    STATEMENT_LOCATION_METHODS,
    STATEMENT_LOCATION_POLICY_ID,
    STATEMENT_LOCATION_SCHEMA_VERSION,
    BoundaryEvidence,
    LocationAtomSourceKind,
    StatementLocationMethod,
    StatementLocationPolicyId,
    is_atomic_chunk_protection_eligible,
    is_best_effort_highlight_eligible,
    location_atom_dedup_key,
    location_atom_document_order_key,
    location_atom_strength_key,
)
from doc_processing.text_spans import TextSpan


MAX_LOCATION_ATOM_ANOMALIES = 16

LocationEvidenceSourceKind = LocationAtomSourceKind
LocationEvidenceFragmentShape = Literal["prefix", "suffix", "internal"]


class StatementLocationSpanPayload(TypedDict):
    start_offset: int
    end_offset: int


class StatementLocationBoundaryPayload(TypedDict):
    start: BoundaryEvidence
    end: BoundaryEvidence


class LocationEvidenceAtomPayload(TypedDict):
    source_kind: LocationEvidenceSourceKind
    span: StatementLocationSpanPayload
    method: StatementLocationMethod
    boundary_evidence: StatementLocationBoundaryPayload
    canonical: bool
    fragment_shape: LocationEvidenceFragmentShape | None
    source_order: int
    anomalies: list[str]
    tie_count: int
    candidate_truncated: bool
    atomic_chunk_protection: bool
    pdf_regions: list[AppPdfRegionPayload]
    line_regions: list[AppLineRegionPayload]


class StatementLocationEvidencePayload(TypedDict):
    """Versioned JSON representation written to SQL and projected into the API."""

    schema_version: Literal["statement-location-v4"]
    policy_id: StatementLocationPolicyId
    atoms: list[LocationEvidenceAtomPayload]


def _strict_non_negative_int(value: object) -> int | None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        return None
    return value


def _contract_error(
    message: str,
    *,
    statement_index: int,
    field_name: str,
) -> StatementIndexContractError:
    return StatementIndexContractError(
        f"Statement payload {field_name} {message} for "
        f"statement_index={statement_index}."
    )


@dataclass(frozen=True, slots=True)
class LocationEvidenceAtom:
    """One tight, independently consumable statement or proof location."""

    source_kind: LocationEvidenceSourceKind
    span: TextSpan
    method: StatementLocationMethod
    start_evidence: BoundaryEvidence
    end_evidence: BoundaryEvidence
    canonical: bool = False
    fragment_shape: LocationEvidenceFragmentShape | None = None
    source_order: int = 0
    atomic_chunk_protection: bool = False
    tie_count: int = 1
    candidate_truncated: bool = False
    anomalies: tuple[str, ...] = ()
    pdf_regions: tuple[AppPdfRegion, ...] = ()
    line_regions: tuple[AppLineRegion, ...] = ()

    def __post_init__(self) -> None:
        if self.source_kind not in {"statement", "proof"}:
            raise ValueError("unknown location atom source kind")
        if (
            not isinstance(self.span, TextSpan)
            or self.span.start < 0
            or self.span.start >= self.span.end
        ):
            raise ValueError("location atom span must be an ordered half-open TextSpan")
        if self.method not in STATEMENT_LOCATION_METHODS or self.method == "unlocated":
            raise ValueError("location atoms require a located method")
        if (
            self.start_evidence not in BOUNDARY_EVIDENCE_VALUES
            or self.end_evidence not in BOUNDARY_EVIDENCE_VALUES
        ):
            raise ValueError("unknown location atom boundary evidence")
        if not isinstance(self.canonical, bool):
            raise ValueError("location atom canonical flag must be boolean")
        if self.fragment_shape not in {None, "prefix", "suffix", "internal"}:
            raise ValueError("unknown location atom fragment shape")
        if _strict_non_negative_int(self.source_order) is None:
            raise ValueError("location atom source order must be non-negative")
        if _strict_non_negative_int(self.tie_count) is None:
            raise ValueError("location atom tie count must be non-negative")
        if not isinstance(self.candidate_truncated, bool):
            raise ValueError("location atom truncation flag must be boolean")
        if not isinstance(self.atomic_chunk_protection, bool):
            raise ValueError("location atom atomic eligibility must be boolean")
        if (
            len(self.anomalies) > MAX_LOCATION_ATOM_ANOMALIES
            or any(
                not isinstance(anomaly, str) or not anomaly
                for anomaly in self.anomalies
            )
            or len(set(self.anomalies)) != len(self.anomalies)
        ):
            raise ValueError(
                "location atom anomalies must be bounded unique non-empty strings"
            )
        if (
            len(self.pdf_regions) > MAX_LOCATION_ATOM_REGIONS
            or len(self.line_regions) > MAX_LOCATION_ATOM_REGIONS
        ):
            raise ValueError("location atom geometry exceeds the bounded region limit")
        if any(
            not isinstance(region, AppPdfRegion) for region in self.pdf_regions
        ) or any(not isinstance(region, AppLineRegion) for region in self.line_regions):
            raise ValueError("location atom geometry must use app region types")
        if self.canonical and self.fragment_shape is not None:
            raise ValueError("canonical location atoms cannot be fragments")
        if self.canonical and self.method not in {
            "exact_raw",
            "exact_normalized",
            "aligned_two_sided",
        }:
            raise ValueError("canonical location atoms require a canonical method")
        if self.atomic_chunk_protection and not is_atomic_chunk_protection_eligible(
            span_present=True,
            method=self.method,
            anomalies=self.anomalies,
            tie_count=self.tie_count,
            candidate_truncated=self.candidate_truncated,
        ):
            raise ValueError("atomic chunk protection disagrees with safety evidence")

    @property
    def best_effort_eligible(self) -> bool:
        return is_best_effort_highlight_eligible(
            span_present=True,
            method=self.method,
            anomalies=self.anomalies,
        )

    def to_payload(self) -> LocationEvidenceAtomPayload:
        return {
            "source_kind": self.source_kind,
            "span": {
                "start_offset": self.span.start,
                "end_offset": self.span.end,
            },
            "method": self.method,
            "boundary_evidence": {
                "start": self.start_evidence,
                "end": self.end_evidence,
            },
            "canonical": self.canonical,
            "fragment_shape": self.fragment_shape,
            "source_order": self.source_order,
            "anomalies": list(self.anomalies),
            "tie_count": self.tie_count,
            "candidate_truncated": self.candidate_truncated,
            "atomic_chunk_protection": self.atomic_chunk_protection,
            "pdf_regions": pdf_regions_to_payload(self.pdf_regions),
            "line_regions": line_regions_to_payload(self.line_regions),
        }

    @classmethod
    def from_canonical_payload(cls, value: LocationEvidenceAtomPayload) -> Self:
        """Mechanically hydrate one application-written compact atom."""

        span = value["span"]
        boundaries = value["boundary_evidence"]
        atom = object.__new__(cls)
        object.__setattr__(atom, "source_kind", value["source_kind"])
        object.__setattr__(
            atom,
            "span",
            TextSpan(span["start_offset"], span["end_offset"]),
        )
        object.__setattr__(atom, "method", value["method"])
        object.__setattr__(atom, "start_evidence", boundaries["start"])
        object.__setattr__(atom, "end_evidence", boundaries["end"])
        object.__setattr__(atom, "canonical", value["canonical"])
        object.__setattr__(atom, "fragment_shape", value["fragment_shape"])
        object.__setattr__(atom, "source_order", value["source_order"])
        object.__setattr__(
            atom,
            "atomic_chunk_protection",
            value["atomic_chunk_protection"],
        )
        object.__setattr__(atom, "tie_count", value["tie_count"])
        object.__setattr__(
            atom,
            "candidate_truncated",
            value["candidate_truncated"],
        )
        object.__setattr__(atom, "anomalies", tuple(value["anomalies"]))
        object.__setattr__(
            atom,
            "pdf_regions",
            tuple(hydrate_pdf_regions_from_canonical_payload(value["pdf_regions"])),
        )
        object.__setattr__(
            atom,
            "line_regions",
            tuple(hydrate_line_regions_from_canonical_payload(value["line_regions"])),
        )
        return atom

    @classmethod
    def from_payload(
        cls,
        value: object,
        *,
        statement_index: int,
        field_name: str,
        atom_index: int,
    ) -> Self:
        atom_field_name = f"{field_name}.atoms[{atom_index}]"
        expected_fields = {
            "source_kind",
            "span",
            "method",
            "boundary_evidence",
            "canonical",
            "fragment_shape",
            "source_order",
            "anomalies",
            "tie_count",
            "candidate_truncated",
            "atomic_chunk_protection",
            "pdf_regions",
            "line_regions",
        }
        if not isinstance(value, Mapping) or set(value) != expected_fields:
            raise _contract_error(
                "has an invalid location atom field vocabulary",
                statement_index=statement_index,
                field_name=atom_field_name,
            )
        source_kind = value.get("source_kind")
        method = value.get("method")
        boundaries = value.get("boundary_evidence")
        fragment_shape = value.get("fragment_shape")
        if source_kind not in {"statement", "proof"}:
            raise _contract_error(
                "source kind is invalid",
                statement_index=statement_index,
                field_name=atom_field_name,
            )
        if method not in STATEMENT_LOCATION_METHODS or method == "unlocated":
            raise _contract_error(
                "location method is invalid",
                statement_index=statement_index,
                field_name=atom_field_name,
            )
        if not isinstance(boundaries, Mapping) or set(boundaries) != {"start", "end"}:
            raise _contract_error(
                "boundary evidence is invalid",
                statement_index=statement_index,
                field_name=atom_field_name,
            )
        start_evidence = boundaries.get("start")
        end_evidence = boundaries.get("end")
        if (
            start_evidence not in BOUNDARY_EVIDENCE_VALUES
            or end_evidence not in BOUNDARY_EVIDENCE_VALUES
        ):
            raise _contract_error(
                "boundary evidence is invalid",
                statement_index=statement_index,
                field_name=atom_field_name,
            )
        span = value.get("span")
        if not isinstance(span, Mapping) or set(span) != {"start_offset", "end_offset"}:
            raise _contract_error(
                "span is invalid",
                statement_index=statement_index,
                field_name=atom_field_name,
            )
        start = _strict_non_negative_int(span.get("start_offset"))
        end = _strict_non_negative_int(span.get("end_offset"))
        if start is None or end is None or start >= end:
            raise _contract_error(
                "span is invalid",
                statement_index=statement_index,
                field_name=atom_field_name,
            )
        canonical = value.get("canonical")
        source_order = _strict_non_negative_int(value.get("source_order"))
        tie_count = _strict_non_negative_int(value.get("tie_count"))
        candidate_truncated = value.get("candidate_truncated")
        atomic = value.get("atomic_chunk_protection")
        anomalies = value.get("anomalies")
        if not isinstance(canonical, bool):
            raise _contract_error(
                "canonical flag must be boolean",
                statement_index=statement_index,
                field_name=atom_field_name,
            )
        if fragment_shape not in {None, "prefix", "suffix", "internal"}:
            raise _contract_error(
                "fragment shape is invalid",
                statement_index=statement_index,
                field_name=atom_field_name,
            )
        if source_order is None or tie_count is None:
            raise _contract_error(
                "ordering or contention facts are invalid",
                statement_index=statement_index,
                field_name=atom_field_name,
            )
        if not isinstance(candidate_truncated, bool) or not isinstance(atomic, bool):
            raise _contract_error(
                "eligibility facts must be boolean",
                statement_index=statement_index,
                field_name=atom_field_name,
            )
        if (
            not isinstance(anomalies, list)
            or len(anomalies) > MAX_LOCATION_ATOM_ANOMALIES
            or any(not isinstance(item, str) or not item for item in anomalies)
            or len(set(anomalies)) != len(anomalies)
        ):
            raise _contract_error(
                "anomalies must be bounded unique non-empty strings",
                statement_index=statement_index,
                field_name=atom_field_name,
            )
        expected_atomic = is_atomic_chunk_protection_eligible(
            span_present=True,
            method=cast(StatementLocationMethod, method),
            anomalies=anomalies,
            tie_count=tie_count,
            candidate_truncated=candidate_truncated,
        )
        if canonical and atomic != expected_atomic:
            raise _contract_error(
                "atomic eligibility disagrees with its evidence",
                statement_index=statement_index,
                field_name=atom_field_name,
            )
        pdf_value = value.get("pdf_regions")
        line_value = value.get("line_regions")
        if (
            not isinstance(pdf_value, list)
            or len(pdf_value) > MAX_LOCATION_ATOM_REGIONS
            or not isinstance(line_value, list)
            or len(line_value) > MAX_LOCATION_ATOM_REGIONS
        ):
            raise _contract_error(
                "geometry exceeds the bounded region limit",
                statement_index=statement_index,
                field_name=atom_field_name,
            )
        try:
            pdf_regions = tuple(
                normalize_pdf_regions_for_app(
                    pdf_value, field_name=f"{atom_field_name}.pdf_regions"
                )
            )
            line_regions = tuple(
                normalize_line_regions_for_app(
                    line_value, field_name=f"{atom_field_name}.line_regions"
                )
            )
            return cls(
                source_kind=cast(LocationEvidenceSourceKind, source_kind),
                span=TextSpan(start, end),
                method=cast(StatementLocationMethod, method),
                start_evidence=cast(BoundaryEvidence, start_evidence),
                end_evidence=cast(BoundaryEvidence, end_evidence),
                canonical=canonical,
                fragment_shape=cast(
                    LocationEvidenceFragmentShape | None, fragment_shape
                ),
                source_order=source_order,
                anomalies=tuple(cast(list[str], anomalies)),
                tie_count=tie_count,
                candidate_truncated=candidate_truncated,
                atomic_chunk_protection=atomic,
                pdf_regions=pdf_regions,
                line_regions=line_regions,
            )
        except ValueError as exc:
            raise _contract_error(
                "has contradictory evidence",
                statement_index=statement_index,
                field_name=atom_field_name,
            ) from exc


def _atom_strength_key(atom: LocationEvidenceAtom) -> tuple[int, ...]:
    return (
        *location_atom_strength_key(canonical=atom.canonical, method=atom.method),
        0 if atom.atomic_chunk_protection else 1,
        atom.tie_count,
        1 if atom.candidate_truncated else 0,
        len(atom.anomalies),
        atom.source_order,
    )


def _normalize_atoms(
    atoms: Iterable[LocationEvidenceAtom],
) -> tuple[LocationEvidenceAtom, ...]:
    values = tuple(atoms)
    if len(values) > MAX_LOCATION_EVIDENCE_ATOMS:
        raise ValueError(
            f"location evidence may contain at most {MAX_LOCATION_EVIDENCE_ATOMS} atoms"
        )
    if any(not isinstance(atom, LocationEvidenceAtom) for atom in values):
        raise ValueError("location evidence atoms must use LocationEvidenceAtom")
    strongest: dict[
        tuple[LocationEvidenceSourceKind, int, int], LocationEvidenceAtom
    ] = {}
    for atom in values:
        key = location_atom_dedup_key(
            source_kind=atom.source_kind,
            start=atom.span.start,
            end=atom.span.end,
        )
        previous = strongest.get(key)
        if previous is None or _atom_strength_key(atom) < _atom_strength_key(previous):
            strongest[key] = atom
    return tuple(
        sorted(
            strongest.values(),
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


@dataclass(frozen=True, slots=True, init=False)
class StatementLocationEvidence:
    """Bounded ordered collection of independently retained location atoms."""

    atoms: tuple[LocationEvidenceAtom, ...]

    def __init__(
        self,
        atoms: Iterable[LocationEvidenceAtom],
    ) -> None:
        object.__setattr__(self, "atoms", _normalize_atoms(atoms))

    def to_payload(self) -> StatementLocationEvidencePayload:
        return {
            "schema_version": STATEMENT_LOCATION_SCHEMA_VERSION,
            "policy_id": STATEMENT_LOCATION_POLICY_ID,
            "atoms": [atom.to_payload() for atom in self.atoms],
        }

    @classmethod
    def from_canonical_payload(cls, value: StatementLocationEvidencePayload) -> Self:
        """Mechanically hydrate application-written v4 SQL without re-admission."""

        evidence = object.__new__(cls)
        object.__setattr__(
            evidence,
            "atoms",
            tuple(
                LocationEvidenceAtom.from_canonical_payload(atom)
                for atom in value["atoms"]
            ),
        )
        return evidence

    def validate_canonical_coherence(
        self,
        canonical_offsets: tuple[int, int] | None,
        *,
        statement_index: int,
        field_name: str,
    ) -> None:
        canonical_atoms = [atom for atom in self.atoms if atom.canonical]
        if canonical_offsets is None:
            if canonical_atoms:
                raise _contract_error(
                    "canonical atom requires canonical offsets",
                    statement_index=statement_index,
                    field_name=field_name,
                )
            return
        if len(canonical_atoms) != 1 or any(
            (atom.span.start, atom.span.end) != canonical_offsets
            for atom in canonical_atoms
        ):
            raise _contract_error(
                "canonical atom must equal canonical offsets",
                statement_index=statement_index,
                field_name=field_name,
            )

    @classmethod
    def from_compact_payload(
        cls,
        value: Mapping[str, object],
        *,
        statement_index: int,
        field_name: str,
        expected_source_kind: LocationEvidenceSourceKind,
        canonical_offsets: tuple[int, int] | None = None,
        canonical_offsets_known: bool = False,
    ) -> Self:
        if value.get("schema_version") != STATEMENT_LOCATION_SCHEMA_VERSION:
            raise _contract_error(
                "has an unsupported schema version",
                statement_index=statement_index,
                field_name=field_name,
            )
        if set(value) != {"schema_version", "policy_id", "atoms"}:
            raise _contract_error(
                "has an invalid compact field vocabulary",
                statement_index=statement_index,
                field_name=field_name,
            )
        if value.get("policy_id") != STATEMENT_LOCATION_POLICY_ID:
            raise _contract_error(
                "has an unsupported policy id",
                statement_index=statement_index,
                field_name=field_name,
            )
        atoms_value = value.get("atoms")
        if (
            not isinstance(atoms_value, list)
            or len(atoms_value) > MAX_LOCATION_EVIDENCE_ATOMS
        ):
            raise _contract_error(
                "atoms must be a bounded list",
                statement_index=statement_index,
                field_name=field_name,
            )
        atoms = tuple(
            LocationEvidenceAtom.from_payload(
                atom,
                statement_index=statement_index,
                field_name=field_name,
                atom_index=index,
            )
            for index, atom in enumerate(atoms_value)
        )
        if any(atom.source_kind != expected_source_kind for atom in atoms):
            raise _contract_error(
                "atom source kind disagrees with its column",
                statement_index=statement_index,
                field_name=field_name,
            )
        try:
            evidence = cls(atoms)
        except ValueError as exc:
            raise _contract_error(
                "has invalid atom ordering evidence",
                statement_index=statement_index,
                field_name=field_name,
            ) from exc
        if canonical_offsets_known:
            evidence.validate_canonical_coherence(
                canonical_offsets,
                statement_index=statement_index,
                field_name=field_name,
            )
        return evidence


__all__ = [
    "STATEMENT_LOCATION_POLICY_ID",
    "STATEMENT_LOCATION_SCHEMA_VERSION",
    "LocationEvidenceAtom",
    "LocationEvidenceAtomPayload",
    "LocationEvidenceFragmentShape",
    "LocationEvidenceSourceKind",
    "StatementLocationEvidence",
    "StatementLocationEvidencePayload",
    "StatementLocationSpanPayload",
]
