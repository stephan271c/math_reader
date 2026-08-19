"""Coarse statement-location evidence owned by the application.

The v5 contract deliberately contains no extraction method, boundary evidence,
anomaly, or policy vocabulary. Text locations describe Markdown capabilities;
geometry slices separately bound PDF/line geometry to exact contained subspans.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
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
from doc_processing.text_spans import TextSpan


STATEMENT_LOCATION_SCHEMA_VERSION = "statement-location-v5"
MAX_TEXT_LOCATIONS = 16
MAX_GEOMETRY_SLICES = 16
MAX_GEOMETRY_SLICE_REGIONS = 64

LocationEvidenceSourceKind = Literal["statement", "proof"]
TextLocationRole = Literal["canonical", "best_effort"]
StatementLocationOutcome = Literal["canonical", "best_effort", "unlocated"]


class StatementLocationSpanPayload(TypedDict):
    start_offset: int
    end_offset: int


class TextLocationPayload(TypedDict):
    source_kind: LocationEvidenceSourceKind
    span: StatementLocationSpanPayload
    role: TextLocationRole
    source_order: int
    navigation: bool
    atomic_chunk_protection: bool


class GeometrySlicePayload(TypedDict):
    text_location_index: int
    span: StatementLocationSpanPayload
    pdf_regions: list[AppPdfRegionPayload]
    line_regions: list[AppLineRegionPayload]


class StatementLocationEvidencePayload(TypedDict):
    """Exact v5 JSON representation admitted and written by the application."""

    schema_version: Literal["statement-location-v5"]
    text_locations: list[TextLocationPayload]
    geometry_slices: list[GeometrySlicePayload]


def _strict_non_negative_int(value: object) -> int | None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        return None
    return value


def _contract_error(
    message: str, *, statement_index: int, field_name: str
) -> StatementIndexContractError:
    return StatementIndexContractError(
        f"Statement payload {field_name} {message} for "
        f"statement_index={statement_index}."
    )


def _span_from_payload(
    value: object, *, statement_index: int, field_name: str
) -> TextSpan:
    if not isinstance(value, Mapping) or set(value) != {
        "start_offset",
        "end_offset",
    }:
        raise _contract_error(
            "span is invalid",
            statement_index=statement_index,
            field_name=field_name,
        )
    start = _strict_non_negative_int(value.get("start_offset"))
    end = _strict_non_negative_int(value.get("end_offset"))
    if start is None or end is None or start >= end:
        raise _contract_error(
            "span is invalid",
            statement_index=statement_index,
            field_name=field_name,
        )
    return TextSpan(start, end)


@dataclass(frozen=True, slots=True)
class TextLocation:
    """One independently usable canonical or best-effort Markdown span."""

    source_kind: LocationEvidenceSourceKind
    span: TextSpan
    role: TextLocationRole
    source_order: int
    navigation: bool
    atomic_chunk_protection: bool

    def __post_init__(self) -> None:
        if self.source_kind not in {"statement", "proof"}:
            raise ValueError("text location has an unknown source kind")
        if (
            not isinstance(self.span, TextSpan)
            or self.span.start < 0
            or self.span.start >= self.span.end
        ):
            raise ValueError("text location requires an ordered half-open TextSpan")
        if self.role not in {"canonical", "best_effort"}:
            raise ValueError("text location has an unknown role")
        if _strict_non_negative_int(self.source_order) is None:
            raise ValueError("text location source order must be non-negative")
        if not isinstance(self.navigation, bool):
            raise ValueError("text location navigation capability must be boolean")
        if not isinstance(self.atomic_chunk_protection, bool):
            raise ValueError("text location atomic capability must be boolean")
        if self.role == "best_effort" and not self.navigation:
            raise ValueError("best-effort text locations must support navigation")
        if self.atomic_chunk_protection and not self.navigation:
            raise ValueError("atomic chunk protection requires navigation safety")

    def to_payload(self) -> TextLocationPayload:
        return {
            "source_kind": self.source_kind,
            "span": {
                "start_offset": self.span.start,
                "end_offset": self.span.end,
            },
            "role": self.role,
            "source_order": self.source_order,
            "navigation": self.navigation,
            "atomic_chunk_protection": self.atomic_chunk_protection,
        }

    @classmethod
    def from_canonical_payload(cls, value: TextLocationPayload) -> Self:
        """Mechanically hydrate one application-written v5 text location."""

        span = value["span"]
        location = object.__new__(cls)
        object.__setattr__(location, "source_kind", value["source_kind"])
        object.__setattr__(
            location, "span", TextSpan(span["start_offset"], span["end_offset"])
        )
        object.__setattr__(location, "role", value["role"])
        object.__setattr__(location, "source_order", value["source_order"])
        object.__setattr__(location, "navigation", value["navigation"])
        object.__setattr__(
            location,
            "atomic_chunk_protection",
            value["atomic_chunk_protection"],
        )
        return location

    @classmethod
    def from_payload(
        cls,
        value: object,
        *,
        statement_index: int,
        field_name: str,
        location_index: int,
    ) -> Self:
        path = f"{field_name}.text_locations[{location_index}]"
        expected = {
            "source_kind",
            "span",
            "role",
            "source_order",
            "navigation",
            "atomic_chunk_protection",
        }
        if not isinstance(value, Mapping) or set(value) != expected:
            raise _contract_error(
                "has an invalid text-location field vocabulary",
                statement_index=statement_index,
                field_name=path,
            )
        source_kind = value.get("source_kind")
        role = value.get("role")
        source_order = _strict_non_negative_int(value.get("source_order"))
        navigation = value.get("navigation")
        atomic = value.get("atomic_chunk_protection")
        if source_kind not in {"statement", "proof"}:
            raise _contract_error(
                "source kind is invalid",
                statement_index=statement_index,
                field_name=path,
            )
        if role not in {"canonical", "best_effort"}:
            raise _contract_error(
                "role is invalid", statement_index=statement_index, field_name=path
            )
        if source_order is None:
            raise _contract_error(
                "source order is invalid",
                statement_index=statement_index,
                field_name=path,
            )
        if not isinstance(navigation, bool) or not isinstance(atomic, bool):
            raise _contract_error(
                "capabilities must be boolean",
                statement_index=statement_index,
                field_name=path,
            )
        try:
            return cls(
                source_kind=cast(LocationEvidenceSourceKind, source_kind),
                span=_span_from_payload(
                    value.get("span"),
                    statement_index=statement_index,
                    field_name=path,
                ),
                role=cast(TextLocationRole, role),
                source_order=source_order,
                navigation=navigation,
                atomic_chunk_protection=atomic,
            )
        except ValueError as exc:
            raise _contract_error(
                "has contradictory capabilities",
                statement_index=statement_index,
                field_name=path,
            ) from exc


@dataclass(frozen=True, slots=True)
class GeometrySlice:
    """Geometry explicitly bounded to a subspan of one text location."""

    text_location_index: int
    span: TextSpan
    pdf_regions: tuple[AppPdfRegion, ...] = ()
    line_regions: tuple[AppLineRegion, ...] = ()

    def __post_init__(self) -> None:
        if _strict_non_negative_int(self.text_location_index) is None:
            raise ValueError("geometry slice location index must be non-negative")
        if (
            not isinstance(self.span, TextSpan)
            or self.span.start < 0
            or self.span.start >= self.span.end
        ):
            raise ValueError("geometry slice requires an ordered half-open TextSpan")
        if not self.pdf_regions and not self.line_regions:
            raise ValueError("geometry slice requires PDF or line regions")
        if (
            len(self.pdf_regions) > MAX_GEOMETRY_SLICE_REGIONS
            or len(self.line_regions) > MAX_GEOMETRY_SLICE_REGIONS
        ):
            raise ValueError("geometry slice exceeds the bounded region limit")
        if any(
            not isinstance(region, AppPdfRegion) for region in self.pdf_regions
        ) or any(not isinstance(region, AppLineRegion) for region in self.line_regions):
            raise ValueError("geometry slice must use application region types")

    def to_payload(self) -> GeometrySlicePayload:
        return {
            "text_location_index": self.text_location_index,
            "span": {
                "start_offset": self.span.start,
                "end_offset": self.span.end,
            },
            "pdf_regions": pdf_regions_to_payload(self.pdf_regions),
            "line_regions": line_regions_to_payload(self.line_regions),
        }

    @classmethod
    def from_canonical_payload(cls, value: GeometrySlicePayload) -> Self:
        """Mechanically hydrate one application-written v5 geometry slice."""

        span = value["span"]
        geometry = object.__new__(cls)
        object.__setattr__(
            geometry, "text_location_index", value["text_location_index"]
        )
        object.__setattr__(
            geometry, "span", TextSpan(span["start_offset"], span["end_offset"])
        )
        object.__setattr__(
            geometry,
            "pdf_regions",
            tuple(hydrate_pdf_regions_from_canonical_payload(value["pdf_regions"])),
        )
        object.__setattr__(
            geometry,
            "line_regions",
            tuple(hydrate_line_regions_from_canonical_payload(value["line_regions"])),
        )
        return geometry

    @classmethod
    def from_payload(
        cls,
        value: object,
        *,
        statement_index: int,
        field_name: str,
        geometry_index: int,
    ) -> Self:
        path = f"{field_name}.geometry_slices[{geometry_index}]"
        expected = {
            "text_location_index",
            "span",
            "pdf_regions",
            "line_regions",
        }
        if not isinstance(value, Mapping) or set(value) != expected:
            raise _contract_error(
                "has an invalid geometry-slice field vocabulary",
                statement_index=statement_index,
                field_name=path,
            )
        location_index = _strict_non_negative_int(value.get("text_location_index"))
        if location_index is None:
            raise _contract_error(
                "text-location index is invalid",
                statement_index=statement_index,
                field_name=path,
            )
        pdf_value = value.get("pdf_regions")
        line_value = value.get("line_regions")
        if (
            not isinstance(pdf_value, list)
            or len(pdf_value) > MAX_GEOMETRY_SLICE_REGIONS
            or not isinstance(line_value, list)
            or len(line_value) > MAX_GEOMETRY_SLICE_REGIONS
        ):
            raise _contract_error(
                "geometry exceeds the bounded region limit",
                statement_index=statement_index,
                field_name=path,
            )
        try:
            return cls(
                text_location_index=location_index,
                span=_span_from_payload(
                    value.get("span"),
                    statement_index=statement_index,
                    field_name=path,
                ),
                pdf_regions=tuple(
                    normalize_pdf_regions_for_app(
                        pdf_value, field_name=f"{path}.pdf_regions"
                    )
                ),
                line_regions=tuple(
                    normalize_line_regions_for_app(
                        line_value, field_name=f"{path}.line_regions"
                    )
                ),
            )
        except ValueError as exc:
            raise _contract_error(
                "has invalid bounded geometry",
                statement_index=statement_index,
                field_name=path,
            ) from exc


def _text_location_order(location: TextLocation) -> tuple[object, ...]:
    return (
        location.source_order,
        location.span.start,
        location.span.end,
        0 if location.role == "canonical" else 1,
        0 if location.navigation else 1,
        0 if location.atomic_chunk_protection else 1,
    )


def _geometry_order(geometry: GeometrySlice) -> tuple[object, ...]:
    return (
        geometry.text_location_index,
        geometry.span.start,
        geometry.span.end,
        tuple((region.page_index, region.bbox_2d) for region in geometry.pdf_regions),
        tuple(
            (
                region.page_index,
                region.global_line_index
                if region.global_line_index is not None
                else -1,
                region.block_index if region.block_index is not None else -1,
                region.line_index if region.line_index is not None else -1,
                region.bbox_2d if region.bbox_2d is not None else (),
            )
            for region in geometry.line_regions
        ),
    )


def _normalize_evidence(
    text_locations: Iterable[TextLocation],
    geometry_slices: Iterable[GeometrySlice],
) -> tuple[tuple[TextLocation, ...], tuple[GeometrySlice, ...]]:
    original_locations = tuple(text_locations)
    original_geometry = tuple(geometry_slices)
    if len(original_locations) > MAX_TEXT_LOCATIONS:
        raise ValueError(
            f"location evidence may contain at most {MAX_TEXT_LOCATIONS} text locations"
        )
    if len(original_geometry) > MAX_GEOMETRY_SLICES:
        raise ValueError(
            f"location evidence may contain at most {MAX_GEOMETRY_SLICES} geometry slices"
        )
    if any(not isinstance(item, TextLocation) for item in original_locations):
        raise ValueError("text locations must use TextLocation")
    if any(not isinstance(item, GeometrySlice) for item in original_geometry):
        raise ValueError("geometry slices must use GeometrySlice")

    by_span: dict[tuple[LocationEvidenceSourceKind, int, int], TextLocation] = {}
    for location in original_locations:
        key = (location.source_kind, location.span.start, location.span.end)
        previous = by_span.get(key)
        if previous is not None and previous != location:
            raise ValueError("duplicate text-location spans have contradictory facts")
        by_span[key] = location
    normalized_locations = tuple(sorted(by_span.values(), key=_text_location_order))
    canonical = [
        location for location in normalized_locations if location.role == "canonical"
    ]
    if canonical and (len(canonical) != 1 or len(normalized_locations) != 1):
        raise ValueError("a canonical text location must dominate all alternatives")
    if len({location.source_kind for location in normalized_locations}) > 1:
        raise ValueError("one location evidence value must use one source kind")

    normalized_index = {
        location: index for index, location in enumerate(normalized_locations)
    }
    remapped_geometry: list[GeometrySlice] = []
    for geometry in original_geometry:
        if geometry.text_location_index >= len(original_locations):
            raise ValueError("geometry slice references a missing text location")
        owner = original_locations[geometry.text_location_index]
        new_index = normalized_index[owner]
        remapped = replace(geometry, text_location_index=new_index)
        normalized_owner = normalized_locations[new_index]
        if not (
            normalized_owner.span.start <= remapped.span.start
            and remapped.span.end <= normalized_owner.span.end
        ):
            raise ValueError("geometry slice must be contained by its text location")
        remapped_geometry.append(remapped)
    normalized_geometry = tuple(sorted(set(remapped_geometry), key=_geometry_order))
    return normalized_locations, normalized_geometry


@dataclass(frozen=True, slots=True, init=False)
class StatementLocationEvidence:
    """Bounded coarse text locations and their explicitly scoped geometry."""

    text_locations: tuple[TextLocation, ...]
    geometry_slices: tuple[GeometrySlice, ...]

    def __init__(
        self,
        text_locations: Iterable[TextLocation] = (),
        geometry_slices: Iterable[GeometrySlice] = (),
    ) -> None:
        locations, geometry = _normalize_evidence(text_locations, geometry_slices)
        object.__setattr__(self, "text_locations", locations)
        object.__setattr__(self, "geometry_slices", geometry)

    @property
    def outcome(self) -> StatementLocationOutcome:
        if any(location.role == "canonical" for location in self.text_locations):
            return "canonical"
        if self.text_locations:
            return "best_effort"
        return "unlocated"

    def to_payload(self) -> StatementLocationEvidencePayload:
        return {
            "schema_version": STATEMENT_LOCATION_SCHEMA_VERSION,
            "text_locations": [
                location.to_payload() for location in self.text_locations
            ],
            "geometry_slices": [
                geometry.to_payload() for geometry in self.geometry_slices
            ],
        }

    @classmethod
    def from_canonical_payload(cls, value: StatementLocationEvidencePayload) -> Self:
        """Mechanically hydrate application-written v5 SQL without re-admission."""

        evidence = object.__new__(cls)
        object.__setattr__(
            evidence,
            "text_locations",
            tuple(
                TextLocation.from_canonical_payload(location)
                for location in value["text_locations"]
            ),
        )
        object.__setattr__(
            evidence,
            "geometry_slices",
            tuple(
                GeometrySlice.from_canonical_payload(geometry)
                for geometry in value["geometry_slices"]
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
        canonical = [
            location for location in self.text_locations if location.role == "canonical"
        ]
        if canonical_offsets is None:
            if canonical:
                raise _contract_error(
                    "canonical location requires canonical offsets",
                    statement_index=statement_index,
                    field_name=field_name,
                )
            return
        if (
            len(canonical) != 1
            or (
                canonical[0].span.start,
                canonical[0].span.end,
            )
            != canonical_offsets
        ):
            raise _contract_error(
                "canonical location must equal canonical offsets",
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
        if set(value) != {"schema_version", "text_locations", "geometry_slices"}:
            raise _contract_error(
                "has an invalid coarse field vocabulary",
                statement_index=statement_index,
                field_name=field_name,
            )
        locations_value = value.get("text_locations")
        geometry_value = value.get("geometry_slices")
        if (
            not isinstance(locations_value, list)
            or len(locations_value) > MAX_TEXT_LOCATIONS
        ):
            raise _contract_error(
                "text_locations must be a bounded list",
                statement_index=statement_index,
                field_name=field_name,
            )
        if (
            not isinstance(geometry_value, list)
            or len(geometry_value) > MAX_GEOMETRY_SLICES
        ):
            raise _contract_error(
                "geometry_slices must be a bounded list",
                statement_index=statement_index,
                field_name=field_name,
            )
        locations = tuple(
            TextLocation.from_payload(
                item,
                statement_index=statement_index,
                field_name=field_name,
                location_index=index,
            )
            for index, item in enumerate(locations_value)
        )
        if any(location.source_kind != expected_source_kind for location in locations):
            raise _contract_error(
                "text-location source kind disagrees with its column",
                statement_index=statement_index,
                field_name=field_name,
            )
        geometry = tuple(
            GeometrySlice.from_payload(
                item,
                statement_index=statement_index,
                field_name=field_name,
                geometry_index=index,
            )
            for index, item in enumerate(geometry_value)
        )
        try:
            evidence = cls(locations, geometry)
        except ValueError as exc:
            raise _contract_error(
                "has contradictory or uncontained coarse evidence",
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
    "MAX_GEOMETRY_SLICES",
    "MAX_GEOMETRY_SLICE_REGIONS",
    "MAX_TEXT_LOCATIONS",
    "STATEMENT_LOCATION_SCHEMA_VERSION",
    "GeometrySlice",
    "GeometrySlicePayload",
    "LocationEvidenceSourceKind",
    "StatementLocationEvidence",
    "StatementLocationEvidencePayload",
    "StatementLocationOutcome",
    "StatementLocationSpanPayload",
    "TextLocation",
    "TextLocationPayload",
    "TextLocationRole",
]
