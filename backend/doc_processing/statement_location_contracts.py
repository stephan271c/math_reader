"""Coarse production transport contract for statement locations.

Matching methods and diagnostic evidence intentionally do not cross this
boundary. Text location and PDF geometry are separate operational facts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

from doc_processing.layout.layout_region_types import LineRegion, PdfRegion
from doc_processing.text_spans import TextSpan


MAX_PRODUCTION_TEXT_LOCATIONS: Final = 16
MAX_PRODUCTION_GEOMETRY_SLICES: Final = 16
MAX_PRODUCTION_SLICE_REGIONS: Final = 64

LocationSourceKind = Literal["statement", "proof"]
ProductionLocationRole = Literal["canonical", "best_effort"]
ProductionLocationOutcome = Literal["canonical", "best_effort", "unlocated"]


def _is_non_negative_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


@dataclass(frozen=True, slots=True)
class ProductionTextLocation:
    """One independently usable coarse Markdown location."""

    source_kind: LocationSourceKind
    source_order: int
    span: TextSpan
    role: ProductionLocationRole
    navigation: bool
    atomic_chunk_protection: bool

    def __post_init__(self) -> None:
        if self.source_kind not in {"statement", "proof"}:
            raise ValueError("production text location has an unknown source kind")
        if not _is_non_negative_int(self.source_order):
            raise ValueError(
                "production text location source order must be non-negative"
            )
        if (
            not isinstance(self.span, TextSpan)
            or self.span.start < 0
            or self.span.start >= self.span.end
        ):
            raise ValueError("production text location requires a half-open TextSpan")
        if self.role not in {"canonical", "best_effort"}:
            raise ValueError("production text location has an unknown role")
        if not isinstance(self.navigation, bool):
            raise ValueError("production navigation capability must be boolean")
        if not isinstance(self.atomic_chunk_protection, bool):
            raise ValueError("production atomic-chunk capability must be boolean")


@dataclass(frozen=True, slots=True)
class ProductionGeometrySlice:
    """PDF geometry explicitly bounded to a contained Markdown subspan."""

    text_location_index: int
    span: TextSpan
    pdf_regions: tuple[PdfRegion, ...] = ()
    line_regions: tuple[LineRegion, ...] = ()

    def __post_init__(self) -> None:
        if not _is_non_negative_int(self.text_location_index):
            raise ValueError("geometry slice text-location index must be non-negative")
        if (
            not isinstance(self.span, TextSpan)
            or self.span.start < 0
            or self.span.start >= self.span.end
        ):
            raise ValueError("geometry slice requires a half-open TextSpan")
        if not self.pdf_regions and not self.line_regions:
            raise ValueError("geometry slice requires PDF or line regions")
        if (
            len(self.pdf_regions) > MAX_PRODUCTION_SLICE_REGIONS
            or len(self.line_regions) > MAX_PRODUCTION_SLICE_REGIONS
        ):
            raise ValueError("geometry slice exceeds the bounded region limit")


@dataclass(frozen=True, slots=True)
class ProductionStatementLocation:
    """Lossy production facts derived from rich statement-location evidence."""

    text_locations: tuple[ProductionTextLocation, ...] = ()
    geometry_slices: tuple[ProductionGeometrySlice, ...] = ()

    def __post_init__(self) -> None:
        if len(self.text_locations) > MAX_PRODUCTION_TEXT_LOCATIONS:
            raise ValueError("production location exceeds the text-location limit")
        if len(self.geometry_slices) > MAX_PRODUCTION_GEOMETRY_SLICES:
            raise ValueError("production location exceeds the geometry-slice limit")
        if any(
            not isinstance(location, ProductionTextLocation)
            for location in self.text_locations
        ):
            raise ValueError("production locations must use ProductionTextLocation")
        if any(
            not isinstance(geometry, ProductionGeometrySlice)
            for geometry in self.geometry_slices
        ):
            raise ValueError("production geometry must use ProductionGeometrySlice")

        canonical = [
            location for location in self.text_locations if location.role == "canonical"
        ]
        if canonical and (len(canonical) != 1 or len(self.text_locations) != 1):
            raise ValueError(
                "a canonical production location must dominate best-effort locations"
            )
        if len({location.source_kind for location in self.text_locations}) > 1:
            raise ValueError("one production location collection has one source kind")
        if len(
            {
                (
                    location.source_kind,
                    location.span.start,
                    location.span.end,
                    location.role,
                )
                for location in self.text_locations
            }
        ) != len(self.text_locations):
            raise ValueError("production text locations must be unique")

        for geometry in self.geometry_slices:
            if geometry.text_location_index >= len(self.text_locations):
                raise ValueError("geometry slice references a missing text location")
            owner = self.text_locations[geometry.text_location_index]
            if not (
                owner.span.start <= geometry.span.start
                and geometry.span.end <= owner.span.end
            ):
                raise ValueError(
                    "geometry slice must be contained by its text location"
                )

    @property
    def outcome(self) -> ProductionLocationOutcome:
        """Derive the result without adding it to the transport payload."""

        if any(location.role == "canonical" for location in self.text_locations):
            return "canonical"
        if self.text_locations:
            return "best_effort"
        return "unlocated"


__all__ = [
    "MAX_PRODUCTION_GEOMETRY_SLICES",
    "MAX_PRODUCTION_SLICE_REGIONS",
    "MAX_PRODUCTION_TEXT_LOCATIONS",
    "LocationSourceKind",
    "ProductionGeometrySlice",
    "ProductionLocationOutcome",
    "ProductionLocationRole",
    "ProductionStatementLocation",
    "ProductionTextLocation",
]
