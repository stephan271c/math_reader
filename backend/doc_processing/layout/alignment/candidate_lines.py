from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..geometry import (
    bbox_to_rect,
    containment_tolerance,
    expand_rect,
    line_spatial_score,
    required_page_meta_by_index,
    rect_contains,
)
from ..layout_region_config import LINE_REGION_MIN_OVERLAP
from ..layout_region_types import CandidateLine, PdfRegion
from ..artifacts.pdf_line_index import PdfLineIndex


@dataclass(frozen=True, slots=True)
class _LineRegionGeometry:
    spatial_score: float
    contained: bool


@dataclass(frozen=True, slots=True)
class PageLineGeometryEvidence:
    """Page-local line/block relations reusable across adjacent block windows."""

    pdf_line_index: PdfLineIndex
    region_pages: tuple[int, ...]
    evidence_by_region: tuple[tuple[_LineRegionGeometry, ...], ...]

    @classmethod
    def build(
        cls,
        pdf_line_index: PdfLineIndex,
        bbox_regions: Sequence[PdfRegion],
    ) -> PageLineGeometryEvidence:
        page_meta = required_page_meta_by_index(pdf_line_index)
        evidence_by_region: list[tuple[_LineRegionGeometry, ...]] = []
        region_pages: list[int] = []

        for region in bbox_regions:
            page_index = region["page_index"]
            try:
                page = page_meta[page_index]
            except KeyError as exc:
                raise ValueError(
                    f"PDF region references page {page_index}, "
                    "but the PDF line index has no matching page metadata."
                ) from exc

            raw_bbox = bbox_to_rect(
                region["bbox_2d"],
                page_width=page["width"],
                page_height=page["height"],
            )
            expanded_bbox = expand_rect(
                raw_bbox,
                page_width=page["width"],
                page_height=page["height"],
            )
            tol_x, tol_y = containment_tolerance(
                page_width=page["width"], page_height=page["height"]
            )
            region_evidence: list[_LineRegionGeometry] = []
            for line_id in pdf_line_index.page_to_lines[page_index]:
                line_bbox = pdf_line_index.lines[line_id].bbox_2d
                region_evidence.append(
                    _LineRegionGeometry(
                        spatial_score=line_spatial_score(line_bbox, expanded_bbox),
                        contained=rect_contains(
                            raw_bbox,
                            line_bbox,
                            tolerance_x=tol_x,
                            tolerance_y=tol_y,
                        ),
                    )
                )
            region_pages.append(page_index)
            evidence_by_region.append(tuple(region_evidence))

        return cls(
            pdf_line_index=pdf_line_index,
            region_pages=tuple(region_pages),
            evidence_by_region=tuple(evidence_by_region),
        )

    def candidate_line_groups(
        self,
        region_positions: Sequence[int],
    ) -> list[list[CandidateLine]]:
        if not region_positions:
            return []

        page_to_region_positions: dict[int, list[int]] = {}
        for region_position in region_positions:
            page_to_region_positions.setdefault(
                self.region_pages[region_position], []
            ).append(region_position)

        accepted_groups: list[list[CandidateLine]] = []
        for page_index in sorted(page_to_region_positions):
            current_group: list[CandidateLine] = []
            previous_line_id: int | None = None
            page_region_positions = page_to_region_positions[page_index]

            for page_line_offset, line_id in enumerate(
                self.pdf_line_index.page_to_lines[page_index]
            ):
                relations = [
                    self.evidence_by_region[region_position][page_line_offset]
                    for region_position in page_region_positions
                ]
                best_spatial = max(
                    (relation.spatial_score for relation in relations),
                    default=0.0,
                )
                if best_spatial < LINE_REGION_MIN_OVERLAP:
                    if current_group:
                        accepted_groups.append(current_group)
                        current_group = []
                    previous_line_id = None
                    continue

                if (
                    previous_line_id is not None
                    and line_id != previous_line_id + 1
                    and current_group
                ):
                    accepted_groups.append(current_group)
                    current_group = []
                current_group.append(
                    CandidateLine(
                        line=self.pdf_line_index.lines[line_id],
                        group_index=len(accepted_groups),
                        line_index_in_group=len(current_group),
                        spatial_score=best_spatial,
                        geometry_relation=(
                            "contained"
                            if any(relation.contained for relation in relations)
                            else "overlap"
                        ),
                    )
                )
                previous_line_id = line_id

            if current_group:
                accepted_groups.append(current_group)

        return accepted_groups


def candidate_line_groups(
    pdf_line_index: PdfLineIndex,
    bbox_regions: Sequence[PdfRegion],
) -> list[list[CandidateLine]]:
    """Return contiguous PDF line runs whose page-space geometry matches regions."""
    if not bbox_regions:
        return []
    evidence = PageLineGeometryEvidence.build(pdf_line_index, bbox_regions)
    return evidence.candidate_line_groups(range(len(bbox_regions)))
