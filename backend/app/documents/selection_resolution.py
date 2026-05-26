from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, TypedDict
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.documents.alignment import AlignmentIndexService
from app.documents.models import Document
from app.documents.schemas import SelectionPageRequest
from app.statement_index.context import statement_context, statement_display_name
from app.statement_index.schemas import StatementCatalogRecord, StatementIndexRecord
from app.statement_index.service import StatementIndexService
from doc_processing.selection.resolution import resolve_from_alignment_index

_STATEMENT_EXPANSION_THRESHOLD = 0.5


class ExpandedOffsets(TypedDict):
    start: int | None
    end: int | None


@dataclass(frozen=True)
class ScoredStatement:
    statement: StatementIndexRecord
    coverage: float
    matched_parts: list[str]
    expanded_offsets: ExpandedOffsets


class SelectionResolutionService:
    async def resolve_with_alignment(
        self,
        *,
        document: Document,
        pages: list[SelectionPageRequest],
        raw_text: str,
        session: AsyncSession,
    ) -> dict[str, Any]:
        """Resolve selection geometry using cached page alignment shards."""
        artifact = document.artifact
        if artifact is None or artifact.ocr_markdown is None:
            return self._raw_fallback(document.id, raw_text)
        if session is None:
            return self._raw_fallback(document.id, raw_text)

        page_indices = {page.page_index for page in pages}
        alignment_pages = await AlignmentIndexService().get_current_page_shards(
            document=document,
            page_indices=page_indices,
            session=session,
        )
        alignment = {
            "lines": [
                line
                for page in alignment_pages
                for line in page.get("lines", [])
                if isinstance(line, dict)
            ]
        }

        result = resolve_from_alignment_index(
            alignment=alignment,
            pages=pages,
            raw_text=raw_text,
            markdown_text=artifact.ocr_markdown,
        )
        if result is not None:
            result["document_id"] = document.id
            return await self._with_statement_context(
                document=document,
                result=result,
                session=session,
            )

        return self._raw_fallback(document.id, raw_text)

    async def _with_statement_context(
        self,
        *,
        document: Document,
        result: dict[str, Any],
        session: AsyncSession,
    ) -> dict[str, Any]:
        artifact = document.artifact
        markdown_text = artifact.ocr_markdown if artifact else None
        if not markdown_text:
            return _ensure_statement_fields(result)

        service = StatementIndexService(session)
        offsets = result.get("source_offsets")
        start = offsets.get("start") if isinstance(offsets, dict) else None
        end = offsets.get("end") if isinstance(offsets, dict) else None

        if isinstance(start, int) and isinstance(end, int) and start < end:
            candidates = await service.find_overlapping_offsets(
                document_id=document.id,
                start=start,
                end=end,
            )
            scored = [
                _score_statement_by_offsets(statement, start=start, end=end)
                for statement in candidates
            ]
        else:
            line_regions = _list_of_dicts(result.get("line_regions"))
            if not line_regions:
                return _ensure_statement_fields(result)
            candidates = await service.list_statement_details_by_document(
                document_id=document.id
            )
            scored = [
                _score_statement_by_line_regions(
                    statement,
                    selection_line_regions=line_regions,
                )
                for statement in candidates
            ]

        scored = [item for item in scored if item is not None and item.coverage > 0]
        if not scored:
            return _ensure_statement_fields(result)

        statement_names_by_index = _catalog_names_by_index(
            await service.list_catalog_by_document(document_id=document.id)
        )

        expanded = [
            item
            for item in scored
            if item.coverage >= _STATEMENT_EXPANSION_THRESHOLD
            and item.expanded_offsets["start"] is not None
            and item.expanded_offsets["end"] is not None
        ]
        _apply_statement_expansion(
            result=result,
            markdown_text=markdown_text,
            expanded=expanded,
            original_start=start,
            original_end=end,
        )

        result["statements"] = [
            _selection_statement_context(
                item.statement,
                statement_names_by_index=statement_names_by_index,
                matched_parts=item.matched_parts,
                coverage=item.coverage,
            )
            for item in scored
        ]
        return _ensure_statement_fields(result)

    def _raw_fallback(self, document_id: UUID, raw_text: str) -> dict[str, Any]:
        return {
            "document_id": document_id,
            "text": raw_text,
            "raw_pdf_text": raw_text,
            "sentence_indices": [],
            "source_offsets": {"start": None, "end": None},
            "matched_page_indices": [],
            "line_regions": [],
            "matched_blocks_by_page": [],
            "text_match_score": 0.0,
            "resolution_method": "raw_pdf_text",
            "statements": [],
            "selection_expansion": None,
            "resolved_pages": None,
            "debug_metrics": {
                "resolution_method": "raw_pdf_text",
                "final_resolution_method": "raw_pdf_text",
                "text_match_score": 0.0,
                "raw_text_length": len(raw_text),
                "resolved_text_length": len(raw_text),
                "selected_line_count": 0,
                "mapped_line_count": 0,
                "raw_line_count": 0,
                "selected_page_indices": [],
                "preserved_raw_edges": False,
                "fell_back_to_raw": True,
                "partial_line_expanded": False,
                "partial_line_expansion_count": 0,
                "has_source_offsets": False,
                "statement_expanded": False,
            },
        }


def _ensure_statement_fields(result: dict[str, Any]) -> dict[str, Any]:
    result.setdefault("statements", [])
    result.setdefault("selection_expansion", None)
    result.setdefault("resolved_pages", None)
    metrics = result.get("debug_metrics")
    _update_debug_metrics(
        result,
        final_resolution_method=str(result.get("resolution_method") or ""),
        statement_expanded=bool(
            metrics.get("statement_expanded") if isinstance(metrics, dict) else False
        ),
    )
    return result


def _update_debug_metrics(
    result: dict[str, Any],
    *,
    final_resolution_method: str,
    statement_expanded: bool,
    expanded_statement_indices: list[int] | None = None,
) -> None:
    metrics = result.get("debug_metrics")
    if not isinstance(metrics, dict):
        return
    metrics["final_resolution_method"] = final_resolution_method
    metrics["statement_expanded"] = statement_expanded
    metrics["resolved_text_length"] = len(str(result.get("text") or ""))
    offsets = result.get("source_offsets")
    start = offsets.get("start") if isinstance(offsets, dict) else None
    end = offsets.get("end") if isinstance(offsets, dict) else None
    metrics["has_source_offsets"] = (
        isinstance(start, int) and isinstance(end, int) and start < end
    )
    if expanded_statement_indices is not None:
        metrics["expanded_statement_indices"] = expanded_statement_indices


def _apply_statement_expansion(
    *,
    result: dict[str, Any],
    markdown_text: str,
    expanded: list[ScoredStatement],
    original_start: object,
    original_end: object,
) -> None:
    ranges = [
        (start, end)
        for item in expanded
        if isinstance((start := item.expanded_offsets["start"]), int)
        and isinstance((end := item.expanded_offsets["end"]), int)
    ]
    if not ranges:
        return

    expand_start = min(start for start, _end in ranges)
    expand_end = max(end for _start, end in ranges)
    result["text"] = markdown_text[expand_start:expand_end].strip()
    result["source_offsets"] = {"start": expand_start, "end": expand_end}
    result["line_regions"] = _merge_line_regions(item.statement for item in expanded)
    result["matched_page_indices"] = _page_indices_from_line_regions(
        result["line_regions"]
    )
    result["matched_blocks_by_page"] = _blocks_by_page_from_line_regions(
        result["line_regions"]
    )
    result["resolved_pages"] = _selection_pages_from_line_regions(
        result["line_regions"]
    )

    expanded_statement_indices = [item.statement.statement_index for item in expanded]
    result["selection_expansion"] = {
        "original_offsets": {"start": original_start, "end": original_end},
        "expanded_offsets": {"start": expand_start, "end": expand_end},
        "threshold": _STATEMENT_EXPANSION_THRESHOLD,
        "expanded_statement_indices": expanded_statement_indices,
        "expanded_statement_names": _statement_names(
            item.statement for item in expanded
        ),
    }
    if not str(result.get("resolution_method", "")).endswith("_statement_expanded"):
        result["resolution_method"] = (
            f"{result.get('resolution_method')}_statement_expanded"
        )
    _update_debug_metrics(
        result,
        final_resolution_method=result["resolution_method"],
        statement_expanded=True,
        expanded_statement_indices=expanded_statement_indices,
    )


def _list_of_dicts(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _statement_names(statements: Iterable[StatementIndexRecord | None]) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for statement in statements:
        if statement is None:
            continue
        name = statement_display_name(statement)
        if not name or name in seen:
            continue
        seen.add(name)
        output.append(name)
    return output


def _catalog_names_by_index(
    catalog: Iterable[StatementCatalogRecord],
) -> dict[int, str]:
    return {
        statement.statement_index: statement.name
        for statement in catalog
        if statement.name
    }


def _relationship_names(
    pointers: list[int],
    *,
    statement_names_by_index: dict[int, str],
) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for pointer in pointers:
        name = statement_names_by_index.get(pointer)
        if not name or name in seen:
            continue
        seen.add(name)
        output.append(name)
    return output


def _selection_statement_context(
    statement: StatementIndexRecord,
    *,
    statement_names_by_index: dict[int, str],
    matched_parts: list[str] | None = None,
    coverage: float | None = None,
) -> dict[str, Any]:
    payload = statement_context(
        statement,
        matched_parts=matched_parts,
        coverage=coverage,
    )
    payload["reference_names"] = _relationship_names(
        payload["references"],
        statement_names_by_index=statement_names_by_index,
    )
    payload["used_by_names"] = _relationship_names(
        payload["used_by"],
        statement_names_by_index=statement_names_by_index,
    )
    return payload


def _span_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    return max(0, min(a_end, b_end) - max(a_start, b_start))


def _statement_part_spans(
    statement: StatementIndexRecord,
) -> list[tuple[str, int, int]]:
    spans: list[tuple[str, int, int]] = []
    if (
        isinstance(statement.markdown_start_offset, int)
        and isinstance(statement.markdown_end_offset, int)
        and statement.markdown_start_offset < statement.markdown_end_offset
    ):
        spans.append(
            (
                "statement",
                statement.markdown_start_offset,
                statement.markdown_end_offset,
            )
        )
    if (
        isinstance(statement.proof_markdown_start_offset, int)
        and isinstance(statement.proof_markdown_end_offset, int)
        and statement.proof_markdown_start_offset < statement.proof_markdown_end_offset
    ):
        spans.append(
            (
                "proof",
                statement.proof_markdown_start_offset,
                statement.proof_markdown_end_offset,
            )
        )
    return spans


def _expanded_offsets(spans: list[tuple[str, int, int]]) -> ExpandedOffsets:
    if not spans:
        return {"start": None, "end": None}
    return {
        "start": min(start for _part, start, _end in spans),
        "end": max(end for _part, _start, end in spans),
    }


def _score_statement_by_offsets(
    statement: StatementIndexRecord,
    *,
    start: int,
    end: int,
) -> ScoredStatement | None:
    spans = _statement_part_spans(statement)
    if not spans:
        return None
    covered = 0
    total = 0
    matched_parts: list[str] = []
    for part, part_start, part_end in spans:
        overlap = _span_overlap(start, end, part_start, part_end)
        covered += overlap
        total += part_end - part_start
        if overlap > 0:
            matched_parts.append(part)
    if total <= 0:
        return None
    return ScoredStatement(
        statement=statement,
        coverage=covered / total,
        matched_parts=matched_parts,
        expanded_offsets=_expanded_offsets(spans),
    )


def _score_statement_by_line_regions(
    statement: StatementIndexRecord,
    *,
    selection_line_regions: list[dict[str, Any]],
) -> ScoredStatement | None:
    statement_regions = statement.line_regions
    proof_regions = statement.proof_line_regions
    all_regions = [*statement_regions, *proof_regions]
    if not all_regions:
        return None

    matched_parts: list[str] = []
    covered = 0
    for part, regions in (("statement", statement_regions), ("proof", proof_regions)):
        if any(
            _line_regions_overlap(selection_region, statement_region)
            for selection_region in selection_line_regions
            for statement_region in regions
        ):
            matched_parts.append(part)
        covered += sum(
            1
            for statement_region in regions
            if any(
                _line_regions_overlap(selection_region, statement_region)
                for selection_region in selection_line_regions
            )
        )

    return ScoredStatement(
        statement=statement,
        coverage=covered / len(all_regions),
        matched_parts=matched_parts,
        expanded_offsets=_expanded_offsets(_statement_part_spans(statement)),
    )


def _line_region_key(region: dict[str, Any]) -> tuple[Any, ...] | None:
    page_index = region.get("page_index")
    global_line_index = region.get("global_line_index")
    if isinstance(page_index, int) and isinstance(global_line_index, int):
        return ("global", page_index, global_line_index)
    block_index = region.get("block_index")
    line_index = region.get("line_index")
    if (
        isinstance(page_index, int)
        and isinstance(block_index, int)
        and isinstance(line_index, int)
    ):
        return ("block", page_index, block_index, line_index)
    return None


def _line_regions_overlap(left: dict[str, Any], right: dict[str, Any]) -> bool:
    left_key = _line_region_key(left)
    right_key = _line_region_key(right)
    if left_key is not None and left_key == right_key:
        return True
    if left.get("page_index") != right.get("page_index"):
        return False
    left_rect = _region_rect(left)
    right_rect = _region_rect(right)
    if left_rect is None or right_rect is None:
        return False
    return _rect_overlap_ratio(left_rect, right_rect) > 0.15


def _region_rect(region: dict[str, Any]) -> tuple[float, float, float, float] | None:
    bbox = region.get("bbox_2d")
    if not isinstance(bbox, list) or len(bbox) != 4:
        return None
    values: list[float] = []
    for item in bbox:
        if not isinstance(item, (int, float)):
            return None
        values.append(float(item))
    return values[0], values[1], values[2], values[3]


def _rect_overlap_ratio(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> float:
    lx0, ly0, lx1, ly1 = left
    rx0, ry0, rx1, ry1 = right
    ix0 = max(lx0, rx0)
    iy0 = max(ly0, ry0)
    ix1 = min(lx1, rx1)
    iy1 = min(ly1, ry1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    intersection = (ix1 - ix0) * (iy1 - iy0)
    left_area = max((lx1 - lx0) * (ly1 - ly0), 1e-6)
    right_area = max((rx1 - rx0) * (ry1 - ry0), 1e-6)
    return intersection / min(left_area, right_area)


def _merge_line_regions(
    statements: Iterable[StatementIndexRecord],
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for statement in statements:
        for region in [*statement.line_regions, *statement.proof_line_regions]:
            key = _line_region_key(region)
            if key is None:
                rect = region.get("bbox_2d")
                key = ("bbox", region.get("page_index"), tuple(rect or ()))
            if key in seen:
                continue
            seen.add(key)
            merged.append(region)
    merged.sort(
        key=lambda item: (
            item.get("page_index", -1),
            item.get("global_line_index", item.get("line_index", -1)),
        )
    )
    return merged


def _page_indices_from_line_regions(line_regions: list[dict[str, Any]]) -> list[int]:
    return sorted(
        {
            page_index
            for region in line_regions
            if isinstance((page_index := region.get("page_index")), int)
        }
    )


def _blocks_by_page_from_line_regions(
    line_regions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_page: dict[int, set[int]] = {}
    for region in line_regions:
        page_index = region.get("page_index")
        block_index = region.get("block_index")
        if isinstance(page_index, int) and isinstance(block_index, int):
            by_page.setdefault(page_index, set()).add(block_index)
    return [
        {"page_index": page_index, "block_indices": sorted(blocks)}
        for page_index, blocks in sorted(by_page.items())
    ]


def _selection_pages_from_line_regions(
    line_regions: list[dict[str, Any]],
) -> list[dict[str, Any]] | None:
    pages: dict[int, list[dict[str, float]]] = {}
    for region in line_regions:
        page_index = region.get("page_index")
        rect = _region_rect(region)
        if not isinstance(page_index, int) or rect is None:
            continue
        x0, y0, x1, y1 = rect
        pages.setdefault(page_index, []).append(
            {"x0": x0, "y0": y0, "x1": x1, "y1": y1}
        )
    if not pages:
        return None
    return [
        {"page_index": page_index, "rects": rects}
        for page_index, rects in sorted(pages.items())
    ]
