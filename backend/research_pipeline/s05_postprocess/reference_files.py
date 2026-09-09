"""Research part ingestion and OCR discovery around shared reference resolution."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from doc_processing.extraction.contracts import (
    FlattenedStatementPayload,
    NormalizedExtractionPayload,
)
from doc_processing.extraction.normalization import as_normalized_extraction_payload
from doc_processing.extraction.parts import (
    ExtractionPartPayloadError,
    flatten_statement_payloads_strict,
)
from doc_processing.layout.artifacts.bbox_index import (
    DocumentBboxIndex,
    build_document_statement_bbox_index,
)
from doc_processing.layout.artifacts.ocr_blocks import parse_external_ocr_blocks_payload
from doc_processing.references.resolver import resolve_references
from doc_processing.references.summary import build_reference_resolution_summary

logger = logging.getLogger(__name__)
PART_PATTERN = "*_part_*.json"


def derive_bbox_file(
    source_files: list[str],
    *,
    base_path: Path | None = None,
) -> tuple[str | None, Path | None]:
    """Locate the OCR bbox artifact implied by known extraction layouts."""
    for raw_source in source_files:
        source_path = Path(raw_source)
        if not source_path.is_absolute() and base_path is not None:
            source_path = base_path / source_path
        elif not source_path.exists():
            source_path = Path.cwd() / source_path
        if not source_path.exists():
            continue
        if source_path.parent.name == "split":
            paper_dir = source_path.parent.parent
            paper_id = paper_dir.name
            bbox_file = paper_dir / f"{paper_id}.json"
            if bbox_file.exists():
                return paper_id, bbox_file
        if source_path.parent.name == "chunks":
            workspace_dir = source_path.parent.parent
            document_id = workspace_dir.name
            bbox_file = workspace_dir / "ocr" / "blocks.json"
            if bbox_file.exists():
                return document_id, bbox_file
    return None, None


def load_bbox_index(
    source_files: list[str],
    *,
    base_path: Path | None = None,
) -> DocumentBboxIndex | None:
    """Load bbox evidence if available; malformed or absent OCR data is non-fatal."""
    paper_id, bbox_file = derive_bbox_file(source_files, base_path=base_path)
    if not paper_id or not bbox_file:
        return None

    try:
        raw_payload: object = json.loads(bbox_file.read_text(encoding="utf-8"))
        payload = parse_external_ocr_blocks_payload(raw_payload)
    except (OSError, json.JSONDecodeError, ValueError):
        logger.warning("Could not parse OCR bbox file: %s", bbox_file)
        return None

    index = build_document_statement_bbox_index(paper_id, payload)
    index["bbox_file"] = str(bbox_file)
    return index


def load_flattened_statements(
    part_files: list[Path],
) -> tuple[list[FlattenedStatementPayload], int, int, list[str]]:
    """Read part files and return flattened statements plus ingestion counts."""
    skipped = 0
    payloads: list[tuple[str, NormalizedExtractionPayload]] = []

    for part_file in part_files:
        try:
            payload = json.loads(part_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Skipping unreadable JSON file %s: %s", part_file, exc)
            skipped += 1
            continue
        if not isinstance(payload, dict):
            logger.warning("Skipping %s: JSON payload is not an object", part_file)
            skipped += 1
            continue

        try:
            normalized_payload = as_normalized_extraction_payload(payload)
        except ValueError as exc:
            raise ExtractionPartPayloadError(
                f"Extraction part {part_file.name} violates normalized "
                f"extraction contract: {exc}"
            ) from exc
        payloads.append((part_file.name, normalized_payload))

    flattened = flatten_statement_payloads_strict(payloads)
    return (
        [statement.to_payload() for statement in flattened.statements],
        flattened.processed,
        skipped,
        flattened.source_files,
    )


def resolve_directory(
    input_dir: Path,
    print_unresolved: bool = False,
    *,
    link_equation_bboxes: bool = True,
    bbox_block_radius: int = 40,
    bbox_global_fallback: bool = True,
    bbox_anchor_topk: int = 3,
) -> dict[str, Any]:
    """Resolve a directory of part files into statements plus summary metadata."""
    part_files = sorted(path for path in input_dir.glob(PART_PATTERN) if path.is_file())
    if not part_files:
        raise FileNotFoundError(
            f"No part files matching {PART_PATTERN!r} found in {input_dir}"
        )

    statements, parts_processed, parts_skipped, source_files = (
        load_flattened_statements(part_files)
    )
    bbox_index = load_bbox_index(source_files) if link_equation_bboxes else None

    result = resolve_references(
        statements,
        bbox_index=bbox_index,
        link_equation_bboxes=link_equation_bboxes,
        bbox_block_radius=bbox_block_radius,
        bbox_global_fallback=bbox_global_fallback,
        bbox_anchor_topk=bbox_anchor_topk,
    )
    resolved_statements = result.statements

    summary = build_reference_resolution_summary(
        stats=result.stats,
        statements_total=len(resolved_statements),
        bbox_index_loaded=bool(bbox_index),
        extra_fields={
            "input_dir": str(input_dir),
            "parts_processed": parts_processed,
            "parts_skipped": parts_skipped,
        },
    )

    if print_unresolved and result.unresolved:
        print("Unresolved absolute references:")
        for item in result.unresolved:
            print(
                f"  idx={item.index} raw={item.raw!r} target={item.target!r} "
                f"method={item.resolution_method!r}"
            )

    return {"statements": resolved_statements, "summary": summary}
