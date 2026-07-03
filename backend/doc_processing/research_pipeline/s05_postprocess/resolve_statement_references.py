#!/usr/bin/env python3
"""
Resolve statement references across GLM-5 part JSON files.

This facade preserves the original CLI and import surface while delegating the
implementation to shared reference-resolution modules.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from doc_processing.references.resolver import (
    resolve_directory as resolve_shared_directory,
)
from .programmatic_reference_audit.audit import (
    attach_reference_audits_to_statements,
)

logger = logging.getLogger(__name__)


def resolve_directory(
    input_dir: Path,
    print_unresolved: bool = False,
    *,
    link_equation_bboxes: bool = True,
    bbox_near_window: int = 40,
    bbox_global_fallback: bool = True,
    bbox_anchor_topk: int = 3,
) -> dict:
    """Resolve references, then attach programmatic audit fields to statements.

    Resolution remains owned by the shared resolver. This postprocess facade
    adds audit payloads after resolution so audit mismatches cannot affect link
    selection or equation bbox linking.
    """
    result = resolve_shared_directory(
        input_dir,
        print_unresolved=print_unresolved,
        link_equation_bboxes=link_equation_bboxes,
        bbox_near_window=bbox_near_window,
        bbox_global_fallback=bbox_global_fallback,
        bbox_anchor_topk=bbox_anchor_topk,
    )
    statements = result.get("statements")
    if isinstance(statements, list):
        audit_totals = attach_reference_audits_to_statements(
            [statement for statement in statements if isinstance(statement, dict)]
        )
        summary = result.get("summary")
        if isinstance(summary, dict):
            summary.update(audit_totals)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resolve references across GLM-5 part JSON files for one paper."
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to one paper's llm_output/GLM-5 directory containing *_part_*.json files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path (default: <input>/resolved_statements.json).",
    )
    parser.add_argument(
        "--print-unresolved",
        action="store_true",
        help="Print unresolved absolute references after resolution.",
    )
    parser.add_argument(
        "--link-equation-bboxes",
        action="store_true",
        default=True,
        help="Enable second-stage equation linking via bbox artifacts (default: enabled).",
    )
    parser.add_argument(
        "--no-link-equation-bboxes",
        action="store_false",
        dest="link_equation_bboxes",
        help="Disable equation linking via bbox artifacts.",
    )
    parser.add_argument(
        "--bbox-near-window",
        type=int,
        default=40,
        help="Near-search window in global bbox block distance (default: 40).",
    )
    parser.add_argument(
        "--no-bbox-global-fallback",
        action="store_true",
        help="Disable global bbox fallback when no near equation tag is found.",
    )
    parser.add_argument(
        "--bbox-anchor-topk",
        type=int,
        default=3,
        help="Maximum number of statement anchor bbox candidates to retain (default: 3).",
    )
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()

    input_dir = args.input.resolve()
    if not input_dir.exists() or not input_dir.is_dir():
        logger.error("Input directory not found or not a directory: %s", input_dir)
        return 1

    output_path = (
        args.output.resolve() if args.output else input_dir / "resolved_statements.json"
    )

    try:
        result = resolve_directory(
            input_dir,
            print_unresolved=args.print_unresolved,
            link_equation_bboxes=args.link_equation_bboxes,
            bbox_near_window=max(1, args.bbox_near_window),
            bbox_global_fallback=not args.no_bbox_global_fallback,
            bbox_anchor_topk=max(1, args.bbox_anchor_topk),
        )
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1
    except Exception as exc:  # pragma: no cover - defensive CLI guard
        logger.error("Failed to resolve references: %s", exc)
        return 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    summary = result["summary"]
    print(f"Wrote: {output_path}")
    print(
        "Summary:"
        f" parts_processed={summary['parts_processed']}"
        f" parts_skipped={summary['parts_skipped']}"
        f" statements_total={summary['statements_total']}"
        f" references_total={summary['references_total']}"
        f" absolute_references_total={summary['absolute_references_total']}"
        f" resolved={summary['absolute_references_resolved']}"
        f" unresolved={summary['absolute_references_unresolved']}"
        f" resolution_rate={summary['resolution_rate']}"
        f" analysis_success={summary['analysis_success_total']}"
        f" analysis_citation={summary['analysis_citation_total']}"
        f" analysis_failure={summary['analysis_failure_total']}"
        f" equation_refs={summary['equation_references_total']}"
        f" eq_linked_stmt={summary['equation_references_linked_statement']}"
        f" eq_linked_bbox_only={summary['equation_references_linked_bbox_only']}"
        f" eq_unresolved={summary['equation_references_unresolved']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
