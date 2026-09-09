#!/usr/bin/env python3
"""Extract mathematical statements and link references from arXiv LaTeX source.

This stage owns the ``statements.json`` contract: statement rows are parsed from
normalized TeX, reference objects are projected into legacy JSON payloads, and
private extraction metadata is stripped before persistence.
"""

from __future__ import annotations

import argparse
from functools import partial
import json
import shutil
from pathlib import Path

from doc_processing.latex_utils.references.policy import (
    ReferencePolicy,
    build_reference_policy,
)
from doc_processing.tex_source import (
    compile_aux as compile_aux_source,
    extract_tex_directory,
)
from ..workspace import DEFAULT_DATA_ROOT
from .source_archive_utils import extract_source, get_paper_directory
from .legacy_serialization import LegacyPayload, legacy_payload_from_result
from .gold_publication import (
    assess_gold_eligibility,
    compare_gold_membership,
    has_gold_membership_schema,
    publish_staged_gold,
    stage_gold_payload,
)


def extract_and_publish_gold(
    paper_id: str,
    data_dir: Path,
    cleanup: bool = False,
    *,
    compile_aux: bool = True,
    aux_timeout_seconds: float = 45.0,
    reference_policy: ReferencePolicy | None = None,
) -> LegacyPayload | None:
    """Extract and stage gold, publishing only when eligible for replacement.

    Return the published payload, or None when extraction is unavailable or
    output remains staged. With cleanup=True, remove sources after publication.
    """
    print(f"Processing paper: {paper_id}")
    paper_dir = get_paper_directory(paper_id, data_dir)
    if not paper_dir:
        print(f"  Paper directory not found: {paper_id}")
        return None

    source_dir = extract_source(paper_dir, paper_id)
    if not source_dir:
        return None
    extraction = extract_tex_directory(
        source_dir,
        aux_compiler=(
            partial(
                compile_aux_source,
                timeout_seconds=aux_timeout_seconds,
            )
            if compile_aux
            else None
        ),
        reference_policy=reference_policy or ReferencePolicy(),
    )
    if extraction.status in {"unavailable", "invalid"}:
        return None
    gold_payload = legacy_payload_from_result(extraction, paper_id=paper_id)

    output_file = paper_dir / "statements.json"
    previous: object | None = None
    previous_is_usable = True
    if output_file.is_file():
        try:
            previous = json.loads(output_file.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            previous_is_usable = False
        else:
            previous_is_usable = has_gold_membership_schema(previous)
    staged_file = stage_gold_payload(output_file, gold_payload)
    comparison = compare_gold_membership(previous, gold_payload)
    if comparison is not None:
        print(
            "  Gold membership: "
            f"old={comparison.old_count}, new={comparison.new_count}, "
            f"shared={comparison.shared_count}, old_only={comparison.old_only_count}, "
            f"new_only={comparison.new_only_count}"
        )
    eligibility = assess_gold_eligibility(extraction)
    if not eligibility.eligible:
        print(
            f"  Staged without replacing gold: {staged_file} "
            f"({', '.join(eligibility.reasons)})"
        )
        return None
    if not previous_is_usable:
        print(f"  Staged without replacing malformed existing gold: {staged_file}")
        return None
    publish_staged_gold(staged_file, output_file)
    print(f"  Saved: {output_file}")

    if cleanup:
        source_file = paper_dir / f"{paper_id}_source.tar.gz"
        if source_dir.exists():
            shutil.rmtree(source_dir)
            print(f"  Deleted extracted directory: {source_dir.name}")
        if source_file.exists():
            source_file.unlink()
            print(f"  Deleted source file: {source_file.name}")

    return gold_payload


def process_all_papers(
    data_dir: Path,
    subdir: str | None = None,
    cleanup: bool = False,
    *,
    compile_aux: bool = True,
    aux_timeout_seconds: float = 45.0,
    reference_policy: ReferencePolicy | None = None,
) -> list[LegacyPayload]:
    results: list[LegacyPayload] = []

    if subdir:
        bucket_dir = data_dir / subdir
        if not bucket_dir.exists() or not bucket_dir.is_dir():
            print(f"Error: Subdirectory not found: {subdir}")
            return []
        dirs_to_process = [bucket_dir]
    else:
        dirs_to_process = sorted(
            [d for d in data_dir.iterdir() if d.is_dir() and not d.name.startswith(".")]
        )

    for bucket_dir in dirs_to_process:
        print(f"Processing directory: {bucket_dir.name}")
        for paper_dir in sorted(bucket_dir.iterdir()):
            if not paper_dir.is_dir():
                continue

            paper_id = paper_dir.name
            result = extract_and_publish_gold(
                paper_id,
                data_dir,
                cleanup=cleanup,
                compile_aux=compile_aux,
                aux_timeout_seconds=aux_timeout_seconds,
                reference_policy=reference_policy,
            )
            if result:
                results.append(result)

    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract mathematical statements and link references from arXiv LaTeX source files"
    )
    parser.add_argument(
        "--paper-id", help="Process a specific paper ID (e.g., 2012.40007)"
    )
    parser.add_argument(
        "--all", action="store_true", help="Process all papers in the data directory"
    )
    parser.add_argument(
        "--subdir", help="Process a specific subdirectory (e.g., '101-200')"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Path to the data directory (default: ./data)",
    )
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Delete extracted source directory and source archive after processing",
    )
    parser.add_argument(
        "--no-aux-compile",
        action="store_true",
        help="Disable the fixed best-effort historical AUX workflow",
    )
    parser.add_argument(
        "--aux-timeout-seconds",
        type=float,
        default=45.0,
        help="Per-attempt timeout for the fixed historical AUX workflow",
    )
    parser.add_argument(
        "--reference-profile",
        choices=["gold", "legacy"],
        default="gold",
        help="Reference extraction profile (default: gold)",
    )
    parser.add_argument(
        "--enable-bracket-citations",
        action="store_true",
        help="Enable bracket citation parsing like [12] and [smith24] in gold profile",
    )
    parser.add_argument(
        "--textual-absolute-mode",
        choices=["guarded", "legacy", "off"],
        help="Textual absolute reference parsing mode (gold defaults to guarded, legacy defaults to legacy)",
    )
    parser.add_argument(
        "--reference-scope",
        choices=["math", "all"],
        default="math",
        help="Reference resolution scope: math-only (default) or include non-math objects (all)",
    )
    parser.add_argument(
        "--suppress-low-confidence-textual-unlinked",
        action="store_true",
        help="Suppress low-confidence unresolved textual absolute references",
    )

    args = parser.parse_args()

    if not args.data_dir.exists():
        print(f"Error: Data directory not found: {args.data_dir}")
        return 1

    compile_aux = not args.no_aux_compile
    reference_policy = build_reference_policy(
        args.reference_profile,
        enable_bracket_citations=args.enable_bracket_citations,
        textual_absolute_mode=args.textual_absolute_mode,
        reference_scope=args.reference_scope,
        suppress_low_confidence_textual_unlinked=args.suppress_low_confidence_textual_unlinked,
    )

    if args.paper_id:
        result = extract_and_publish_gold(
            args.paper_id,
            args.data_dir,
            cleanup=args.cleanup,
            compile_aux=compile_aux,
            aux_timeout_seconds=args.aux_timeout_seconds,
            reference_policy=reference_policy,
        )
        if result:
            print(f"\nExtracted {len(result['statements'])} statements")
        return 0 if result else 1

    if args.subdir:
        results = process_all_papers(
            args.data_dir,
            subdir=args.subdir,
            cleanup=args.cleanup,
            compile_aux=compile_aux,
            aux_timeout_seconds=args.aux_timeout_seconds,
            reference_policy=reference_policy,
        )
        total_statements = sum(len(r["statements"]) for r in results)
        print(
            f"\nProcessed {len(results)} papers, extracted {total_statements} statements"
        )
        return 0

    if args.all:
        results = process_all_papers(
            args.data_dir,
            cleanup=args.cleanup,
            compile_aux=compile_aux,
            aux_timeout_seconds=args.aux_timeout_seconds,
            reference_policy=reference_policy,
        )
        total_statements = sum(len(r["statements"]) for r in results)
        print(
            f"\nProcessed {len(results)} papers, extracted {total_statements} statements"
        )
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
