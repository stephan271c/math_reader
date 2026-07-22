#!/usr/bin/env python3
"""Extract mathematical statements and link references from arXiv LaTeX source.

This stage owns the ``statements.json`` contract: statement rows are parsed from
normalized TeX, reference objects are projected into legacy JSON payloads, and
private extraction metadata is stripped before persistence.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from doc_processing.latex_utils.references.policy import (
    ReferencePolicy,
    build_reference_policy,
)
from doc_processing.tex_source import (
    AuxCompilationInput,
    AuxCompilationResult,
    extract_tex_directory,
    legacy_payload_from_result,
)
from project_paths import DATA_ROOT
from .source_archive_utils import (
    compile_aux_mappings,
    extract_source,
    get_paper_directory,
)


class _ResearchAuxCompiler:
    """Adapt the historical compiler helper to the production-neutral protocol."""

    def compile(self, compilation_input: AuxCompilationInput) -> AuxCompilationResult:
        tex_files = [
            compilation_input.source_root / relative
            for relative in compilation_input.reachable_files
            if relative.casefold().endswith(".tex")
        ]
        labels, bibliography, available, metadata = compile_aux_mappings(
            compilation_input.source_root,
            tex_files,
        )
        had_errors = bool(metadata.get("had_errors"))
        status = (
            "available"
            if available or labels or bibliography
            else "failed"
            if had_errors
            else "unavailable"
        )
        return AuxCompilationResult(
            status=status,
            label_to_display_number=labels,
            bibliography_key_to_marker=bibliography,
            had_errors=had_errors,
            metadata=metadata,
        )


def _statement_dedupe_key(stmt: dict[str, Any]) -> tuple[Any, ...]:
    """Build a stable key from extraction spans before private metadata is removed."""
    source_file_rel = str(stmt.get("source_file_rel") or stmt.get("source_file") or "")
    statement_type = str(stmt.get("type") or "")
    label = stmt.get("label")

    span = stmt.get("_statement_span")
    span_key = (
        (int(span[0]), int(span[1]))
        if isinstance(span, tuple) and len(span) == 2
        else None
    )

    line_span = stmt.get("_statement_line_span")
    line_span_key = (
        (int(line_span[0]), int(line_span[1]))
        if isinstance(line_span, tuple) and len(line_span) == 2
        else None
    )

    proof_span = stmt.get("_proof_span")
    proof_span_key = (
        (int(proof_span[0]), int(proof_span[1]))
        if isinstance(proof_span, tuple) and len(proof_span) == 2
        else None
    )

    if span_key is not None or line_span_key is not None or isinstance(label, str):
        return (
            statement_type,
            source_file_rel,
            label or "",
            span_key,
            line_span_key,
            proof_span_key,
        )

    # Fallback for non-standard rows that lack extraction metadata.
    return (statement_type, source_file_rel, str(stmt.get("statement") or ""))


def _dedupe_statement_rows(
    statements: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Remove duplicate statement rows introduced by multi-file source trees."""
    seen: set[tuple[Any, ...]] = set()
    unique: list[dict[str, Any]] = []
    duplicate_rows = 0
    for stmt in statements:
        key = _statement_dedupe_key(stmt)
        if key in seen:
            duplicate_rows += 1
            continue
        seen.add(key)
        unique.append(stmt)
    return unique, duplicate_rows


def process_paper(
    paper_id: str,
    data_dir: Path,
    cleanup: bool = False,
    *,
    compile_aux: bool = True,
    reference_policy: ReferencePolicy | None = None,
) -> dict | None:
    """Adapt one historical paper directory to the promoted typed extractor."""
    print(f"Processing paper: {paper_id}")
    paper_dir = get_paper_directory(paper_id, data_dir)
    if not paper_dir:
        print(f"  Paper directory not found: {paper_id}")
        return None

    source_dir = extract_source(paper_dir, paper_id)
    if not source_dir:
        return None
    typed_result = extract_tex_directory(
        source_dir,
        aux_compiler=_ResearchAuxCompiler() if compile_aux else None,
        reference_policy=reference_policy or ReferencePolicy(),
    )
    if typed_result.status in {"unavailable", "invalid"}:
        return None
    result = legacy_payload_from_result(typed_result, paper_id=paper_id)

    output_file = paper_dir / "statements.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"  Saved: {output_file}")

    if cleanup:
        source_file = paper_dir / f"{paper_id}_source.tar.gz"
        if source_dir.exists():
            shutil.rmtree(source_dir)
            print(f"  Deleted extracted directory: {source_dir.name}")
        if source_file.exists():
            source_file.unlink()
            print(f"  Deleted source file: {source_file.name}")

    return result


def process_all_papers(
    data_dir: Path,
    subdir: str | None = None,
    cleanup: bool = False,
    *,
    compile_aux: bool = True,
    reference_policy: ReferencePolicy | None = None,
) -> list[dict]:
    results = []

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
            result = process_paper(
                paper_id,
                data_dir,
                cleanup=cleanup,
                compile_aux=compile_aux,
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
        default=DATA_ROOT,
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
        help="Disable best-effort pdflatex aux extraction",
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
        result = process_paper(
            args.paper_id,
            args.data_dir,
            cleanup=args.cleanup,
            compile_aux=compile_aux,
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
