#!/usr/bin/env python3
"""
Verify extracted statements against raw TeX source files.

This script compares parser-extractable statement counts in raw TeX files
against what was extracted to statements.json.

Usage:
    python -m doc_processing.research_pipeline.s02_tex_extract.verify_extracted_statements --paper-id 2012.40007
    python -m doc_processing.research_pipeline.s02_tex_extract.verify_extracted_statements --all
"""

import argparse
import json
from pathlib import Path

from doc_processing.tex_source import extract_tex_directory
from doc_processing.tex_source.latex_parser.statement_extraction import (
    parse_statement_facts,
)
from ..workspace import DEFAULT_DATA_ROOT


def count_environments_in_tex(
    tex_content: str,
    tex_file: Path,
    *,
    normalized_content: str | None = None,
    source_file_rel: str | None = None,
    statement_env_names: list[str] | None = None,
    statement_env_to_type: dict[str, str] | None = None,
) -> dict[str, int]:
    """Count parser-extractable statement environments in TeX content."""
    counts: dict[str, int] = {}
    for statement in parse_statement_facts(
        tex_content,
        tex_file,
        normalized_content=normalized_content,
        source_file_rel=source_file_rel,
        statement_env_names=statement_env_names,
        statement_env_to_type=statement_env_to_type,
    ):
        env_name = statement.canonical_type
        counts[env_name] = counts.get(env_name, 0) + 1

    return counts


def count_source_statements(source_dir: Path) -> dict[str, int]:
    """Count statements from a source tree using the extractor's environment setup."""
    statements = extract_source_statements(source_dir)

    counts: dict[str, int] = {}
    for statement in statements:
        env_name = statement["type"]
        counts[env_name] = counts.get(env_name, 0) + 1
    return counts


def extract_source_statements(source_dir: Path) -> list[dict]:
    """Extract statement records from a source tree using production setup."""
    result = extract_tex_directory(source_dir)
    return [
        {
            "type": statement.canonical_type,
            "label": statement.latex_label,
            "statement": statement.raw_tex,
            "source_file_rel": statement.span.source_file,
            "line_number": (
                statement.environment_span.line_start
                if statement.environment_span is not None
                else statement.span.line_start
            ),
            "_statement_span": (
                (statement.environment_span or statement.span).char_start,
                (statement.environment_span or statement.span).char_end,
            ),
            "_statement_line_span": (
                (statement.environment_span or statement.span).line_start,
                (statement.environment_span or statement.span).line_end,
            ),
        }
        for statement in result.statements
    ]


def _statement_diagnostic(statement: dict) -> dict:
    return {
        "type": statement.get("type"),
        "label": statement.get("label"),
        "statement": statement.get("statement"),
        "source_file_rel": statement.get("source_file_rel"),
        "line_number": statement.get("line_number"),
        "statement_span": list(statement["_statement_span"])
        if isinstance(statement.get("_statement_span"), tuple)
        else None,
        "statement_line_span": list(statement["_statement_line_span"])
        if isinstance(statement.get("_statement_line_span"), tuple)
        else None,
    }


def load_statements_json(paper_dir: Path) -> dict | None:
    """Load the extracted statements.json file."""
    json_file = paper_dir / "statements.json"
    if not json_file.exists():
        return None

    with open(json_file, "r", encoding="utf-8") as f:
        return json.load(f)


def count_extracted_statements(statements_data: dict) -> dict[str, int]:
    """Count statements by type from the extracted JSON."""
    counts = {}
    for stmt in statements_data.get("statements", []):
        stmt_type = stmt.get("type", "unknown")
        counts[stmt_type] = counts.get(stmt_type, 0) + 1
    return counts


def is_paper_directory(path: Path) -> bool:
    """Return True if path appears to be a paper directory."""
    if not path.is_dir() or path.name.startswith("."):
        return False

    return (
        (path / "statements.json").exists()
        or (path / f"{path.name}_source").exists()
        or (path / f"{path.name}_source.tar.gz").exists()
    )


def iter_paper_directories(data_dir: Path) -> list[Path]:
    """Find paper directories under either supported data layouts.

    Supported layouts:
    1) data/<bucket>/<paper_id>
    2) data/<paper_id>
    """
    if is_paper_directory(data_dir):
        return [data_dir]

    paper_dirs: list[Path] = []

    for child in sorted(data_dir.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue

        if is_paper_directory(child):
            paper_dirs.append(child)
            continue

        for grandchild in sorted(child.iterdir()):
            if is_paper_directory(grandchild):
                paper_dirs.append(grandchild)

    return paper_dirs


def find_paper_directory(paper_id: str, data_dir: Path) -> Path | None:
    """Find a paper directory by ID under either supported data layout."""
    direct_candidate = data_dir / paper_id
    if is_paper_directory(direct_candidate):
        return direct_candidate

    for paper_dir in iter_paper_directories(data_dir):
        if paper_dir.name == paper_id:
            return paper_dir

    return None


def verify_paper(
    paper_id: str, data_dir: Path, verbose: bool = True, paper_dir: Path | None = None
) -> dict:
    """Verify a single paper's extracted statements."""
    result = {
        "paper_id": paper_id,
        "status": "unknown",
        "raw_counts": {},
        "extracted_counts": {},
        "source_statements": [],
        "extracted_statements": [],
        "discrepancies": [],
    }

    # Find paper directory
    if paper_dir is None:
        paper_dir = find_paper_directory(paper_id, data_dir)

    if not paper_dir:
        result["status"] = "paper_not_found"
        if verbose:
            print(f"{paper_id}: Paper directory not found")
        return result

    # Load extracted statements
    statements_data = load_statements_json(paper_dir)
    if not statements_data:
        result["status"] = "no_statements_json"
        if verbose:
            print(f"{paper_id}: No statements.json found")
        return result

    # Find source directory
    source_dir = paper_dir / f"{paper_id}_source"
    if not source_dir.exists():
        result["status"] = "no_source_dir"
        if verbose:
            print(f"{paper_id}: Source not extracted")
        return result

    # Count parser-extractable environments in raw TeX files using the same
    # discovered environment map and alias normalization as the extractor.
    try:
        source_statements = extract_source_statements(source_dir)
    except Exception as e:
        result["status"] = "source_parse_error"
        if verbose:
            print(f"{paper_id}: Source parse error: {e}")
        return result

    raw_counts: dict[str, int] = {}
    for statement in source_statements:
        statement_type = statement["type"]
        raw_counts[statement_type] = raw_counts.get(statement_type, 0) + 1
    result["raw_counts"] = raw_counts
    result["source_statements"] = [
        _statement_diagnostic(statement) for statement in source_statements
    ]

    # Get extracted counts
    extracted_counts = count_extracted_statements(statements_data)
    result["extracted_counts"] = extracted_counts
    result["extracted_statements"] = [
        {
            "type": statement.get("type"),
            "label": statement.get("label"),
            "statement": statement.get("statement"),
        }
        for statement in statements_data.get("statements", [])
        if isinstance(statement, dict)
    ]

    # Compare counts
    all_types = set(raw_counts.keys()) | set(extracted_counts.keys())
    discrepancies = []

    for stmt_type in sorted(all_types):
        raw = raw_counts.get(stmt_type, 0)
        extracted = extracted_counts.get(stmt_type, 0)
        if raw != extracted:
            discrepancies.append(
                {
                    "type": stmt_type,
                    "in_tex": raw,
                    "extracted": extracted,
                    "diff": raw - extracted,
                }
            )

    result["discrepancies"] = discrepancies

    if discrepancies:
        result["status"] = "discrepancies_found"
        if verbose:
            print(f"{paper_id}: DISCREPANCIES FOUND")
            for d in discrepancies:
                print(
                    f"  {d['type']}: TeX has {d['in_tex']}, extracted {d['extracted']} (diff: {d['diff']})"
                )
    else:
        result["status"] = "ok"
        total = sum(extracted_counts.values())
        if verbose:
            print(f"{paper_id}: OK ({total} statements verified)")

    return result


def verify_all_papers(data_dir: Path) -> list[dict]:
    """Verify all papers in the data directory."""
    results = []

    for paper_dir in iter_paper_directories(data_dir):
        # Only check papers that have statements.json
        if (paper_dir / "statements.json").exists():
            result = verify_paper(paper_dir.name, data_dir, paper_dir=paper_dir)
            results.append(result)

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Verify extracted statements against raw TeX source"
    )
    parser.add_argument("--paper-id", help="Verify a specific paper ID")
    parser.add_argument(
        "--all", action="store_true", help="Verify all papers with statements.json"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Path to the data directory",
    )

    args = parser.parse_args()

    if not args.data_dir.exists():
        print(f"Error: Data directory not found: {args.data_dir}")
        return 1

    if args.paper_id:
        result = verify_paper(args.paper_id, args.data_dir)
        return 0 if result["status"] == "ok" else 1

    elif args.all:
        results = verify_all_papers(args.data_dir)

        # Summary
        print("\n" + "=" * 50)
        ok = sum(1 for r in results if r["status"] == "ok")
        discrepant = sum(1 for r in results if r["status"] == "discrepancies_found")
        print(
            f"Summary: {ok} OK, {discrepant} with discrepancies, {len(results)} total"
        )

        if discrepant > 0:
            print("\nPapers with discrepancies:")
            for r in results:
                if r["status"] == "discrepancies_found":
                    print(f"  {r['paper_id']}")

        return 0

    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    exit(main())
