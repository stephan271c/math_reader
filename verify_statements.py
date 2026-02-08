#!/usr/bin/env python3
"""
Verify extracted statements against raw TeX source files.

This script compares the number of statement environments found via regex
in the raw TeX files against what was extracted to statements.json.

Usage:
    python verify_statements.py --paper-id 2012.40007
    python verify_statements.py --all
"""

import argparse
import json
import re
from pathlib import Path

# Import environment definitions from extract_statements
from extract_statements import STATEMENT_ENVIRONMENTS, ALL_ENV_NAMES


def count_environments_in_tex(tex_content: str) -> dict[str, int]:
    """Count all statement environments in raw TeX content.
    
    Excludes commented-out environments (lines starting with %).
    """
    # Filter out commented lines
    lines = tex_content.split('\n')
    uncommented_lines = [line for line in lines if not line.strip().startswith('%')]
    filtered_content = '\n'.join(uncommented_lines)
    
    counts = {}
    
    for env_name in ALL_ENV_NAMES:
        # Match \begin{env_name} (case insensitive)
        pattern = re.compile(r"\\begin\{" + re.escape(env_name) + r"\}", re.IGNORECASE)
        matches = pattern.findall(filtered_content)
        if matches:
            counts[env_name.lower()] = len(matches)
    
    return counts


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


def normalize_counts(raw_counts: dict[str, int]) -> dict[str, int]:
    """Normalize raw environment counts to canonical types."""
    # Create reverse mapping: environment name -> canonical type
    env_to_type = {}
    for canonical, variants in STATEMENT_ENVIRONMENTS.items():
        for variant in variants:
            env_to_type[variant] = canonical
    
    normalized = {}
    for env_name, count in raw_counts.items():
        canonical = env_to_type.get(env_name, env_name)
        normalized[canonical] = normalized.get(canonical, 0) + count
    
    return normalized


def verify_paper(paper_id: str, data_dir: Path, verbose: bool = True) -> dict:
    """Verify a single paper's extracted statements."""
    result = {
        "paper_id": paper_id,
        "status": "unknown",
        "raw_counts": {},
        "extracted_counts": {},
        "discrepancies": [],
    }
    
    # Find paper directory
    paper_dir = None
    for bucket_dir in data_dir.iterdir():
        if bucket_dir.is_dir():
            candidate = bucket_dir / paper_id
            if candidate.exists():
                paper_dir = candidate
                break
    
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
    
    # Count environments in raw TeX files
    tex_files = list(source_dir.rglob("*.tex"))
    raw_counts = {}
    for tex_file in tex_files:
        try:
            content = tex_file.read_text(encoding="utf-8", errors="replace")
            file_counts = count_environments_in_tex(content)
            for env, count in file_counts.items():
                raw_counts[env] = raw_counts.get(env, 0) + count
        except Exception as e:
            if verbose:
                print(f"  Warning: Error reading {tex_file}: {e}")
    
    # Normalize raw counts to canonical types
    normalized_raw = normalize_counts(raw_counts)
    result["raw_counts"] = normalized_raw
    
    # Get extracted counts
    extracted_counts = count_extracted_statements(statements_data)
    result["extracted_counts"] = extracted_counts
    
    # Compare counts
    all_types = set(normalized_raw.keys()) | set(extracted_counts.keys())
    discrepancies = []
    
    for stmt_type in sorted(all_types):
        raw = normalized_raw.get(stmt_type, 0)
        extracted = extracted_counts.get(stmt_type, 0)
        if raw != extracted:
            discrepancies.append({
                "type": stmt_type,
                "in_tex": raw,
                "extracted": extracted,
                "diff": raw - extracted,
            })
    
    result["discrepancies"] = discrepancies
    
    if discrepancies:
        result["status"] = "discrepancies_found"
        if verbose:
            print(f"{paper_id}: DISCREPANCIES FOUND")
            for d in discrepancies:
                print(f"  {d['type']}: TeX has {d['in_tex']}, extracted {d['extracted']} (diff: {d['diff']})")
    else:
        result["status"] = "ok"
        total = sum(extracted_counts.values())
        if verbose:
            print(f"{paper_id}: OK ({total} statements verified)")
    
    return result


def verify_all_papers(data_dir: Path) -> list[dict]:
    """Verify all papers in the data directory."""
    results = []
    
    for bucket_dir in sorted(data_dir.iterdir()):
        if not bucket_dir.is_dir() or bucket_dir.name.startswith("."):
            continue
        
        for paper_dir in sorted(bucket_dir.iterdir()):
            if not paper_dir.is_dir():
                continue
            
            # Only check papers that have statements.json
            if (paper_dir / "statements.json").exists():
                result = verify_paper(paper_dir.name, data_dir)
                results.append(result)
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Verify extracted statements against raw TeX source"
    )
    parser.add_argument(
        "--paper-id",
        help="Verify a specific paper ID"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Verify all papers with statements.json"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).parent / "data",
        help="Path to the data directory"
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
        print(f"Summary: {ok} OK, {discrepant} with discrepancies, {len(results)} total")
        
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
