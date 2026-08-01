#!/usr/bin/env python3
"""Inventory artifacts used by the post-LaTeX-refactor benchmark reset."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..workspace import (
    DEFAULT_DATA_ROOT,
    DEFAULT_PROCESSED_OUTPUT_ROOT,
)

NUMERIC_COUNT_KEYS = (
    "statement_file_count",
    "total_statements",
    "zero_statement_file_count",
    "invalid_statement_file_count",
    "resolved_statement_file_count",
    "verification_report_count",
)


def _relative_path(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def iter_statement_files(data_dir: Path) -> list[Path]:
    """Find statements.json files in supported data layouts."""
    files = {
        path
        for pattern in ("*/*/statements.json", "*/statements.json")
        for path in data_dir.glob(pattern)
        if path.is_file()
    }
    return sorted(files)


def _statement_count(path: Path) -> tuple[int | None, str | None]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"

    statements = payload.get("statements") if isinstance(payload, dict) else None
    if not isinstance(statements, list):
        return None, "statements is missing or is not a list"
    return len(statements), None


def build_inventory(data_dir: Path, processed_dir: Path) -> dict[str, Any]:
    data_root = data_dir.resolve()
    processed_root = processed_dir.resolve()
    statement_files = iter_statement_files(data_root)

    total_statements = 0
    zero_statement_files: list[str] = []
    invalid_statement_files: list[dict[str, str]] = []

    for path in statement_files:
        count, error = _statement_count(path)
        rel_path = _relative_path(path, data_root)
        if error is not None:
            invalid_statement_files.append({"path": rel_path, "error": error})
            continue
        assert count is not None
        total_statements += count
        if count == 0:
            zero_statement_files.append(rel_path)

    resolved_files = (
        sorted(processed_root.glob("**/llm_output/GLM-5/resolved_statements.json"))
        if processed_root.exists()
        else []
    )
    verification_reports = (
        sorted(processed_root.glob("**/llm_output/GLM-5/verification_report.json"))
        if processed_root.exists()
        else []
    )

    counts = {
        "statement_file_count": len(statement_files),
        "total_statements": total_statements,
        "zero_statement_file_count": len(zero_statement_files),
        "invalid_statement_file_count": len(invalid_statement_files),
        "resolved_statement_file_count": len(resolved_files),
        "verification_report_count": len(verification_reports),
    }

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "data_dir": data_root.as_posix(),
        "processed_dir": processed_root.as_posix(),
        "counts": counts,
        "zero_statement_files": zero_statement_files,
        "invalid_statement_files": invalid_statement_files,
    }


def add_comparison(
    inventory: dict[str, Any], previous_inventory: dict[str, Any]
) -> dict[str, Any]:
    current_counts = inventory.get("counts", {})
    previous_counts = previous_inventory.get("counts", {})
    deltas: dict[str, int] = {}

    for key in NUMERIC_COUNT_KEYS:
        current = current_counts.get(key)
        previous = previous_counts.get(key)
        if isinstance(current, int) and isinstance(previous, int):
            deltas[key] = current - previous

    previous_zero = set(previous_inventory.get("zero_statement_files", []))
    current_zero = set(inventory.get("zero_statement_files", []))

    inventory["comparison"] = {
        "compare_to": previous_inventory.get("generated_at"),
        "count_deltas": deltas,
        "new_zero_statement_files": sorted(current_zero - previous_zero),
        "no_longer_zero_statement_files": sorted(previous_zero - current_zero),
    }
    return inventory


def load_inventory(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Inventory is not a JSON object: {path}")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Write post-LaTeX-refactor benchmark inventory counts."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Path to the data directory.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=DEFAULT_PROCESSED_OUTPUT_ROOT,
        help="Path to processed_output.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Path to write the inventory JSON.",
    )
    parser.add_argument(
        "--compare-to",
        type=Path,
        default=None,
        help="Optional previous inventory JSON to diff against.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.data_dir.exists() or not args.data_dir.is_dir():
        print(f"Error: data directory not found: {args.data_dir}")
        return 1

    inventory = build_inventory(args.data_dir, args.processed_dir)
    if args.compare_to is not None:
        inventory = add_comparison(inventory, load_inventory(args.compare_to))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(inventory, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
