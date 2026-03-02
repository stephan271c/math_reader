#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

PROOF_MARKERS = (
    re.compile(r"\\begin\{proof\*?\}", re.IGNORECASE),
    re.compile(r"\\proof\b", re.IGNORECASE),
    re.compile(r"(?:^|\n)\s*proof\.?(?=\s|$)", re.IGNORECASE),
)


@dataclass(frozen=True, slots=True)
class SplitResult:
    statement: str
    proof: str | None
    split: bool


def _has_unescaped_percent(text: str) -> bool:
    for idx, ch in enumerate(text):
        if ch != "%":
            continue
        backslashes = 0
        scan = idx - 1
        while scan >= 0 and text[scan] == "\\":
            backslashes += 1
            scan -= 1
        if backslashes % 2 == 0:
            return True
    return False


def is_position_commented(text: str, pos: int) -> bool:
    line_start = text.rfind("\n", 0, pos) + 1
    prefix = text[line_start:pos]
    return _has_unescaped_percent(prefix)


def find_first_proof_marker(text: str) -> int | None:
    first_pos: int | None = None
    for marker in PROOF_MARKERS:
        for match in marker.finditer(text):
            pos = match.start()
            if is_position_commented(text, pos):
                continue
            if first_pos is None or pos < first_pos:
                first_pos = pos
    return first_pos


def find_statements_files(data_dir: Path, paper_id: str | None = None) -> list[Path]:
    if paper_id:
        path = data_dir / paper_id / "statements.json"
        return [path] if path.exists() else []
    return sorted(path for path in data_dir.rglob("statements.json") if path.is_file())


def split_statement_and_proof(text: str) -> SplitResult:
    cut = find_first_proof_marker(text)
    if cut is None:
        return SplitResult(statement=text, proof=None, split=False)

    statement = text[:cut].strip()
    proof = text[cut:].strip()
    if not statement or not proof:
        return SplitResult(statement=text, proof=None, split=False)
    return SplitResult(statement=statement, proof=proof, split=True)


def migrate_file(path: Path, rewrite_content: bool, ensure_statement: bool) -> tuple[int, int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    statements = payload.get("statements", [])
    if not isinstance(statements, list):
        return 0, 0

    split_count = 0
    updated_count = 0
    for item in statements:
        if not isinstance(item, dict):
            continue

        # Prefer existing statement field if present, otherwise use legacy content.
        source = item.get("statement")
        if not isinstance(source, str) or not source.strip():
            source = item.get("content")
        if not isinstance(source, str):
            continue

        split_result = split_statement_and_proof(source)
        if not split_result.split and not ensure_statement:
            continue
        if split_result.split:
            split_count += 1

        previous_statement = item.get("statement")
        previous_proof = item.get("proof")
        previous_content = item.get("content")
        item["statement"] = split_result.statement
        item["proof"] = split_result.proof
        if rewrite_content:
            item["content"] = split_result.statement

        if (
            previous_statement != item.get("statement")
            or previous_proof != item.get("proof")
            or (rewrite_content and previous_content != item.get("content"))
        ):
            updated_count += 1

    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return split_count, updated_count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Migrate gold statements.json to use separate statement/proof fields."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/1-100"))
    parser.add_argument("--paper-id", help="Optional paper id under data-dir to migrate.")
    parser.add_argument(
        "--rewrite-content",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="When enabled, replace legacy content with statement-only text.",
    )
    parser.add_argument(
        "--dry-run",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Preview changes without writing files.",
    )
    parser.add_argument(
        "--ensure-statement",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Also populate statement/proof fields for entries without a detected proof split.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not args.data_dir.exists():
        print(f"Error: data directory not found: {args.data_dir}")
        return 1

    files = find_statements_files(args.data_dir, args.paper_id)
    if not files:
        target = args.paper_id if args.paper_id else str(args.data_dir)
        print(f"Error: no statements.json files found for target: {target}")
        return 1

    total_split = 0
    total_updated = 0
    for file_path in files:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
        statements = payload.get("statements", [])
        split_count = 0
        updated_count = 0
        for item in statements if isinstance(statements, list) else []:
            if not isinstance(item, dict):
                continue
            source = item.get("statement")
            if not isinstance(source, str) or not source.strip():
                source = item.get("content")
            if not isinstance(source, str):
                continue

            split_result = split_statement_and_proof(source)
            if not split_result.split and not args.ensure_statement:
                continue

            if split_result.split:
                split_count += 1

            content_would_change = args.rewrite_content and item.get("content") != split_result.statement
            if (
                item.get("statement") != split_result.statement
                or item.get("proof") != split_result.proof
                or content_would_change
            ):
                updated_count += 1

        total_split += split_count
        total_updated += updated_count

        if not args.dry_run:
            migrate_file(
                file_path,
                rewrite_content=args.rewrite_content,
                ensure_statement=args.ensure_statement,
            )

    mode = "dry-run" if args.dry_run else "write"
    print(
        f"{mode}: files={len(files)} statements_updated={total_updated} "
        f"statements_split_with_proof={total_split} rewrite_content={args.rewrite_content} "
        f"ensure_statement={args.ensure_statement}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
