#!/usr/bin/env python3
"""Audit and conservatively repair numeric theorem/example reference targets.

The policy checked here is deliberately narrow: references like ``Theorem 2.1``
should target the local statement with that numeric label when exactly one such
statement exists, and should otherwise keep a null target. Reference-target
repairs are scoped to tracked numeric statement types; optional system-number
canonicalization applies to any numeric author label.
"""

from __future__ import annotations

import argparse
import copy
import json
from collections import Counter, defaultdict
from pathlib import Path
import re
from typing import Any

from ..llm_artifacts.discovery import iter_llm_part_json_files
from doc_processing.llm_io.payloads import parse_response_entries
from ..workspace import DEFAULT_PROCESSED_OUTPUT_ROOT

DEFAULT_TRACKED_TYPES = ("theorem", "example")
NUMERIC_LABEL_RE = re.compile(r"\d+(?:\.\d+)*")


def normalize_optional_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    return normalized or None


def extract_numeric_reference(
    raw: Any, tracked_types: tuple[str, ...] = DEFAULT_TRACKED_TYPES
) -> tuple[str, str] | None:
    """Parse only bare numeric references for the tracked statement types."""

    raw_text = normalize_optional_str(raw)
    if raw_text is None:
        return None
    type_pattern = "|".join(re.escape(item) for item in tracked_types)
    pattern = rf"^\s*({type_pattern})\s+(\d+(?:\.\d+)*)\s*(?:[,.;:]|\))?\s*$"
    match = re.match(pattern, raw_text, re.IGNORECASE)
    if match is None:
        return None
    return match.group(1).lower(), match.group(2)


def iter_model_part_files(input_path: Path, model: str) -> list[Path]:
    files: list[Path] = []
    for path in iter_llm_part_json_files(input_path):
        if path.parent.name != model or path.parent.parent.name != "llm_output":
            continue
        files.append(path)
    return sorted(files)


def _statement_identity_map(
    statements: list[dict[str, Any]], tracked_types: tuple[str, ...]
) -> dict[tuple[str, str], list[int]]:
    """Index numeric author labels and system numbers by local statement type."""

    index: dict[tuple[str, str], list[int]] = defaultdict(list)
    for statement_index, statement in enumerate(statements):
        statement_type = normalize_optional_str(statement.get("type"))
        if statement_type is None:
            continue
        statement_type = statement_type.lower()
        if statement_type not in tracked_types:
            continue
        for field in ("author_label", "system_number"):
            label = normalize_optional_str(statement.get(field))
            if label is None or NUMERIC_LABEL_RE.fullmatch(label) is None:
                continue
            key = (statement_type, label)
            if not index[key] or index[key][-1] != statement_index:
                index[key].append(statement_index)
    return index


def audit_response(
    statements: list[dict[str, Any]],
    tracked_types: tuple[str, ...] = DEFAULT_TRACKED_TYPES,
) -> dict[str, Any]:
    """Check one response against the numeric-target policy without mutating it."""

    counts: Counter[str] = Counter()
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    identity_map = _statement_identity_map(statements, tracked_types)

    for statement in statements:
        author_label = normalize_optional_str(statement.get("author_label"))
        system_number = normalize_optional_str(statement.get("system_number"))
        if author_label is None or NUMERIC_LABEL_RE.fullmatch(author_label) is None:
            continue
        counts["numeric_labeled_statements"] += 1
        if system_number != author_label:
            counts["statement_system_number_mismatch"] += 1

    for statement_index, statement in enumerate(statements):
        references = statement.get("references", [])
        if not isinstance(references, list):
            continue
        for reference_index, reference in enumerate(references):
            if not isinstance(reference, dict):
                continue
            parsed = extract_numeric_reference(reference.get("raw"), tracked_types)
            if parsed is None:
                continue
            kind, label = parsed
            counts["candidate_references"] += 1
            matches = identity_map.get((kind, label), [])
            target = reference.get("target")
            record = {
                "statement_index": statement_index,
                "reference_index": reference_index,
                "raw": reference.get("raw"),
                "target": target,
                "expected_label": label,
            }
            if len(matches) > 1:
                counts["ambiguous_local_matches"] += 1
                if len(examples["ambiguous_local_matches"]) < 10:
                    examples["ambiguous_local_matches"].append(record)
                continue
            if len(matches) == 1:
                counts["resolvable_references"] += 1
                if target == label:
                    counts["resolvable_target_matches_label"] += 1
                else:
                    counts["resolvable_target_mismatch"] += 1
                    if len(examples["resolvable_target_mismatch"]) < 10:
                        examples["resolvable_target_mismatch"].append(record)
                    if target is None:
                        counts["fixable_resolvable_target_null"] += 1
                    else:
                        counts["fixable_resolvable_target_noncanonical"] += 1
                continue
            counts["unresolvable_references"] += 1
            if target is None:
                counts["unresolvable_target_null"] += 1
            else:
                counts["unresolvable_target_nonnull"] += 1
                counts["fixable_unresolvable_target_nonnull"] += 1
                if len(examples["unresolvable_target_nonnull"]) < 10:
                    examples["unresolvable_target_nonnull"].append(record)

    counts["overall_obeyed"] = (
        counts["resolvable_target_matches_label"] + counts["unresolvable_target_null"]
    )
    return {"counts": dict(counts), "examples": dict(examples)}


def repair_response(
    statements: list[dict[str, Any]],
    *,
    tracked_types: tuple[str, ...] = DEFAULT_TRACKED_TYPES,
    canonicalize_labeled_system_numbers: bool = False,
    rewrite_resolvable_targets: bool = False,
    null_unresolvable_targets: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Return a repaired copy with only explicitly enabled numeric fixes."""

    repaired = copy.deepcopy(statements)
    counts: Counter[str] = Counter()

    if canonicalize_labeled_system_numbers:
        for statement in repaired:
            author_label = normalize_optional_str(statement.get("author_label"))
            if author_label is None or NUMERIC_LABEL_RE.fullmatch(author_label) is None:
                continue
            system_number = normalize_optional_str(statement.get("system_number"))
            if system_number == author_label:
                continue
            statement["system_number"] = author_label
            counts["system_number_rewrites"] += 1

    identity_map = _statement_identity_map(repaired, tracked_types)
    for statement in repaired:
        references = statement.get("references", [])
        if not isinstance(references, list):
            continue
        for reference in references:
            if not isinstance(reference, dict):
                continue
            parsed = extract_numeric_reference(reference.get("raw"), tracked_types)
            if parsed is None:
                continue
            kind, label = parsed
            matches = identity_map.get((kind, label), [])
            if len(matches) == 1 and rewrite_resolvable_targets:
                desired_target = (
                    normalize_optional_str(repaired[matches[0]].get("system_number"))
                    or label
                )
                if reference.get("target") != desired_target:
                    reference["target"] = desired_target
                    counts["reference_target_rewrites"] += 1
                continue
            if (
                len(matches) == 0
                and null_unresolvable_targets
                and reference.get("target") is not None
            ):
                reference["target"] = None
                counts["reference_target_nullings"] += 1

    return repaired, dict(counts)


def analyze_path(
    input_path: Path,
    *,
    model: str,
    tracked_types: tuple[str, ...],
    sample_limit: int,
) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    sampled_examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    file_counts: dict[str, int] = {}
    files = iter_model_part_files(input_path, model)

    for path in files:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            counts["file_read_error"] += 1
            continue
        try:
            statements = parse_response_entries(payload)
        except ValueError as exc:
            counts["invalid_payload_schema"] += 1
            if len(sampled_examples["invalid_payload_schema"]) < sample_limit:
                sampled_examples["invalid_payload_schema"].append(
                    {"path": str(path), "error": str(exc)}
                )
            continue
        counts["files_seen"] += 1
        file_audit = audit_response(statements, tracked_types)
        file_count_map = file_audit["counts"]
        for key, value in file_count_map.items():
            counts[key] += int(value)
        bad_count = (
            int(file_count_map.get("statement_system_number_mismatch", 0))
            + int(file_count_map.get("resolvable_target_mismatch", 0))
            + int(file_count_map.get("unresolvable_target_nonnull", 0))
        )
        if bad_count:
            file_counts[str(path)] = bad_count
        for category, examples in file_audit["examples"].items():
            remaining = max(0, sample_limit - len(sampled_examples[category]))
            if remaining <= 0:
                continue
            for example in examples[:remaining]:
                sampled_examples[category].append({"path": str(path), **example})

    candidate_references = counts["candidate_references"]
    counts["overall_not_obeyed"] = candidate_references - counts["overall_obeyed"]
    counts["overall_obeyed_rate_pct"] = (
        round((counts["overall_obeyed"] / candidate_references) * 100, 2)
        if candidate_references
        else 0.0
    )
    counts["resolvable_obeyed_rate_pct"] = (
        round(
            (
                counts["resolvable_target_matches_label"]
                / counts["resolvable_references"]
            )
            * 100,
            2,
        )
        if counts["resolvable_references"]
        else 0.0
    )
    counts["unresolvable_obeyed_rate_pct"] = (
        round(
            (counts["unresolvable_target_null"] / counts["unresolvable_references"])
            * 100,
            2,
        )
        if counts["unresolvable_references"]
        else 0.0
    )

    return {
        "input_path": str(input_path),
        "model": model,
        "tracked_types": list(tracked_types),
        "counts": dict(counts),
        "examples": dict(sampled_examples),
        "top_bad_files": sorted(
            file_counts.items(), key=lambda item: (-item[1], item[0])
        )[:sample_limit],
    }


def repair_path(
    input_path: Path,
    *,
    model: str,
    tracked_types: tuple[str, ...],
    canonicalize_labeled_system_numbers: bool,
    rewrite_resolvable_targets: bool,
    null_unresolvable_targets: bool,
    in_place: bool,
    output_dir: Path | None,
) -> dict[str, int]:
    """Apply enabled repairs to matching model part files and optionally write them."""

    counts: Counter[str] = Counter()
    files = iter_model_part_files(input_path, model)

    for path in files:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            counts["file_read_error"] += 1
            continue
        try:
            statements = parse_response_entries(payload)
        except ValueError:
            counts["invalid_payload_schema"] += 1
            continue
        repaired_statements, repair_counts = repair_response(
            statements,
            tracked_types=tracked_types,
            canonicalize_labeled_system_numbers=canonicalize_labeled_system_numbers,
            rewrite_resolvable_targets=rewrite_resolvable_targets,
            null_unresolvable_targets=null_unresolvable_targets,
        )
        if not repair_counts:
            continue
        counts["files_with_repairs"] += 1
        for key, value in repair_counts.items():
            counts[key] += int(value)
        if in_place or output_dir is not None:
            payload["response"] = repaired_statements
            destination = path
            if output_dir is not None:
                if input_path.is_dir():
                    destination = output_dir / path.relative_to(input_path)
                else:
                    destination = output_dir / path.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            counts["files_written"] += 1

    return dict(counts)


def render_text(report: dict[str, Any]) -> str:
    counts = report["counts"]
    lines = [
        "Numeric Reference Target Audit",
        f"input_path: {report['input_path']}",
        f"model: {report['model']}",
        f"tracked_types: {', '.join(report['tracked_types'])}",
        f"files_seen: {counts.get('files_seen', 0)}",
        f"invalid_payload_schema: {counts.get('invalid_payload_schema', 0)}",
        f"candidate_references: {counts.get('candidate_references', 0)}",
        f"overall_obeyed: {counts.get('overall_obeyed', 0)}",
        f"overall_not_obeyed: {counts.get('overall_not_obeyed', 0)}",
        f"overall_obeyed_rate_pct: {counts.get('overall_obeyed_rate_pct', 0.0)}",
        f"resolvable_references: {counts.get('resolvable_references', 0)}",
        f"resolvable_target_matches_label: {counts.get('resolvable_target_matches_label', 0)}",
        f"resolvable_target_mismatch: {counts.get('resolvable_target_mismatch', 0)}",
        f"resolvable_obeyed_rate_pct: {counts.get('resolvable_obeyed_rate_pct', 0.0)}",
        f"unresolvable_references: {counts.get('unresolvable_references', 0)}",
        f"unresolvable_target_null: {counts.get('unresolvable_target_null', 0)}",
        f"unresolvable_target_nonnull: {counts.get('unresolvable_target_nonnull', 0)}",
        f"unresolvable_obeyed_rate_pct: {counts.get('unresolvable_obeyed_rate_pct', 0.0)}",
        f"numeric_labeled_statements: {counts.get('numeric_labeled_statements', 0)}",
        f"statement_system_number_mismatch: {counts.get('statement_system_number_mismatch', 0)}",
        f"fixable_resolvable_target_null: {counts.get('fixable_resolvable_target_null', 0)}",
        f"fixable_resolvable_target_noncanonical: {counts.get('fixable_resolvable_target_noncanonical', 0)}",
        f"fixable_unresolvable_target_nonnull: {counts.get('fixable_unresolvable_target_nonnull', 0)}",
    ]
    if report["top_bad_files"]:
        lines.append("top_bad_files:")
        for path, bad_count in report["top_bad_files"]:
            lines.append(f"  {bad_count}  {path}")
    invalid_payload_examples = report.get("examples", {}).get("invalid_payload_schema")
    if invalid_payload_examples:
        lines.append("invalid_payload_schema_examples:")
        for example in invalid_payload_examples:
            lines.append(f"  {example.get('path')}: {example.get('error')}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit numeric theorem/example target fields in GLM part JSON files"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_PROCESSED_OUTPUT_ROOT,
        help="Root input path or single file",
    )
    parser.add_argument(
        "--model", default="GLM-5", help="Model directory under llm_output"
    )
    parser.add_argument(
        "--types",
        nargs="+",
        default=list(DEFAULT_TRACKED_TYPES),
        help="Reference types to audit, for example: theorem example",
    )
    parser.add_argument(
        "--format", choices=("text", "json"), default="text", help="Audit report format"
    )
    parser.add_argument("--output", type=Path, help="Optional report output path")
    parser.add_argument(
        "--sample-limit",
        type=int,
        default=10,
        help="How many examples to keep per category",
    )
    parser.add_argument(
        "--canonicalize-labeled-system-numbers",
        action="store_true",
        help="When repairing, rewrite numeric labeled statements so system_number equals author_label.",
    )
    parser.add_argument(
        "--rewrite-resolvable-targets",
        action="store_true",
        help="When repairing, rewrite targets for locally resolvable numeric references.",
    )
    parser.add_argument(
        "--null-unresolvable-targets",
        action="store_true",
        help="When repairing, clear non-null targets when no local matching statement exists.",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Write repaired payloads back to the input files.",
    )
    parser.add_argument(
        "--repair-output-dir",
        type=Path,
        help="Write repaired payloads to a mirrored directory tree instead of changing the originals.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not args.input.exists():
        print(f"Error: input path not found: {args.input}")
        return 1

    tracked_types = tuple(item.lower() for item in args.types)
    report = analyze_path(
        args.input,
        model=args.model,
        tracked_types=tracked_types,
        sample_limit=max(1, args.sample_limit),
    )

    rendered = (
        json.dumps(report, indent=2, ensure_ascii=False)
        if args.format == "json"
        else render_text(report)
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        print(f"Wrote report: {args.output}")
    else:
        print(rendered)

    if args.in_place or args.repair_output_dir is not None:
        if not (
            args.canonicalize_labeled_system_numbers
            or args.rewrite_resolvable_targets
            or args.null_unresolvable_targets
        ):
            print("Error: enable at least one repair action before writing.")
            return 1
        repair_counts = repair_path(
            args.input,
            model=args.model,
            tracked_types=tracked_types,
            canonicalize_labeled_system_numbers=args.canonicalize_labeled_system_numbers,
            rewrite_resolvable_targets=args.rewrite_resolvable_targets,
            null_unresolvable_targets=args.null_unresolvable_targets,
            in_place=args.in_place,
            output_dir=args.repair_output_dir,
        )
        print(
            json.dumps({"repair_counts": repair_counts}, indent=2, ensure_ascii=False)
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
