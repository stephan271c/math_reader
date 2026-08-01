#!/usr/bin/env python3
"""Build a review queue for gold-vs-LLM reference disagreements."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..workspace import (
    DEFAULT_DATA_ROOT,
    DEFAULT_PROCESSED_OUTPUT_ROOT,
    DEFAULT_REPORTS_ROOT,
)

from .statement_verifier.io import find_statements_file, load_gold_paper
from .statement_verifier.reference_analysis import (
    _gold_reference_payload,
    _normalize_kind,
    _predicted_reference_payload,
)
from .review_sweep_contracts import append_missing_review_labels

REVIEW_LABELS = (
    "gold_correct_llm_missing",
    "gold_correct_llm_extra",
    "gold_correct_llm_wrong_link",
    "llm_correct_gold_missing",
    "llm_correct_gold_link_missing",
    "both_correct_equivalent_surface",
    "bad_gold_reference",
    "bad_llm_reference",
    "statement_match_error",
    "uncertain",
)

QUEUE_FIELDS = (
    "case_id",
    "paper_id",
    "bucket",
    "gold_statement_index",
    "gold_statement_type",
    "gold_statement_label",
    "statement_match_result",
    "candidate_global_index",
    "candidate_part_file",
    "candidate_index_in_part",
    "case_kind",
    "reference_kind",
    "gold_signature",
    "predicted_signature",
    "gold_link_signature",
    "predicted_link_signature",
    "gold_reference_raw",
    "predicted_reference_raw",
    "gold_statement_excerpt",
    "candidate_statement_excerpt",
    "diagnostic_reason",
    "label",
    "reviewer",
    "notes",
    "updated_at_utc",
)

DEFAULT_TRAIN_BUCKETS = ("1-100", "101-200", "201-300")
DEFAULT_EVAL_BUCKET = "301-400"
DEFAULT_EVAL_LIMIT = 50


def default_run_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"reference_gold_verifier_{timestamp}"


def discover_reports(
    processed_root: Path, *, model: str, report_name: str
) -> list[Path]:
    return sorted(
        path
        for path in processed_root.rglob(report_name)
        if path.is_file()
        and path.parent.name == model
        and path.parent.parent.name == "llm_output"
    )


def discover_gold_paper_ids(
    data_root: Path, *, buckets: tuple[str, ...], limit: int | None = None
) -> list[str]:
    paper_ids: list[str] = []
    for bucket in buckets:
        bucket_root = data_root / bucket
        if not bucket_root.exists():
            continue
        paper_ids.extend(
            sorted(path.parent.name for path in bucket_root.glob("*/statements.json"))
        )
    paper_ids = sorted(paper_ids)
    return paper_ids[:limit] if limit is not None else paper_ids


def _report_paper_id(path: Path) -> str | None:
    try:
        payload = _load_json(path)
    except (OSError, json.JSONDecodeError):
        return None
    paper_id = payload.get("paper_id")
    return paper_id if isinstance(paper_id, str) and paper_id else None


def select_report_paths_for_papers(
    report_paths: list[Path], paper_ids: list[str]
) -> list[Path]:
    selected = set(paper_ids)
    rows: list[Path] = []
    for path in report_paths:
        paper_id = _report_paper_id(path)
        if paper_id in selected:
            rows.append(path)
    return sorted(rows)


def select_split_report_paths(
    *,
    data_root: Path,
    processed_root: Path,
    model: str,
    report_name: str,
    split: str,
    train_buckets: tuple[str, ...] = DEFAULT_TRAIN_BUCKETS,
    eval_bucket: str = DEFAULT_EVAL_BUCKET,
    eval_limit: int = DEFAULT_EVAL_LIMIT,
) -> tuple[list[Path], list[str]]:
    if split == "train":
        buckets = train_buckets
        paper_limit = None
    elif split == "eval":
        buckets = (eval_bucket,)
        paper_limit = eval_limit
    elif split == "full":
        report_paths = discover_reports(
            processed_root, model=model, report_name=report_name
        )
        return report_paths, []
    else:
        raise ValueError(f"Unsupported split: {split}")

    paper_ids = discover_gold_paper_ids(data_root, buckets=buckets, limit=paper_limit)
    report_paths: list[Path] = []
    for bucket in buckets:
        bucket_root = processed_root / bucket
        if bucket_root.exists():
            report_paths.extend(
                discover_reports(bucket_root, model=model, report_name=report_name)
            )
    return select_report_paths_for_papers(report_paths, paper_ids), paper_ids


def clip_text(value: Any, size: int = 260) -> str:
    compact = " ".join(str(value or "").split())
    return compact if len(compact) <= size else compact[: size - 3] + "..."


def signature_to_id(signature: dict[str, Any]) -> str:
    category = str(signature.get("category") or "")
    key = str(signature.get("key") or "")
    kind = str(signature.get("kind") or "")
    if category in {"target_statement", "target_equation"}:
        return f"{category}|{key}"
    return f"{category}|{kind}|{key}"


def build_case_id(
    *,
    paper_id: str,
    gold_statement_index: int,
    candidate_global_index: Any,
    case_kind: str,
    signature: str,
    occurrence: int,
) -> str:
    raw = (
        "reference_gold|"
        f"{paper_id}|{gold_statement_index}|{candidate_global_index}|"
        f"{case_kind}|{signature}|{occurrence}"
    )
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _matched_candidate(match: dict[str, Any]) -> dict[str, Any] | None:
    candidate = match.get("best_same_type_candidate")
    return candidate if isinstance(candidate, dict) else None


def _candidate_key(candidate: dict[str, Any]) -> tuple[str, int] | None:
    part_file = candidate.get("part_file")
    index_in_part = candidate.get("index_in_part")
    if isinstance(part_file, str) and isinstance(index_in_part, int):
        return (part_file, index_in_part)
    return None


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolved_statement_maps(
    resolved_path: Path, matches: list[dict[str, Any]]
) -> tuple[
    dict[int, dict[str, Any]],
    dict[int, int],
    dict[int, int],
]:
    payload = _load_json(resolved_path)
    statements = payload.get("statements") or []

    tuple_to_candidate_global: dict[tuple[str, int], int] = {}
    llm_candidate_to_gold_target: dict[int, int] = {}
    for match in matches:
        if match.get("result") not in {"matched", "covered"}:
            continue
        candidate = _matched_candidate(match)
        if candidate is None:
            continue
        key = _candidate_key(candidate)
        candidate_global = candidate.get("global_index")
        gold_index = match.get("gold_index")
        if key is None or not isinstance(candidate_global, int):
            continue
        if not isinstance(gold_index, int):
            continue
        tuple_to_candidate_global[key] = candidate_global
        llm_candidate_to_gold_target[candidate_global] = gold_index - 1

    candidate_global_to_statement: dict[int, dict[str, Any]] = {}
    resolved_index_to_candidate_global: dict[int, int] = {}
    for statement in statements:
        if not isinstance(statement, dict):
            continue
        part_file = statement.get("part_file")
        part_index = statement.get("part_statement_index")
        if not isinstance(part_file, str) or not isinstance(part_index, int):
            continue
        candidate_global = tuple_to_candidate_global.get((part_file, part_index))
        if candidate_global is not None:
            candidate_global_to_statement[candidate_global] = statement
        resolved_index = statement.get("index")
        if isinstance(resolved_index, int) and candidate_global is not None:
            resolved_index_to_candidate_global[resolved_index] = candidate_global

    return (
        candidate_global_to_statement,
        resolved_index_to_candidate_global,
        llm_candidate_to_gold_target,
    )


def _count_signature_dicts(items: list[dict[str, Any]] | None) -> Counter[str]:
    counter: Counter[str] = Counter()
    for item in items or []:
        if not isinstance(item, dict):
            continue
        signature = item.get("signature")
        count = item.get("count", 1)
        if not isinstance(signature, dict):
            continue
        counter[signature_to_id(signature)] += int(count or 0)
    return counter


def _gold_reference_details(gold_paper: Any, gold_statement: Any) -> dict[str, Any]:
    mention_raw: dict[str, list[tuple[str, str]]] = {}
    link_raw: dict[str, list[tuple[str, str]]] = {}
    unavailable: list[tuple[str, str, str]] = []

    for ref in gold_statement.references:
        payload = _gold_reference_payload(gold_paper, ref)
        raw = clip_text(ref.get("raw"), size=220)
        kind = _normalize_kind(ref.get("kind"))
        for signature in payload.mention_signatures:
            mention_raw.setdefault(signature.signature_id(), []).append((raw, kind))
        for link_signature, link_kind in payload.link_entries:
            link_raw.setdefault(link_signature, []).append((raw, link_kind))
        for _ in range(payload.mention_unavailable):
            unavailable.append(("unavailable_gold_signature", raw, kind))
        for _ in range(payload.link_unavailable):
            unavailable.append(("unavailable_gold_signature", raw, kind))

    return {
        "mention_raw": mention_raw,
        "link_raw": link_raw,
        "unavailable": unavailable,
    }


def _predicted_reference_details(
    resolved_statement: dict[str, Any] | None,
    *,
    resolved_index_to_candidate_global: dict[int, int],
    llm_candidate_to_gold_target: dict[int, int],
) -> dict[str, Any]:
    mention_raw: dict[str, list[tuple[str, str]]] = {}
    link_raw: dict[str, list[tuple[str, str]]] = {}
    if resolved_statement is None:
        return {"mention_raw": mention_raw, "link_raw": link_raw}

    refs = resolved_statement.get("references")
    if not isinstance(refs, list):
        return {"mention_raw": mention_raw, "link_raw": link_raw}

    for ref in refs:
        if not isinstance(ref, dict):
            continue
        mention_signatures, link_entries = _predicted_reference_payload(
            ref,
            resolved_index_to_candidate_global,
            llm_candidate_to_gold_target,
        )
        raw = clip_text(ref.get("raw"), size=220)
        kind = _normalize_kind(ref.get("kind"))
        for signature in mention_signatures:
            mention_raw.setdefault(signature.signature_id(), []).append((raw, kind))
        for link_signature, link_kind in link_entries:
            link_raw.setdefault(link_signature, []).append((raw, link_kind))

    return {"mention_raw": mention_raw, "link_raw": link_raw}


def _base_row(
    *,
    paper_id: str,
    bucket: str,
    match: dict[str, Any],
    gold_statement: Any,
) -> dict[str, Any]:
    candidate = _matched_candidate(match) or {}
    return {
        "paper_id": paper_id,
        "bucket": bucket,
        "gold_statement_index": match.get("gold_index", ""),
        "gold_statement_type": match.get("gold_type") or gold_statement.statement_type,
        "gold_statement_label": match.get("gold_label") or gold_statement.label or "",
        "statement_match_result": match.get("result", ""),
        "candidate_global_index": candidate.get("global_index", ""),
        "candidate_part_file": candidate.get("part_file", ""),
        "candidate_index_in_part": candidate.get("index_in_part", ""),
        "gold_statement_excerpt": clip_text(
            match.get("gold_excerpt") or gold_statement.content_raw
        ),
        "candidate_statement_excerpt": clip_text(candidate.get("excerpt")),
        "label": "",
        "reviewer": "",
        "notes": "",
        "updated_at_utc": "",
    }


def _pop_detail(
    details: dict[str, list[tuple[str, str]]], signature: str
) -> tuple[str, str]:
    values = details.get(signature) or []
    if values:
        return values.pop(0)
    return "", ""


def _make_row(
    *,
    base: dict[str, Any],
    paper_id: str,
    case_kind: str,
    diagnostic_reason: str,
    occurrence: int,
    reference_kind: str = "",
    gold_signature: str = "",
    predicted_signature: str = "",
    gold_link_signature: str = "",
    predicted_link_signature: str = "",
    gold_reference_raw: str = "",
    predicted_reference_raw: str = "",
) -> dict[str, Any]:
    signature = (
        gold_signature
        or predicted_signature
        or gold_link_signature
        or predicted_link_signature
        or diagnostic_reason
    )
    row = dict(base)
    row.update(
        {
            "case_id": build_case_id(
                paper_id=paper_id,
                gold_statement_index=int(base["gold_statement_index"] or 0),
                candidate_global_index=base["candidate_global_index"],
                case_kind=case_kind,
                signature=signature,
                occurrence=occurrence,
            ),
            "case_kind": case_kind,
            "reference_kind": reference_kind,
            "gold_signature": gold_signature,
            "predicted_signature": predicted_signature,
            "gold_link_signature": gold_link_signature,
            "predicted_link_signature": predicted_link_signature,
            "gold_reference_raw": gold_reference_raw,
            "predicted_reference_raw": predicted_reference_raw,
            "diagnostic_reason": diagnostic_reason,
        }
    )
    return {field: row.get(field, "") for field in QUEUE_FIELDS}


def _rows_from_count(
    *,
    base: dict[str, Any],
    paper_id: str,
    counter: Counter[str],
    case_kind: str,
    details: dict[str, list[tuple[str, str]]],
    diagnostic_reason: str,
    signature_field: str,
    raw_field: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for signature in sorted(counter):
        for ordinal in range(1, counter[signature] + 1):
            raw, kind = _pop_detail(details, signature)
            kwargs = {
                "base": base,
                "paper_id": paper_id,
                "case_kind": case_kind,
                "diagnostic_reason": diagnostic_reason,
                "occurrence": ordinal,
                "reference_kind": kind,
                signature_field: signature,
                raw_field: raw,
            }
            rows.append(_make_row(**kwargs))
    return rows


def build_queue_rows(
    *,
    data_root: Path,
    report_paths: list[Path],
    resolved_report_name: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for report_path in report_paths:
        report = _load_json(report_path)
        reference_analysis = report.get("reference_analysis")
        if not isinstance(reference_analysis, dict):
            continue
        if reference_analysis.get("status") != "ok":
            continue

        paper_id = str(report.get("paper_id") or report_path.parents[3].name)
        statements_path = find_statements_file(paper_id, data_root)
        if statements_path is None:
            continue
        bucket = statements_path.parent.parent.name
        gold_paper = load_gold_paper(statements_path)

        matches = report.get("matches") or []
        if not isinstance(matches, list):
            continue

        resolved_path = report_path.parent / resolved_report_name
        try:
            (
                candidate_global_to_statement,
                resolved_index_to_candidate_global,
                llm_candidate_to_gold_target,
            ) = (
                _resolved_statement_maps(resolved_path, matches)
                if resolved_path.exists()
                else ({}, {}, {})
            )
        except (
            OSError,
            UnicodeDecodeError,
            json.JSONDecodeError,
            AttributeError,
            TypeError,
        ):
            # The resolved artifact is optional enrichment. A stale or malformed
            # copy must not discard disagreements persisted by the verifier.
            candidate_global_to_statement = {}
            resolved_index_to_candidate_global = {}
            llm_candidate_to_gold_target = {}

        for match in matches:
            if not isinstance(match, dict):
                continue
            gold_index = match.get("gold_index")
            if not isinstance(gold_index, int):
                continue
            if gold_index < 1 or gold_index > len(gold_paper.statements):
                continue

            gold_statement = gold_paper.statements[gold_index - 1]

            base = _base_row(
                paper_id=paper_id,
                bucket=bucket,
                match=match,
                gold_statement=gold_statement,
            )
            candidate = _matched_candidate(match)
            candidate_global = candidate.get("global_index") if candidate else None
            resolved_statement = (
                candidate_global_to_statement.get(candidate_global)
                if isinstance(candidate_global, int)
                else None
            )

            if match.get("result") not in {"matched", "covered"}:
                # An unmatched source statement is actionable for this reference
                # queue only when it carried a gold reference. Matched/covered
                # statements continue below even with an empty gold list because
                # any predicted references are reviewable extras.
                if gold_statement.references:
                    rows.append(
                        _make_row(
                            base=base,
                            paper_id=paper_id,
                            case_kind="statement_unmatched",
                            diagnostic_reason=str(
                                match.get("reason") or "source_statement_unmatched"
                            ),
                            occurrence=1,
                        )
                    )
                continue

            diff = match.get("reference_comparison") or {}
            if not isinstance(diff, dict):
                continue

            gold_details = _gold_reference_details(gold_paper, gold_statement)
            predicted_details = _predicted_reference_details(
                resolved_statement,
                resolved_index_to_candidate_global=resolved_index_to_candidate_global,
                llm_candidate_to_gold_target=llm_candidate_to_gold_target,
            )

            missing_counter = _count_signature_dicts(diff.get("missing_signatures"))
            persisted_extra_signatures = diff.get("extra_signatures")
            if isinstance(persisted_extra_signatures, list):
                # The verifier report is the count authority, including when it
                # deliberately persisted an empty diagnostic.
                extra_counter = _count_signature_dicts(persisted_extra_signatures)
            else:
                # Compatibility for legacy reports that omitted the diagnostic
                # and current reports that persisted null when diagnostics were
                # disabled. Resolved details may reconstruct counts here, but
                # never override a persisted list above.
                predicted_counter = Counter(
                    {
                        signature: len(values)
                        for signature, values in predicted_details[
                            "mention_raw"
                        ].items()
                    }
                )
                gold_counter = Counter(
                    {
                        signature: len(values)
                        for signature, values in gold_details["mention_raw"].items()
                    }
                )
                extra_counter = predicted_counter - gold_counter

            rows.extend(
                _rows_from_count(
                    base=base,
                    paper_id=paper_id,
                    counter=missing_counter,
                    case_kind="missing_mention",
                    details=gold_details["mention_raw"],
                    diagnostic_reason=str(diff.get("reason") or "missing_signature"),
                    signature_field="gold_signature",
                    raw_field="gold_reference_raw",
                )
            )
            rows.extend(
                _rows_from_count(
                    base=base,
                    paper_id=paper_id,
                    counter=extra_counter,
                    case_kind="extra_mention",
                    details=predicted_details["mention_raw"],
                    diagnostic_reason=str(diff.get("reason") or "extra_signature"),
                    signature_field="predicted_signature",
                    raw_field="predicted_reference_raw",
                )
            )

            gold_link_counter = Counter(
                {
                    signature: len(values)
                    for signature, values in gold_details["link_raw"].items()
                }
            )
            pred_link_counter = Counter(
                {
                    signature: len(values)
                    for signature, values in predicted_details["link_raw"].items()
                }
            )
            missing_link_counter = gold_link_counter - pred_link_counter
            extra_link_counter = pred_link_counter - gold_link_counter

            rows.extend(
                _rows_from_count(
                    base=base,
                    paper_id=paper_id,
                    counter=missing_link_counter,
                    case_kind="missing_link",
                    details=gold_details["link_raw"],
                    diagnostic_reason=str(diff.get("reason") or "missing_link"),
                    signature_field="gold_link_signature",
                    raw_field="gold_reference_raw",
                )
            )
            rows.extend(
                _rows_from_count(
                    base=base,
                    paper_id=paper_id,
                    counter=extra_link_counter,
                    case_kind="extra_link",
                    details=predicted_details["link_raw"],
                    diagnostic_reason=str(diff.get("reason") or "extra_link"),
                    signature_field="predicted_link_signature",
                    raw_field="predicted_reference_raw",
                )
            )

            for occurrence, (_, raw, kind) in enumerate(
                gold_details["unavailable"], start=1
            ):
                rows.append(
                    _make_row(
                        base=base,
                        paper_id=paper_id,
                        case_kind="unavailable_gold_signature",
                        diagnostic_reason="gold_reference_signature_unavailable",
                        occurrence=occurrence,
                        reference_kind=kind,
                        gold_reference_raw=raw,
                    )
                )

    return rows


def write_queue_outputs(
    rows: list[dict[str, Any]], output_dir: Path, *, split: str = "train"
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / f"{split}_review_queue.csv").open(
        "w", newline="", encoding="utf-8"
    ) as fh:
        writer = csv.DictWriter(fh, fieldnames=QUEUE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    append_missing_review_labels(
        output_dir / f"{split}_review_labels.csv",
        fieldnames=list(QUEUE_FIELDS),
        review_rows=rows,
        make_stub=lambda row: {
            **row,
            "label": "",
            "reviewer": "",
            "notes": "",
            "updated_at_utc": "",
        },
    )


def build_parser() -> argparse.ArgumentParser:
    labels = ", ".join(REVIEW_LABELS)
    parser = argparse.ArgumentParser(
        description=(
            f"Build a gold-vs-LLM reference review queue. Approved labels: {labels}"
        )
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Root data directory containing gold statements.json files",
    )
    parser.add_argument(
        "--processed-root",
        type=Path,
        default=DEFAULT_PROCESSED_OUTPUT_ROOT,
        help="Root processed_output directory",
    )
    parser.add_argument(
        "--model", default="GLM-5", help="Model directory under llm_output"
    )
    parser.add_argument(
        "--report-name",
        default="verification_report.json",
        help="Verifier report filename inside the model directory",
    )
    parser.add_argument(
        "--resolved-report-name",
        default="resolved_statements.json",
        help="Resolved reference report filename inside the model directory",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_REPORTS_ROOT / "reference_gold_verifier",
        help="Directory where run output directories are written",
    )
    parser.add_argument("--run-id", default=None, help="Output run id")
    parser.add_argument(
        "--split",
        choices=("train", "eval", "full"),
        default="train",
        help=(
            "Dataset split to build. train uses buckets 1-100,101-200,201-300; "
            "eval uses the first 50 sorted gold papers from 301-400; full uses "
            "all discovered reports."
        ),
    )
    parser.add_argument(
        "--train-bucket",
        action="append",
        dest="train_buckets",
        default=None,
        help="Training bucket to include. Repeat to override the default train set.",
    )
    parser.add_argument(
        "--eval-bucket",
        default=DEFAULT_EVAL_BUCKET,
        help="Evaluation bucket used when --split eval",
    )
    parser.add_argument(
        "--eval-limit",
        type=int,
        default=DEFAULT_EVAL_LIMIT,
        help="Number of sorted gold papers to use from --eval-bucket",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not args.data_root.exists():
        print(f"Error: data root not found: {args.data_root}")
        return 1
    if not args.processed_root.exists():
        print(f"Error: processed root not found: {args.processed_root}")
        return 1

    run_id = args.run_id or default_run_id()
    train_buckets = (
        tuple(args.train_buckets)
        if args.train_buckets is not None
        else DEFAULT_TRAIN_BUCKETS
    )
    report_paths, paper_ids = select_split_report_paths(
        data_root=args.data_root,
        processed_root=args.processed_root,
        model=args.model,
        report_name=args.report_name,
        split=args.split,
        train_buckets=train_buckets,
        eval_bucket=args.eval_bucket,
        eval_limit=args.eval_limit,
    )
    rows = build_queue_rows(
        data_root=args.data_root,
        report_paths=report_paths,
        resolved_report_name=args.resolved_report_name,
    )
    output_dir = args.output_root / run_id
    write_queue_outputs(rows, output_dir, split=args.split)
    if paper_ids:
        print(
            f"Selected {len(paper_ids)} gold paper(s), "
            f"{len(report_paths)} report(s) for split={args.split}"
        )
    else:
        print(f"Selected {len(report_paths)} report(s) for split={args.split}")
    print(f"Wrote: {output_dir / f'{args.split}_review_queue.csv'} ({len(rows)} rows)")
    print(f"Wrote: {output_dir / f'{args.split}_review_labels.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
