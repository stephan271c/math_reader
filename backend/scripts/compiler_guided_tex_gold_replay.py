#!/usr/bin/env python3
"""Replay compiler-guided TeX gold into a separate staging tree and report it."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
import json
import os
from pathlib import Path
import tempfile
from typing import Any, cast

from doc_processing.latex_utils.statements.normalization import (
    normalize_statement_text,
)
from doc_processing.research_pipeline.s02_tex_extract.gold_publication import (
    assess_gold_eligibility,
)
from doc_processing.research_pipeline.s02_tex_extract.legacy_serialization import (
    LegacyPayload,
    legacy_payload_from_result,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.io import (
    load_candidates,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.types import (
    GoldStatement,
    canonicalize_type,
    tokenize_norm,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.v2 import (
    prepare_research_rows,
    run_production_baseline,
)
from doc_processing.tex_source import compile_aux, extract_tex_directory


MembershipKey = tuple[str, str]


@dataclass(frozen=True, slots=True)
class PaperReplay:
    paper_id: str
    bucket: str
    previous: LegacyPayload
    candidate: LegacyPayload | None
    report: dict[str, Any]


def _atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise


def _load_legacy(path: Path) -> LegacyPayload:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("statements"), list):
        raise ValueError("gold payload does not contain a statements list")
    return cast(LegacyPayload, payload)


def _membership(payload: LegacyPayload | None) -> Counter[MembershipKey]:
    if payload is None:
        return Counter()
    return Counter(
        (
            str(statement.get("type", "")),
            normalize_statement_text(str(statement.get("statement", ""))),
        )
        for statement in payload["statements"]
    )


def _gold_rows(payload: LegacyPayload) -> list[GoldStatement]:
    rows: list[GoldStatement] = []
    for index, statement in enumerate(payload["statements"], start=1):
        raw = str(statement["statement"])
        normalized = normalize_statement_text(raw)
        raw_type = str(statement.get("type", "") or "")
        rows.append(
            GoldStatement(
                index=index,
                statement_type=canonicalize_type(raw_type),
                content_raw=raw,
                content_norm=normalized,
                tokens=tokenize_norm(normalized),
                norm_len=len(normalized),
                label=statement.get("label"),
                line_number=statement.get("line_number"),
                raw_statement_type=raw_type,
            )
        )
    return rows


def _replay_paper(
    gold_path: Path,
    *,
    timeout_seconds: float,
) -> PaperReplay:
    paper_dir = gold_path.parent
    paper_id = paper_dir.name
    bucket = paper_dir.parent.name
    previous = _load_legacy(gold_path)
    source_root = paper_dir / f"{paper_id}_source"
    if not source_root.is_dir():
        return PaperReplay(
            paper_id,
            bucket,
            previous,
            None,
            {
                "paper_id": paper_id,
                "bucket": bucket,
                "classification": "invalid",
                "error": "source_directory_missing",
                "old_statement_count": len(previous["statements"]),
                "new_statement_count": 0,
            },
        )

    try:
        result = extract_tex_directory(
            source_root,
            aux_compiler=partial(compile_aux, timeout_seconds=timeout_seconds),
        )
        candidate = (
            legacy_payload_from_result(result, paper_id=paper_id)
            if result.status in {"available", "partial"}
            else None
        )
        eligibility = assess_gold_eligibility(result)
    except Exception as exc:  # noqa: BLE001
        return PaperReplay(
            paper_id,
            bucket,
            previous,
            None,
            {
                "paper_id": paper_id,
                "bucket": bucket,
                "classification": "invalid",
                "error": exc.__class__.__name__,
                "old_statement_count": len(previous["statements"]),
                "new_statement_count": 0,
            },
        )

    old_membership = _membership(previous)
    new_membership = _membership(candidate)
    shared = old_membership & new_membership
    if eligibility.eligible:
        classification = "eligible"
    elif result.compilation.traced:
        classification = "trace_ineligible"
    else:
        classification = "static_ineligible"
    report: dict[str, Any] = {
        "paper_id": paper_id,
        "bucket": bucket,
        "classification": classification,
        "extraction_status": result.status,
        "source_order": (
            "compiler_trace" if result.compilation.traced else "static_graph"
        ),
        "eligible": eligibility.eligible,
        "ineligibility_reasons": list(eligibility.reasons),
        "selected_root": result.selected_root,
        "traced_input_occurrence_count": len(result.compilation.traced_inputs),
        "reachable_file_count": len(result.reachable_files),
        "mapped_label_count": len(result.compilation.label_to_display_number),
        "proof_count": len(result.proof_candidates),
        "compiler_warning_codes": list(result.compilation.warning_codes),
        "old_statement_count": len(previous["statements"]),
        "new_statement_count": len(candidate["statements"]) if candidate else 0,
        "normalized_shared_count": shared.total(),
        "normalized_old_only_count": (old_membership - new_membership).total(),
        "normalized_new_only_count": (new_membership - old_membership).total(),
        "diagnostic_codes": list(
            dict.fromkeys(diagnostic.code for diagnostic in result.diagnostics)
        ),
    }
    return PaperReplay(paper_id, bucket, previous, candidate, report)


def _candidate_directories(processed_root: Path) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for directory in sorted(processed_root.rglob("GLM-5")):
        if directory.is_dir() and len(directory.parents) >= 2:
            result.setdefault(directory.parents[1].name, directory)
    return result


def _metrics(gold: int, candidates: int, selected: int) -> dict[str, int | float]:
    precision = selected / candidates if candidates else 0.0
    recall = selected / gold if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "gold": gold,
        "candidates": candidates,
        "selected_naive_tp": selected,
        "unmatched_candidates_naive_fp": candidates - selected,
        "unmatched_gold_fn": gold - selected,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "precision_percent": precision * 100,
        "recall_percent": recall * 100,
        "f1_percent": f1 * 100,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("../data"))
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("../processed_output"),
    )
    parser.add_argument("--staging-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--paper-id", action="append", default=[])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--aux-timeout-seconds", type=float, default=45.0)
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.workers <= 0:
        raise ValueError("workers must be positive")
    gold_paths = sorted(args.data_dir.rglob("statements.json"))
    requested = frozenset(args.paper_id)
    if requested:
        gold_paths = [path for path in gold_paths if path.parent.name in requested]
    candidate_dirs = _candidate_directories(args.processed_dir)

    worker = partial(_replay_paper, timeout_seconds=args.aux_timeout_seconds)
    replays: list[PaperReplay] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, replay in enumerate(pool.map(worker, gold_paths), start=1):
            replays.append(replay)
            print(
                f"[{index}/{len(gold_paths)}] {replay.paper_id}: "
                f"{replay.report['classification']}"
            )

    classification_counts = Counter(
        str(replay.report["classification"]) for replay in replays
    )
    old_membership: Counter[MembershipKey] = Counter()
    new_membership: Counter[MembershipKey] = Counter()
    diagnostic_counts: Counter[str] = Counter()
    matcher_gold = 0
    matcher_candidates = 0
    matcher_selected = 0
    candidate_file_count = 0
    skipped_candidate_entries = 0
    candidate_parse_error_count = 0

    for replay in replays:
        old_membership.update(_membership(replay.previous))
        diagnostic_counts.update(replay.report.get("diagnostic_codes", ()))
        if replay.candidate is not None:
            staged = (
                args.staging_dir / replay.bucket / replay.paper_id / "statements.json"
            )
            _atomic_json(staged, replay.candidate)
        if replay.report["classification"] != "trusted_compiler_guided":
            continue
        assert replay.candidate is not None
        new_membership.update(_membership(replay.candidate))
        candidate_dir = candidate_dirs.get(replay.paper_id)
        if candidate_dir is None:
            replay.report["matcher_status"] = "candidate_directory_missing"
            continue
        candidates, errors, file_count, warnings = load_candidates([candidate_dir])
        candidate_file_count += file_count
        skipped_candidate_entries += len(warnings)
        candidate_parse_error_count += len(errors)
        if errors:
            replay.report["matcher_status"] = "candidate_parse_error"
            continue
        gold_rows = _gold_rows(replay.candidate)
        source_rows, candidate_rows = prepare_research_rows(gold_rows, candidates)
        alignment = run_production_baseline(
            source_rows,
            candidate_rows,
            order_contract="trusted",
        )
        selected_count = len(alignment.selected_edges)
        matcher_gold += len(gold_rows)
        matcher_candidates += len(candidates)
        matcher_selected += selected_count
        replay.report.update(
            {
                "matcher_status": "available",
                "candidate_count": len(candidates),
                "selected_count": selected_count,
            }
        )

    shared = old_membership & new_membership
    report = {
        "schema_version": "compiler-guided-tex-gold-replay-v1",
        "generated_at": datetime.now(UTC).isoformat(),
        "scope": {
            "paper_count": len(replays),
            "requested_paper_ids": sorted(requested),
            "aux_timeout_seconds": args.aux_timeout_seconds,
            "worker_count": args.workers,
        },
        "trust_counts": dict(sorted(classification_counts.items())),
        "normalized_gold_membership": {
            "old_count": old_membership.total(),
            "new_trusted_count": new_membership.total(),
            "shared_count": shared.total(),
            "old_only_count": (old_membership - new_membership).total(),
            "new_only_count": (new_membership - old_membership).total(),
        },
        "production_matcher": _metrics(
            matcher_gold,
            matcher_candidates,
            matcher_selected,
        )
        | {
            "candidate_file_count": candidate_file_count,
            "skipped_malformed_candidate_entries": skipped_candidate_entries,
            "candidate_parse_error_count": candidate_parse_error_count,
        },
        "compiler_opened_source_omission_count": sum(
            int(replay.report.get("compiler_opened_source_omission_count", 0))
            for replay in replays
        ),
        "diagnostic_code_paper_counts": dict(sorted(diagnostic_counts.items())),
        "papers_with_membership_changes": sum(
            bool(replay.report.get("normalized_old_only_count", 0))
            or bool(replay.report.get("normalized_new_only_count", 0))
            for replay in replays
        ),
        "papers": sorted(
            (replay.report for replay in replays),
            key=lambda item: str(item["paper_id"]),
        ),
    }
    _atomic_json(args.report, report)
    print(
        json.dumps(
            {key: report[key] for key in ("trust_counts", "production_matcher")},
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
