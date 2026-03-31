#!/usr/bin/env python3
"""
Repair likely incomplete extracted statements in llm_output JSON files.

The script detects suspicious statements (for example, short statements ending in
continuation cues like "then" or "where"), re-queries the source split markdown
chunk with a variant prompt, and conservatively merges fuller repaired statements.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
from pathlib import Path
from typing import Any, Iterable

from backend.llm_io.discovery import iter_llm_part_json_files
from backend.llm_io.payloads import parse_response_entries
from rapidfuzz import fuzz

logger = logging.getLogger(__name__)

SUSPICIOUS_END_RE = re.compile(
    r"(?:\bthen|\bwhere|\bwith|\bif|\bsuppose|\blet)\s*(?:[:;,])?\s*$",
    re.IGNORECASE,
)
DEFAULT_SHORT_STATEMENT_MAX_CHARS = 220
DEFAULT_MIN_REPLACEMENT_GROWTH = 20
DEFAULT_REPAIR_SLICE_MAX_CHARS = 30_000
DEFAULT_HINT_MAX_LEN_RATIO = 0.80
DEFAULT_HINT_MIN_PARTIAL = 82.0
PART_FILE_RE = re.compile(r".+_part_\d+\.json$")


def compact_text(text: str) -> str:
    return " ".join(text.split())


def normalize_for_merge(text: str) -> str:
    s = compact_text(text).lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def is_suspicious_statement(text: str, short_statement_max_chars: int = DEFAULT_SHORT_STATEMENT_MAX_CHARS) -> bool:
    compact = compact_text(text)
    if not compact:
        return False
    if len(compact) <= short_statement_max_chars and SUSPICIOUS_END_RE.search(compact):
        return True
    if compact.endswith(":"):
        return True
    return False


def parse_response_list(value: Any) -> list[dict[str, Any]]:
    return parse_response_entries(value)


def _statement_identity(item: dict[str, Any]) -> tuple[str | None, str | None]:
    author_label = item.get("author_label")
    system_number = item.get("system_number")
    if isinstance(author_label, str) and author_label.strip():
        return ("author_label", author_label.strip())
    if isinstance(system_number, str) and system_number.strip():
        return ("system_number", system_number.strip())
    return (None, None)


def _best_repair_candidate(
    original: dict[str, Any],
    repaired: list[dict[str, Any]],
) -> dict[str, Any] | None:
    original_type = str(original.get("type", "")).strip().lower()
    original_stmt = str(original.get("statement", ""))
    key_name, key_value = _statement_identity(original)

    same_type = [
        item
        for item in repaired
        if str(item.get("type", "")).strip().lower() == original_type and isinstance(item.get("statement"), str)
    ]
    if not same_type:
        return None

    if key_name and key_value:
        for item in same_type:
            value = item.get(key_name)
            if isinstance(value, str) and value.strip() == key_value:
                return item

    original_norm = normalize_for_merge(original_stmt)
    best: dict[str, Any] | None = None
    best_score = -1.0
    for item in same_type:
        score = float(fuzz.token_set_ratio(original_norm, normalize_for_merge(str(item.get("statement", "")))))
        if score > best_score:
            best_score = score
            best = item
    return best


def _replacement_decision(
    original_statement: str,
    repaired_statement: str,
    min_replacement_growth: int = DEFAULT_MIN_REPLACEMENT_GROWTH,
) -> tuple[bool, str]:
    original_compact = compact_text(original_statement)
    repaired_compact = compact_text(repaired_statement)
    if len(repaired_compact) < len(original_compact) + min_replacement_growth:
        return False, (
            f"insufficient_growth repaired_len={len(repaired_compact)} "
            f"required_min={len(original_compact) + min_replacement_growth}"
        )

    original_norm = normalize_for_merge(original_statement)
    repaired_norm = normalize_for_merge(repaired_statement)
    if not original_norm or not repaired_norm:
        return False, "empty_normalized_text"

    if original_norm and original_norm in repaired_norm:
        return True, "contains_original"
    similarity = float(fuzz.token_set_ratio(original_norm, repaired_norm))
    if similarity >= 90:
        return True, f"token_set_ratio={similarity:.1f}"
    return False, f"low_similarity token_set_ratio={similarity:.1f}"


def merge_repaired_response(
    original: list[dict[str, Any]],
    repaired: list[dict[str, Any]],
    suspicious_indices: set[int] | None = None,
    min_replacement_growth: int = DEFAULT_MIN_REPLACEMENT_GROWTH,
) -> tuple[list[dict[str, Any]], int]:
    merged = [dict(item) for item in original]
    replaced = 0
    target_indices = suspicious_indices if suspicious_indices is not None else set(range(len(merged)))

    for idx in sorted(target_indices):
        if idx < 0 or idx >= len(merged):
            continue
        item = merged[idx]
        original_statement = item.get("statement")
        if not isinstance(original_statement, str):
            continue
        candidate = _best_repair_candidate(item, repaired)
        if candidate is None:
            continue
        repaired_statement = candidate.get("statement")
        if not isinstance(repaired_statement, str):
            continue
        should_replace, reason = _replacement_decision(
            original_statement,
            repaired_statement,
            min_replacement_growth=min_replacement_growth,
        )
        if not should_replace:
            logger.debug(
                "Skip replacement idx=%d type=%s reason=%s",
                idx,
                item.get("type"),
                reason,
            )
            continue

        item["statement"] = repaired_statement
        if item.get("proof") is None and isinstance(candidate.get("proof"), str):
            item["proof"] = candidate["proof"]
        replaced += 1

    return merged, replaced


def suspicious_indices_from_report(
    llm_file: Path,
    hint_max_len_ratio: float = DEFAULT_HINT_MAX_LEN_RATIO,
    hint_min_partial: float = DEFAULT_HINT_MIN_PARTIAL,
    include_covered_hints: bool = False,
) -> set[int]:
    report_paths: list[Path] = [llm_file.parent / "verification_report.json"]
    for parent in llm_file.parents:
        if parent.name == "llm_output":
            report_paths.append(parent / "verification_report.json")
            break
    report_path = next((path for path in report_paths if path.exists()), None)
    if report_path is None:
        return set()
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception:
        return set()

    indices: set[int] = set()
    accepted_results = {"missing", "truncated_like"}
    if include_covered_hints:
        accepted_results.add("covered")
    for match in report.get("matches", []):
        if not isinstance(match, dict):
            continue
        if match.get("result") not in accepted_results:
            continue
        best = match.get("best_same_type_candidate")
        if not isinstance(best, dict):
            continue
        if best.get("part_file") != llm_file.name:
            continue
        idx = best.get("index_in_part")
        metrics = best.get("metrics", {})
        if not isinstance(idx, int):
            continue
        len_ratio = float(metrics.get("len_ratio", 1.0))
        partial_ratio = float(metrics.get("partial_ratio", 0.0))
        if len_ratio <= hint_max_len_ratio or partial_ratio >= hint_min_partial:
            indices.add(idx)
    return indices


def find_split_markdown(llm_file: Path, payload: dict[str, Any]) -> Path | None:
    source_file = payload.get("source_file")
    if isinstance(source_file, str):
        source_path = Path(source_file)
        if source_path.exists():
            return source_path

    if PART_FILE_RE.match(llm_file.name):
        stem = llm_file.stem
        llm_output_dir: Path | None = None
        for parent in llm_file.parents:
            if parent.name == "llm_output":
                llm_output_dir = parent
                break
        if llm_output_dir is not None:
            candidate = llm_output_dir.parent / "split" / f"{stem}.md"
            if candidate.exists():
                return candidate

        legacy_candidate = llm_file.parent.parent / "split" / f"{stem}.md"
        if legacy_candidate.exists():
            return legacy_candidate
    return None


def _statement_search_candidates(statement: str) -> list[str]:
    compact = compact_text(statement)
    if not compact:
        return []

    candidates: list[str] = [compact]
    words = compact.split()
    for count in (24, 16, 12, 8):
        if len(words) > count:
            candidates.append(" ".join(words[:count]))
    for length in (240, 180, 120, 80, 60):
        if len(compact) > length:
            candidates.append(compact[:length].rstrip(" ,;:."))

    unique: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        if candidate and candidate not in seen:
            seen.add(candidate)
            unique.append(candidate)
    return unique


def find_statement_start_offset(markdown_text: str, statement: str) -> int | None:
    if not statement.strip():
        return None

    direct = markdown_text.find(statement)
    if direct >= 0:
        return direct

    lowered_direct = markdown_text.lower().find(statement.lower())
    if lowered_direct >= 0:
        return lowered_direct

    for candidate in _statement_search_candidates(statement):
        tokens = [re.escape(token) for token in candidate.split() if token]
        if not tokens:
            continue
        pattern = r"\s+".join(tokens)
        match = re.search(pattern, markdown_text, flags=re.IGNORECASE)
        if match:
            return match.start()
    return None


def build_repair_slice(
    markdown_text: str,
    statement: str,
    max_chars: int = DEFAULT_REPAIR_SLICE_MAX_CHARS,
) -> tuple[str, int | None]:
    start = find_statement_start_offset(markdown_text, statement)
    if start is None:
        return markdown_text[:max_chars], None
    return markdown_text[start : start + max_chars], start


def iter_llm_output_files(input_path: Path) -> Iterable[Path]:
    for path in iter_llm_part_json_files(input_path):
        if path.name == "verification_report.json":
            continue
        yield path


def _finish_reason_from_completion(payload: dict[str, Any], fallback: Any = None) -> Any:
    finish_reason = payload.get("finish_reason", fallback)
    if isinstance(finish_reason, str):
        return finish_reason
    choices = payload.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        choice_finish_reason = choices[0].get("finish_reason")
        if isinstance(choice_finish_reason, str):
            return choice_finish_reason
    return fallback


async def query_repair_response(
    markdown_text: str,
    prompt_text: str,
    model: str,
) -> dict[str, Any]:
    # Imported lazily so helper functions can be unit-tested without OpenRouter deps.
    from ..s04_llm_inference.run_openrouter_inference import get_client, send_to_openrouter

    client = get_client()
    return await send_to_openrouter(client=client, content=markdown_text, system_prompt=prompt_text, model=model)


async def repair_single_file(
    llm_file: Path,
    prompt_text: str,
    model: str,
    dry_run: bool,
    use_report_hints: bool,
    short_statement_max_chars: int,
    repair_slice_max_chars: int,
    hint_max_len_ratio: float,
    hint_min_partial: float,
    include_covered_hints: bool,
) -> tuple[bool, int, str]:
    try:
        payload = json.loads(llm_file.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, 0, f"invalid_json: {exc}"

    original_response = parse_response_list(payload.get("response"))
    if not original_response:
        return False, 0, "response_not_list_or_empty"

    suspicious = {
        idx
        for idx, item in enumerate(original_response)
        if isinstance(item.get("statement"), str)
        and is_suspicious_statement(item["statement"], short_statement_max_chars=short_statement_max_chars)
    }
    if use_report_hints:
        suspicious |= suspicious_indices_from_report(
            llm_file,
            hint_max_len_ratio=hint_max_len_ratio,
            hint_min_partial=hint_min_partial,
            include_covered_hints=include_covered_hints,
        )

    if not suspicious:
        return True, 0, "no_suspicious_statements"

    split_md = find_split_markdown(llm_file, payload)
    if split_md is None:
        return False, 0, "source_split_markdown_not_found"
    markdown_text = split_md.read_text(encoding="utf-8")

    if dry_run:
        return True, 0, f"dry_run_suspicious={len(suspicious)}"

    merged = [dict(item) for item in original_response]
    replaced_total = 0
    parseable_attempts = 0
    attempts = 0
    anchored_attempts = 0
    latest_usage = payload.get("usage")
    latest_finish_reason = payload.get("finish_reason")
    latest_model: str | None = None

    for idx in sorted(suspicious):
        if idx < 0 or idx >= len(merged):
            continue
        statement = merged[idx].get("statement")
        if not isinstance(statement, str) or not statement.strip():
            continue

        slice_text, start_offset = build_repair_slice(
            markdown_text=markdown_text,
            statement=statement,
            max_chars=repair_slice_max_chars,
        )
        if start_offset is not None:
            anchored_attempts += 1

        attempts += 1
        repair_result = await query_repair_response(markdown_text=slice_text, prompt_text=prompt_text, model=model)
        repaired_response = parse_response_list(repair_result)
        if not repaired_response:
            continue
        parseable_attempts += 1

        merged, replaced = merge_repaired_response(merged, repaired_response, suspicious_indices={idx})
        replaced_total += replaced
        latest_usage = repair_result.get("usage", latest_usage)
        latest_finish_reason = _finish_reason_from_completion(repair_result, latest_finish_reason)
        model_name = repair_result.get("model")
        if isinstance(model_name, str) and model_name.strip():
            latest_model = model_name

    if attempts > 0 and parseable_attempts == 0:
        return False, 0, "repair_response_not_parseable"

    if replaced_total == 0:
        return True, 0, "no_replacements"

    payload["response"] = merged
    payload["usage"] = latest_usage
    payload["finish_reason"] = latest_finish_reason
    payload["repair"] = {
        "model": latest_model,
        "replaced_count": replaced_total,
        "suspicious_count": len(suspicious),
        "attempted_count": attempts,
        "anchored_count": anchored_attempts,
        "prompt_variant": True,
        "strategy": "statement_anchored_slice",
        "slice_max_chars": repair_slice_max_chars,
    }
    llm_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return True, replaced_total, "repaired"


async def run_repair(
    input_path: Path,
    prompt_path: Path,
    model: str,
    dry_run: bool,
    use_report_hints: bool,
    short_statement_max_chars: int,
    repair_slice_max_chars: int,
    hint_max_len_ratio: float,
    hint_min_partial: float,
    include_covered_hints: bool,
) -> int:
    if not prompt_path.exists():
        logger.error("Prompt not found: %s", prompt_path)
        return 1
    prompt_text = prompt_path.read_text(encoding="utf-8").strip()
    if not prompt_text:
        logger.error("Prompt is empty: %s", prompt_path)
        return 1

    files = list(iter_llm_output_files(input_path))
    if not files:
        logger.warning("No llm_output json files found under: %s", input_path)
        return 0

    logger.info("Checking %d llm output files", len(files))
    repaired_total = 0
    failed_total = 0
    for idx, llm_file in enumerate(files, start=1):
        ok, replaced, reason = await repair_single_file(
            llm_file=llm_file,
            prompt_text=prompt_text,
            model=model,
            dry_run=dry_run,
            use_report_hints=use_report_hints,
            short_statement_max_chars=short_statement_max_chars,
            repair_slice_max_chars=repair_slice_max_chars,
            hint_max_len_ratio=hint_max_len_ratio,
            hint_min_partial=hint_min_partial,
            include_covered_hints=include_covered_hints,
        )
        if not ok:
            failed_total += 1
            logger.error("[%d/%d] %s -> %s", idx, len(files), llm_file, reason)
            continue
        repaired_total += replaced
        logger.info("[%d/%d] %s -> %s (replaced=%d)", idx, len(files), llm_file, reason, replaced)

    print("\n=== Repair Summary ===")
    print(f"Files checked:  {len(files)}")
    print(f"Statements fixed: {repaired_total}")
    print(f"Failures:       {failed_total}")
    return 1 if failed_total > 0 else 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Repair likely incomplete statements in llm_output JSON files."
    )
    parser.add_argument("input_path", type=Path, help="Path to llm_output JSON file or root folder")
    parser.add_argument("--prompt", type=Path, default=Path("prompt_variant.md"), help="Path to variant prompt")
    parser.add_argument("--model", default="openrouter/pony-alpha", help="OpenRouter model")
    parser.add_argument("--dry-run", action="store_true", help="Do not call API or write files")
    parser.add_argument(
        "--no-report-hints",
        action="store_true",
        help="Ignore verification_report.json hints and only use local suspicious heuristics",
    )
    parser.add_argument(
        "--short-max-chars",
        type=int,
        default=DEFAULT_SHORT_STATEMENT_MAX_CHARS,
        help=f"Short statement threshold for suspicious endings (default: {DEFAULT_SHORT_STATEMENT_MAX_CHARS})",
    )
    parser.add_argument(
        "--slice-max-chars",
        type=int,
        default=DEFAULT_REPAIR_SLICE_MAX_CHARS,
        help=f"Maximum chars sent for each statement-anchored retry slice (default: {DEFAULT_REPAIR_SLICE_MAX_CHARS})",
    )
    parser.add_argument(
        "--hint-max-len-ratio",
        type=float,
        default=DEFAULT_HINT_MAX_LEN_RATIO,
        help=(
            "Flag candidates from verification report when best-same-type len_ratio is at or below this value "
            f"(default: {DEFAULT_HINT_MAX_LEN_RATIO})"
        ),
    )
    parser.add_argument(
        "--hint-min-partial",
        type=float,
        default=DEFAULT_HINT_MIN_PARTIAL,
        help=(
            "Flag candidates from verification report when best-same-type partial_ratio is at or above this value "
            f"(default: {DEFAULT_HINT_MIN_PARTIAL})"
        ),
    )
    parser.add_argument(
        "--include-covered-hints",
        action="store_true",
        help="Also use verification matches marked as 'covered' when gathering report-based suspicious indices.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose logs")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    if not args.input_path.exists():
        logger.error("Input path not found: %s", args.input_path)
        return 1

    return asyncio.run(
        run_repair(
            input_path=args.input_path,
            prompt_path=args.prompt,
            model=args.model,
            dry_run=args.dry_run,
            use_report_hints=not args.no_report_hints,
            short_statement_max_chars=args.short_max_chars,
            repair_slice_max_chars=args.slice_max_chars,
            hint_max_len_ratio=args.hint_max_len_ratio,
            hint_min_partial=args.hint_min_partial,
            include_covered_hints=args.include_covered_hints,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
