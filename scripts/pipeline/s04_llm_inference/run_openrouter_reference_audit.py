"""Audit statement reference objects with per-statement OpenRouter requests.

This script reads normalized statement extraction payloads from
``llm_output/<source-model>/*_part_*.json``, sends one request per statement,
and writes one aggregate audit report per source part into a sibling model
directory.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from llm_io.model_paths import llm_output_path_for_reference_audit, sanitize_model_name
from llm_io.openrouter import (
    DEFAULT_CONCURRENCY,
    DEFAULT_DELAY_AFTER_REQUEST,
    DEFAULT_DELAY_SECONDS,
    DEFAULT_PROMPT_FILE,
    get_client,
    is_shutdown_requested,
    reset_shutdown_requested,
    send_to_openrouter,
    setup_signal_handlers,
)
from llm_io.payloads import normalize_llm_payload

DEFAULT_MODEL = "GLM-5"
DEFAULT_SOURCE_MODEL = "GLM-5"
PART_FILE_RE = re.compile(r".+_part_\d+\.json$", re.IGNORECASE)

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class StatementJob:
    source_part_path: Path
    output_path: Path
    part_file: str
    paper_id: str
    statement_index: int
    statement_name: str
    statement_type: str
    author_label: str | None
    system_number: str | None
    request_payload: dict[str, Any]


@dataclass(slots=True)
class PartAuditState:
    source_part_path: Path
    output_path: Path
    prompt_file: Path
    source_model: str
    api_model: str
    total_statements: int
    invalid_source_entries: int = 0
    results_by_index: dict[int, dict[str, Any]] = field(default_factory=dict)

    @property
    def attempted_statements(self) -> int:
        return len(self.results_by_index)


@dataclass(slots=True)
class RunStats:
    parts_processed: int = 0
    parts_skipped: int = 0
    parts_errors: int = 0
    parts_found: int = 0
    statements_total: int = 0
    statements_succeeded: int = 0
    statements_failed: int = 0
    invalid_source_entries: int = 0


def find_source_part_files(input_path: Path, source_model: str) -> Iterable[Path]:
    """Yield source part JSON files from explicit files or scanned directories."""
    if input_path.is_file():
        if input_path.suffix.lower() == ".json" and PART_FILE_RE.fullmatch(input_path.name):
            yield input_path
        return

    for path in sorted(input_path.rglob("*_part_*.json")):
        if not path.is_file() or not PART_FILE_RE.fullmatch(path.name):
            continue
        if path.parent.name != source_model:
            continue
        if path.parent.parent.name != "llm_output":
            continue
        yield path


def collect_source_part_files(input_paths: list[Path], source_model: str) -> list[Path]:
    seen: set[Path] = set()
    source_files: list[Path] = []

    for input_path in input_paths:
        for part_file in find_source_part_files(input_path, source_model):
            canonical = part_file.resolve(strict=False)
            if canonical in seen:
                continue
            seen.add(canonical)
            source_files.append(part_file)

    return sorted(source_files)


def extract_paper_id(source_part_path: Path) -> str:
    return source_part_path.stem.split("_part_", 1)[0]


def normalize_optional_str(value: Any) -> str | None:
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    return None


def warning_for_statement_entry(item: object) -> tuple[str, bool]:
    if not isinstance(item, dict):
        return "non_dict_item", False

    statement = item.get("statement")
    statement_type = item.get("type")
    valid_statement = isinstance(statement, str) and bool(statement.strip())
    valid_type = isinstance(statement_type, str) and bool(statement_type.strip())

    if valid_statement and valid_type:
        return "", True
    if not valid_statement and not valid_type:
        return "missing_statement_and_type", False
    if not valid_statement:
        return "missing_statement", False
    return "missing_type", False


def build_statement_name(statement: dict[str, Any], part_file: str, statement_index: int) -> str:
    statement_type = normalize_optional_str(statement.get("type")) or "Statement"
    author_label = normalize_optional_str(statement.get("author_label"))
    system_number = normalize_optional_str(statement.get("system_number"))
    if author_label:
        return f"{statement_type} {author_label}"
    if system_number:
        return f"{statement_type} {system_number}"
    return f"{statement_type} {part_file}#{statement_index}"


def build_statement_request_payload(source_part_path: Path, statement: dict[str, Any], statement_index: int) -> dict[str, Any]:
    part_file = source_part_path.name
    statement_type = normalize_optional_str(statement.get("type")) or "Statement"
    author_label = normalize_optional_str(statement.get("author_label"))
    system_number = normalize_optional_str(statement.get("system_number"))
    proof = statement.get("proof") if isinstance(statement.get("proof"), str) else None
    raw_references = statement.get("references")
    references = [dict(ref) for ref in raw_references if isinstance(ref, dict)] if isinstance(raw_references, list) else []

    return {
        "paper_id": extract_paper_id(source_part_path),
        "part_file": part_file,
        "statement_index": statement_index,
        "statement_name": build_statement_name(statement, part_file, statement_index),
        "type": statement_type,
        "author_label": author_label,
        "system_number": system_number,
        "statement": statement.get("statement"),
        "proof": proof,
        "references": references,
    }


def extract_usage(raw_completion: dict[str, Any]) -> Any:
    usage = raw_completion.get("usage")
    return usage if isinstance(usage, dict) else None


def extract_finish_reason(raw_completion: dict[str, Any]) -> str | None:
    choices = raw_completion.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return None
    finish_reason = choices[0].get("finish_reason")
    return finish_reason if isinstance(finish_reason, str) else None


def parse_reference_response(source_file: str, raw_completion: dict[str, Any]) -> tuple[list[dict[str, Any]] | None, dict[str, Any] | None, str | None]:
    try:
        normalized = normalize_llm_payload({"source_file": source_file, "raw_completion": raw_completion})
    except Exception as exc:  # noqa: BLE001
        return None, None, str(exc)

    response = normalized.get("response")
    if not isinstance(response, list):
        return None, normalized, "parsed_response_not_list"
    if not all(isinstance(item, dict) for item in response):
        return None, normalized, "parsed_response_contains_non_object_items"
    return [dict(item) for item in response], normalized, None


def _build_part_jobs(
    part_file: Path,
    output_model: str,
    prompt_file: Path,
    source_model: str,
    api_model: str,
) -> tuple[PartAuditState | None, list[StatementJob], str | None]:
    try:
        payload = json.loads(part_file.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return None, [], f"invalid_json: {exc}"

    response = payload.get("response")
    if not isinstance(response, list):
        return None, [], "response_not_list"

    output_path = llm_output_path_for_reference_audit(part_file, output_model)
    state = PartAuditState(
        source_part_path=part_file,
        output_path=output_path,
        prompt_file=prompt_file,
        source_model=source_model,
        api_model=api_model,
        total_statements=len(response),
    )

    jobs: list[StatementJob] = []
    for statement_index, item in enumerate(response):
        warning_code, is_valid = warning_for_statement_entry(item)
        if not is_valid:
            state.invalid_source_entries += 1
            logger.warning("Skipping invalid statement entry %s[%d]: %s", part_file.name, statement_index, warning_code)
            continue

        statement = dict(item)
        request_payload = build_statement_request_payload(part_file, statement, statement_index)
        jobs.append(
            StatementJob(
                source_part_path=part_file,
                output_path=output_path,
                part_file=part_file.name,
                paper_id=extract_paper_id(part_file),
                statement_index=statement_index,
                statement_name=request_payload["statement_name"],
                statement_type=request_payload["type"],
                author_label=request_payload["author_label"],
                system_number=request_payload["system_number"],
                request_payload=request_payload,
            )
        )

    return state, jobs, None


async def process_statement_job(
    client,
    job: StatementJob,
    system_prompt: str,
    model: str,
    semaphore: asyncio.Semaphore,
    idx: int,
    total: int,
    delay_after_request: float,
) -> dict[str, Any]:
    async with semaphore:
        if is_shutdown_requested():
            return {
                "source_part_path": str(job.source_part_path),
                "statement_index": job.statement_index,
                "statement_name": job.statement_name,
                "type": job.statement_type,
                "author_label": job.author_label,
                "system_number": job.system_number,
                "request": job.request_payload,
                "raw_completion": None,
                "response": None,
                "usage": None,
                "finish_reason": None,
                "error": "Shutdown requested",
            }

        logger.info("[%d/%d] Processing: %s[%d] %s", idx, total, job.part_file, job.statement_index, job.statement_name)
        content = json.dumps(job.request_payload, indent=2, ensure_ascii=False)

        try:
            start_time = time.monotonic()
            raw_completion = await send_to_openrouter(client, content, system_prompt, model)
            response, normalized, parse_error = parse_reference_response(str(job.source_part_path), raw_completion)
            elapsed = time.monotonic() - start_time
            usage = normalized.get("usage") if isinstance(normalized, dict) else extract_usage(raw_completion)
            finish_reason = (
                normalized.get("finish_reason") if isinstance(normalized, dict) else extract_finish_reason(raw_completion)
            )

            token_info = ""
            if isinstance(usage, dict):
                prompt_tokens = usage.get("prompt_tokens", "?")
                completion_tokens = usage.get("completion_tokens", "?")
                token_info = f" (prompt: {prompt_tokens}, completion: {completion_tokens}, {elapsed:.1f}s)"
            else:
                token_info = f" ({elapsed:.1f}s)"

            if parse_error is None:
                logger.info("  -> Parsed: %s[%d]%s", job.part_file, job.statement_index, token_info)
            else:
                logger.warning("  -> Parse error: %s[%d]: %s%s", job.part_file, job.statement_index, parse_error, token_info)

            if delay_after_request > 0:
                await asyncio.sleep(delay_after_request)

            return {
                "source_part_path": str(job.source_part_path),
                "statement_index": job.statement_index,
                "statement_name": job.statement_name,
                "type": job.statement_type,
                "author_label": job.author_label,
                "system_number": job.system_number,
                "request": job.request_payload,
                "raw_completion": raw_completion,
                "response": response,
                "usage": usage,
                "finish_reason": finish_reason,
                "error": parse_error,
            }
        except Exception as exc:  # noqa: BLE001
            logger.error("  -> Error processing %s[%d]: %s", job.part_file, job.statement_index, exc)
            return {
                "source_part_path": str(job.source_part_path),
                "statement_index": job.statement_index,
                "statement_name": job.statement_name,
                "type": job.statement_type,
                "author_label": job.author_label,
                "system_number": job.system_number,
                "request": job.request_payload,
                "raw_completion": None,
                "response": None,
                "usage": None,
                "finish_reason": None,
                "error": str(exc),
            }


def write_part_audit(state: PartAuditState) -> tuple[int, int]:
    ordered_results = [state.results_by_index[idx] for idx in sorted(state.results_by_index)]
    success_count = sum(1 for result in ordered_results if result.get("error") is None)
    error_count = len(ordered_results) - success_count

    output_data = {
        "source_part_file": str(state.source_part_path),
        "source_model": state.source_model,
        "api_model": state.api_model,
        "prompt_file": str(state.prompt_file),
        "total_statements": state.total_statements,
        "attempted_statements": len(ordered_results),
        "success_count": success_count,
        "error_count": error_count,
        "invalid_source_entries": state.invalid_source_entries,
        "results": ordered_results,
    }
    state.output_path.parent.mkdir(parents=True, exist_ok=True)
    state.output_path.write_text(json.dumps(output_data, indent=2, ensure_ascii=False), encoding="utf-8")
    return success_count, error_count


async def process_files_async(
    input_paths: list[Path],
    prompt_file: Path,
    model: str,
    source_model: str = DEFAULT_SOURCE_MODEL,
    output_model: str | None = None,
    delay: float = DEFAULT_DELAY_SECONDS,
    delay_after_request: float = DEFAULT_DELAY_AFTER_REQUEST,
    concurrency: int = DEFAULT_CONCURRENCY,
    dry_run: bool = False,
    skip_existing: bool = True,
) -> RunStats:
    if not prompt_file.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_file}")

    system_prompt = prompt_file.read_text(encoding="utf-8").strip()
    if not system_prompt:
        raise ValueError(f"Prompt file is empty: {prompt_file}")

    selected_output_model = output_model or f"reference-audit-{sanitize_model_name(model)}"
    logger.info("Using prompt from: %s (%d chars)", prompt_file, len(system_prompt))
    logger.info("Source model: %s", source_model)
    logger.info("Output model directory: %s", selected_output_model)

    part_files = collect_source_part_files(input_paths, source_model)
    stats = RunStats(parts_found=len(part_files))

    if not part_files:
        joined_paths = ", ".join(str(path) for path in input_paths)
        logger.error("No source part JSON files found under: %s", joined_paths)
        return stats

    logger.info("Found %d source part files to check", len(part_files))

    parts_to_process: list[Path] = []
    for part_file in part_files:
        output_path = llm_output_path_for_reference_audit(part_file, selected_output_model)
        if skip_existing and output_path.exists():
            logger.debug("Skipping (audit exists): %s", part_file)
            stats.parts_skipped += 1
            continue
        parts_to_process.append(part_file)

    logger.info("Parts to process: %d (skipping %d existing)", len(parts_to_process), stats.parts_skipped)

    states: dict[Path, PartAuditState] = {}
    jobs: list[StatementJob] = []
    for part_file in parts_to_process:
        state, part_jobs, error = _build_part_jobs(
            part_file=part_file,
            output_model=selected_output_model,
            prompt_file=prompt_file,
            source_model=source_model,
            api_model=model,
        )
        if error is not None:
            stats.parts_errors += 1
            logger.error("Skipping source part %s: %s", part_file, error)
            continue
        assert state is not None
        states[part_file] = state
        jobs.extend(part_jobs)
        stats.invalid_source_entries += state.invalid_source_entries
        stats.statements_total += len(part_jobs)

    if dry_run:
        print("\n=== DRY RUN ===")
        print(f"Source parts found: {stats.parts_found}")
        print(f"Already processed:  {stats.parts_skipped}")
        print(f"Would process:      {len(states)}")
        print(f"Load errors:        {stats.parts_errors}")
        print(f"Statement requests: {stats.statements_total}")
        print(f"Invalid entries:    {stats.invalid_source_entries}")
        print(f"Concurrency:        {concurrency}")
        print()
        for part_file in list(states)[:20]:
            print(f"  {part_file}")
        if len(states) > 20:
            print(f"  ... and {len(states) - 20} more")
        return stats

    if not states:
        logger.info("All matching parts already processed or invalid.")
        return stats

    client = get_client()
    semaphore = asyncio.Semaphore(concurrency)
    tasks: list[asyncio.Task] = []

    for idx, job in enumerate(jobs, start=1):
        if is_shutdown_requested():
            logger.info("Shutdown requested, stopping new task creation...")
            break
        tasks.append(
            asyncio.create_task(
                process_statement_job(
                    client=client,
                    job=job,
                    system_prompt=system_prompt,
                    model=model,
                    semaphore=semaphore,
                    idx=idx,
                    total=len(jobs),
                    delay_after_request=delay_after_request,
                )
            )
        )
        if idx < len(jobs) and delay > 0:
            await asyncio.sleep(delay)

    if tasks:
        logger.info("Waiting for %d statement tasks to complete...", len(tasks))
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for result in results:
            if isinstance(result, Exception):
                stats.statements_failed += 1
                logger.error("Statement task failed with exception: %s", result)
                continue
            part_path = Path(result["source_part_path"])
            if part_path not in states:
                stats.statements_failed += 1
                logger.error("Could not map statement result back to source part: %s", result["request"])
                continue
            states[part_path].results_by_index[result["statement_index"]] = result
            if result.get("error") is None:
                stats.statements_succeeded += 1
            elif result.get("error") != "Shutdown requested":
                stats.statements_failed += 1

    for state in states.values():
        expected_count = state.total_statements - state.invalid_source_entries
        if len(state.results_by_index) != expected_count:
            stats.parts_errors += 1
            logger.warning(
                "Skipping incomplete audit write for %s (%d/%d completed)",
                state.source_part_path.name,
                len(state.results_by_index),
                expected_count,
            )
            continue
        success_count, error_count = write_part_audit(state)
        stats.parts_processed += 1
        logger.info(
            "Wrote audit: %s (success=%d, errors=%d, invalid_source_entries=%d)",
            state.output_path,
            success_count,
            error_count,
            state.invalid_source_entries,
        )

    return stats


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit statement reference objects with concurrent OpenRouter requests.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python scripts/pipeline/s04_llm_inference/run_openrouter_reference_audit.py \\
        processed_output/1-100 --prompt extract_ref_prompt.md

    python scripts/pipeline/s04_llm_inference/run_openrouter_reference_audit.py \\
        processed_output/1-100 --prompt extract_ref_prompt.md --source-model GLM-5

    python scripts/pipeline/s04_llm_inference/run_openrouter_reference_audit.py \\
        processed_output/.../llm_output/GLM-5/2012.40078_part_002.json --prompt extract_ref_prompt.md --force
        """,
    )
    parser.add_argument(
        "input_paths",
        nargs="+",
        type=Path,
        help="One or more source part files, source model dirs, llm_output dirs, paper dirs, or processed roots.",
    )
    parser.add_argument(
        "--prompt",
        "-p",
        type=Path,
        default=DEFAULT_PROMPT_FILE,
        help=f"Path to system prompt file (default: {DEFAULT_PROMPT_FILE})",
    )
    parser.add_argument(
        "--model",
        "-m",
        default=DEFAULT_MODEL,
        help=f"OpenRouter model to use (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--source-model",
        default=DEFAULT_SOURCE_MODEL,
        help=f"Source model directory to read from (default: {DEFAULT_SOURCE_MODEL})",
    )
    parser.add_argument(
        "--output-model",
        default=None,
        help="Output model directory name (default: reference-audit-<sanitized api model>)",
    )
    parser.add_argument(
        "--concurrency",
        "-c",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help=f"Number of concurrent requests (default: {DEFAULT_CONCURRENCY})",
    )
    parser.add_argument(
        "--delay",
        "-d",
        type=float,
        default=DEFAULT_DELAY_SECONDS,
        help=f"Delay between starting requests in seconds (default: {DEFAULT_DELAY_SECONDS})",
    )
    parser.add_argument(
        "--delay-after-request",
        type=float,
        default=DEFAULT_DELAY_AFTER_REQUEST,
        help=f"Delay after a request finishes before starting next (default: {DEFAULT_DELAY_AFTER_REQUEST})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be processed without making API calls",
    )
    parser.add_argument(
        "--force",
        "-f",
        action="store_true",
        help="Reprocess parts even if audit output already exists",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    missing_paths = [path for path in args.input_paths if not path.exists()]
    if missing_paths:
        for path in missing_paths:
            logger.error("Input path does not exist: %s", path)
        return 1

    output_model = args.output_model or f"reference-audit-{sanitize_model_name(args.model)}"

    reset_shutdown_requested()
    setup_signal_handlers(logger)

    try:
        stats = asyncio.run(
            process_files_async(
                input_paths=args.input_paths,
                prompt_file=args.prompt,
                model=args.model,
                source_model=args.source_model,
                output_model=output_model,
                delay=args.delay,
                delay_after_request=args.delay_after_request,
                concurrency=args.concurrency,
                dry_run=args.dry_run,
                skip_existing=not args.force,
            )
        )
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1
    except ValueError as exc:
        logger.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        logger.info("\nInterrupted by user")
        return 130

    if not args.dry_run:
        print("\n=== Complete ===")
        print(f"Processed parts:  {stats.parts_processed}")
        print(f"Skipped parts:    {stats.parts_skipped}")
        print(f"Part errors:      {stats.parts_errors}")
        print(f"Statement total:  {stats.statements_total}")
        print(f"Statement success:{stats.statements_succeeded}")
        print(f"Statement failed: {stats.statements_failed}")
        print(f"Invalid entries:  {stats.invalid_source_entries}")

    return 1 if (stats.parts_errors > 0 or stats.statements_failed > 0) else 0


if __name__ == "__main__":
    raise SystemExit(main())
