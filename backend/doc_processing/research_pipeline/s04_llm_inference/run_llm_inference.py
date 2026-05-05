"""Process split markdown files with LiteLLM against an OpenAI-compatible API.

This script reads split markdown chunks from arXiv papers and sends them
to the configured LLM endpoint for statement extraction.

Features:
    - Concurrent requests for faster processing
    - Automatic resume: skips files that already have output
    - Graceful interruption: Ctrl+C waits for in-flight requests to complete

Usage:
    python -m doc_processing.research_pipeline.s04_llm_inference.run_llm_inference ../processed_data/1-100 --prompt prompts/extract_statements.md
    python -m doc_processing.research_pipeline.s04_llm_inference.run_llm_inference ../processed_data/1-100 --prompt prompts/extract_statements.md --dry-run
    python -m doc_processing.research_pipeline.s04_llm_inference.run_llm_inference ../processed_data/401-500 --prompt prompts/extract_statements.md --concurrency 18
"""
import argparse
import asyncio
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Iterator, Optional

from doc_processing.latex_utils.reference_normalization import normalize_type
from doc_processing.llm_io.model_paths import llm_output_path_for_split
from doc_processing.llm_io.litellm_client import (
    get_client,
    is_shutdown_requested,
    reset_shutdown_requested,
    send_llm_request,
    setup_signal_handlers,
)
from doc_processing.llm_io.payloads import normalize_llm_payload
from project_paths import PROMPTS_ROOT

# ── Research-pipeline defaults ─────────────────────────────────────────
DEFAULT_MODEL = "GLM-5"
DEFAULT_PROMPT_FILE = PROMPTS_ROOT / "extract_statements.md"
DEFAULT_DELAY_SECONDS = 15.0
DEFAULT_DELAY_AFTER_REQUEST = 5.0
DEFAULT_CONCURRENCY = 3

logger = logging.getLogger(__name__)

STATEMENT_TYPES = {
    "Definition",
    "Notation",
    "Algorithm",
    "Example",
    "Remark",
    "Assumption",
    "Observation",
    "Lemma",
    "Proposition",
    "Theorem",
    "Corollary",
    "Conjecture",
    "Claim",
    "Problem",
    "Exercise",
}

REFERENCE_KINDS = {"absolute", "relative", "semantic"}


def _is_optional_string(value: Any) -> bool:
    return value is None or isinstance(value, str)


def _validate_reference_item(item: Any, *, statement_index: int, reference_index: int) -> None:
    if not isinstance(item, dict):
        raise ValueError(f"Statement {statement_index} reference {reference_index} is not an object")

    expected_keys = {"raw", "kind", "citation", "target"}
    actual_keys = set(item)
    if actual_keys != expected_keys:
        raise ValueError(
            f"Statement {statement_index} reference {reference_index} keys mismatch: "
            f"expected {sorted(expected_keys)}, got {sorted(actual_keys)}"
        )

    if not isinstance(item.get("raw"), str):
        raise ValueError(f"Statement {statement_index} reference {reference_index} raw is not a string")
    if item.get("kind") not in REFERENCE_KINDS:
        raise ValueError(f"Statement {statement_index} reference {reference_index} has invalid kind")
    if not _is_optional_string(item.get("citation")):
        raise ValueError(f"Statement {statement_index} reference {reference_index} citation is not string|null")
    if not _is_optional_string(item.get("target")):
        raise ValueError(f"Statement {statement_index} reference {reference_index} target is not string|null")


def _validate_statement_item(item: Any, *, statement_index: int) -> None:
    if not isinstance(item, dict):
        raise ValueError(f"Statement {statement_index} is not an object")

    expected_keys = {
        "type",
        "author_label",
        "system_number",
        "inferred",
        "statement",
        "proof",
        "equations",
        "references",
    }
    actual_keys = set(item)
    if actual_keys != expected_keys:
        raise ValueError(
            f"Statement {statement_index} keys mismatch: "
            f"expected {sorted(expected_keys)}, got {sorted(actual_keys)}"
        )

    if item.get("type") not in STATEMENT_TYPES:
        raise ValueError(f"Statement {statement_index} has invalid type: {item.get('type')!r}")
    if not _is_optional_string(item.get("author_label")):
        raise ValueError(f"Statement {statement_index} author_label is not string|null")
    if not _is_optional_string(item.get("system_number")):
        raise ValueError(f"Statement {statement_index} system_number is not string|null")
    if not isinstance(item.get("inferred"), bool):
        raise ValueError(f"Statement {statement_index} inferred is not boolean")
    if not isinstance(item.get("statement"), str):
        raise ValueError(f"Statement {statement_index} statement is not a string")
    if not _is_optional_string(item.get("proof")):
        raise ValueError(f"Statement {statement_index} proof is not string|null")

    equations = item.get("equations")
    if not isinstance(equations, list) or not all(isinstance(equation, str) for equation in equations):
        raise ValueError(f"Statement {statement_index} equations is not a string list")

    references = item.get("references")
    if not isinstance(references, list):
        raise ValueError(f"Statement {statement_index} references is not a list")
    for reference_index, reference in enumerate(references):
        _validate_reference_item(reference, statement_index=statement_index, reference_index=reference_index)


def _normalize_statement_item(item: Any) -> Any:
    if not isinstance(item, dict):
        return item
    normalized = dict(item)
    if "equations" not in normalized and "equation_ids" in normalized:
        normalized["equations"] = normalized.pop("equation_ids")
    canonical_type = normalize_type(normalized.get("type"))
    if canonical_type is not None:
        normalized["type"] = canonical_type.title()
    return normalized


def _has_recognized_statement_type(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    return item.get("type") in STATEMENT_TYPES


def _normalize_response_data(response: Any) -> list[Any]:
    if isinstance(response, list):
        return response
    if isinstance(response, dict):
        for key in ("response", "statements", "results"):
            nested = response.get(key)
            if isinstance(nested, list):
                return nested
        raise ValueError(
            "Normalized extraction response object does not contain a statement list "
            f"under one of ['response', 'statements', 'results']; keys: {sorted(response)}"
        )
    raise ValueError(f"Normalized extraction response is not a list: {type(response).__name__}")


def _normalize_extraction_completion(source_file: Path, completion: dict[str, Any]) -> dict[str, Any]:
    normalized = normalize_llm_payload(
        {
            "source_file": str(source_file),
            "raw_completion": completion,
        }
    )
    raw_items = _normalize_response_data(normalized.get("response"))
    kept: list[Any] = []
    for item in raw_items:
        normed = _normalize_statement_item(item)
        if _has_recognized_statement_type(normed):
            kept.append(normed)
        else:
            logger.debug(
                "Dropping unrecognized statement type %r from %s",
                normed.get("type") if isinstance(normed, dict) else normed,
                source_file,
            )
    normalized["response"] = kept
    for statement_index, item in enumerate(kept):
        _validate_statement_item(item, statement_index=statement_index)
    return normalized


def find_split_files(input_path: Path) -> Iterator[Path]:
    """Find all split markdown files under the given path.
    
    Searches for files matching pattern: **/split/*_part_*.md
    """
    if input_path.is_file():
        if "_part_" in input_path.name and input_path.suffix == ".md":
            yield input_path
        return
    
    # Search for split files in directory structure
    for split_file in sorted(input_path.rglob("split/*_part_*.md")):
        yield split_file


def collect_split_files(input_paths: list[Path]) -> list[Path]:
    """Collect unique split markdown files across multiple input paths."""
    seen: set[Path] = set()
    split_files: list[Path] = []

    for input_path in input_paths:
        for split_file in find_split_files(input_path):
            # De-duplicate when files are reachable from overlapping roots.
            canonical = split_file.resolve(strict=False)
            if canonical in seen:
                continue
            seen.add(canonical)
            split_files.append(split_file)

    return sorted(split_files)


async def process_single_file(
    client,
    split_file: Path,
    output_path: Path,
    system_prompt: str,
    model: str,
    idx: int,
    total: int,
    semaphore: asyncio.Semaphore,
    delay_after_request: float = DEFAULT_DELAY_AFTER_REQUEST,
) -> tuple[bool, Optional[str]]:
    """Process a single file. Returns (success, error_message)."""
    async with semaphore:
        if is_shutdown_requested():
            return False, "Shutdown requested"
        
        logger.info("[%d/%d] Processing: %s", idx, total, split_file)
        
        try:
            # Read input
            content = split_file.read_text(encoding="utf-8")

            # Send to API and track time
            start_time = time.monotonic()
            completion = await send_llm_request(
                client,
                content,
                system_prompt,
                model,
            )
            normalized_output = _normalize_extraction_completion(split_file, completion)

            # Save normalized completion payload directly.
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                json.dumps(normalized_output, indent=2, ensure_ascii=False),
                encoding="utf-8"
            )
            elapsed = time.monotonic() - start_time

            # Log useful summary
            usage = normalized_output.get("usage")
            token_info = ""
            if isinstance(usage, dict):
                pt = usage.get("prompt_tokens", "?")
                ct = usage.get("completion_tokens", "?")
                token_info = f" (prompt: {pt}, completion: {ct}, {elapsed:.1f}s)"
            else:
                token_info = f" ({elapsed:.1f}s)"
            logger.info("  -> SAVED: %s%s", output_path, token_info)
            
            # Wait before releasing semaphore to allow next request
            if delay_after_request > 0:
                logger.debug("  -> Waiting %.1fs before next request...", delay_after_request)
                await asyncio.sleep(delay_after_request)
            
            return True, None
            
        except Exception as e:
            logger.error("  -> Error processing %s: %s", split_file.name, e)
            return False, str(e)


async def process_files_async(
    input_paths: list[Path],
    prompt_file: Path,
    model: str = DEFAULT_MODEL,
    delay: float = DEFAULT_DELAY_SECONDS,
    concurrency: int = DEFAULT_CONCURRENCY,
    dry_run: bool = False,
    skip_existing: bool = True,
    api_key: str | None = None,
    base_url: str | None = None,
) -> tuple[int, int, int]:
    """Process all split markdown files with concurrency.
    
    Returns (processed_count, skipped_count, error_count).
    """
    # Read system prompt
    if not prompt_file.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_file}")
    
    system_prompt = prompt_file.read_text(encoding="utf-8").strip()
    if not system_prompt:
        raise ValueError(f"Prompt file is empty: {prompt_file}")
    
    logger.info("Using prompt from: %s (%d chars)", prompt_file, len(system_prompt))
    
    # Find all files to process across provided paths
    split_files = collect_split_files(input_paths)
    if not split_files:
        joined_paths = ", ".join(str(p) for p in input_paths)
        logger.error("No split markdown files found under: %s", joined_paths)
        return 0, 0, 0
    
    logger.info("Found %d split files to check", len(split_files))
    
    # Filter to files that need processing
    files_to_process: list[tuple[int, Path, Path]] = []
    skipped = 0
    
    for idx, split_file in enumerate(split_files, 1):
        output_path = llm_output_path_for_split(split_file, model)
        
        if skip_existing and output_path.exists():
            logger.debug("Skipping (output exists): %s", split_file)
            skipped += 1
        else:
            files_to_process.append((idx, split_file, output_path))
    
    logger.info("Files to process: %d (skipping %d existing)", len(files_to_process), skipped)
    
    if dry_run:
        print(f"\n=== DRY RUN ===")
        print(f"Total files found: {len(split_files)}")
        print(f"Already processed: {skipped}")
        print(f"Would process: {len(files_to_process)}")
        print(f"Concurrency: {concurrency}")
        print()
        for idx, split_file, output_path in files_to_process[:20]:
            print(f"  [{idx}] {split_file}")
        if len(files_to_process) > 20:
            print(f"  ... and {len(files_to_process) - 20} more")
        return len(files_to_process), skipped, 0
    
    if not files_to_process:
        logger.info("All files already processed!")
        return 0, skipped, 0
    
    # Initialize client
    client = get_client(api_key=api_key, base_url=base_url)
    
    # Create semaphore for concurrency control
    semaphore = asyncio.Semaphore(concurrency)
    
    # Process files with controlled concurrency
    processed = 0
    errors = 0
    total = len(split_files)
    
    # Create tasks with staggered start to avoid burst
    tasks: list[asyncio.Task] = []
    
    for i, (idx, split_file, output_path) in enumerate(files_to_process):
        if is_shutdown_requested():
            logger.info("Shutdown requested, stopping new task creation...")
            break
        
        task = asyncio.create_task(
            process_single_file(
                client, split_file, output_path, system_prompt,
                model, idx, total, semaphore, delay_after_request
            )
        )
        tasks.append(task)
        
        # Stagger task creation to avoid rate limit burst
        if i < len(files_to_process) - 1 and delay > 0:
            await asyncio.sleep(delay)
    
    # Wait for all tasks to complete
    if tasks:
        logger.info("Waiting for %d tasks to complete...", len(tasks))
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        for result in results:
            if isinstance(result, Exception):
                errors += 1
                logger.error("Task failed with exception: %s", result)
            elif isinstance(result, tuple):
                success, error_msg = result
                if success:
                    processed += 1
                elif error_msg != "Shutdown requested":
                    errors += 1
    
    return processed, skipped, errors


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Process split markdown files using LiteLLM.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Process all papers with concurrent requests
    python -m doc_processing.research_pipeline.s04_llm_inference.run_llm_inference ../processed_data/1-100 --prompt prompts/extract_statements.md
    
    # Use 10 concurrent requests
    python -m doc_processing.research_pipeline.s04_llm_inference.run_llm_inference ../processed_data/1-100 --prompt prompts/extract_statements.md -c 10
    
    # Dry run to see what would be processed
    python -m doc_processing.research_pipeline.s04_llm_inference.run_llm_inference ../processed_data/1-100 --prompt prompts/extract_statements.md --dry-run
    
    # Process single paper directory
    python -m doc_processing.research_pipeline.s04_llm_inference.run_llm_inference ../processed_data/1-100/2012.40044 --prompt prompts/extract_statements.md

    # Process multiple specific split files in one run
    python -m doc_processing.research_pipeline.s04_llm_inference.run_llm_inference \\
        ../processed_data/.../split/2012.40082_part_001.md \\
        ../processed_data/.../split/2012.40040_part_007.md --prompt prompts/extract_statements.md --force
    
    # Use different model with verbose output
    python -m doc_processing.research_pipeline.s04_llm_inference.run_llm_inference ../processed_data/1-100 --prompt prompts/extract_statements.md \\
        --model google/gemini-2.0-flash-001 -v
        """,
    )
    parser.add_argument(
        "input_paths",
        nargs="+",
        type=Path,
        help="One or more paths to split file(s), paper directory(ies), or processed_data root(s)",
    )
    parser.add_argument(
        "--prompt", "-p",
        type=Path,
        default=DEFAULT_PROMPT_FILE,
        help=f"Path to system prompt file (default: {DEFAULT_PROMPT_FILE})",
    )
    parser.add_argument(
        "--model", "-m",
        default=DEFAULT_MODEL,
        help=f"Model to use via LiteLLM (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--concurrency", "-c",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help=f"Number of concurrent requests (default: {DEFAULT_CONCURRENCY})",
    )
    parser.add_argument(
        "--delay", "-d",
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
        "--force", "-f",
        action="store_true",
        help="Reprocess files even if output already exists",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Optional LiteLLM API key override",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Optional LiteLLM base URL override",
    )
    
    args = parser.parse_args()
    
    # Configure logging
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    
    # Validate input paths
    missing_paths = [p for p in args.input_paths if not p.exists()]
    if missing_paths:
        for missing_path in missing_paths:
            logger.error("Input path does not exist: %s", missing_path)
        return 1
    
    # Setup signal handlers for graceful shutdown
    reset_shutdown_requested()
    setup_signal_handlers(logger)
    
    try:
        processed, skipped, errors = asyncio.run(
            process_files_async(
                input_paths=args.input_paths,
                prompt_file=args.prompt,
                model=args.model,
                delay=args.delay,
                delay_after_request=args.delay_after_request,
                dry_run=args.dry_run,
                skip_existing=not args.force,
                api_key=args.api_key,
                base_url=args.base_url,
            )
        )
        
        if not args.dry_run:
            print(f"\n=== Complete ===")
            print(f"Processed: {processed}")
            print(f"Skipped:   {skipped}")
            print(f"Errors:    {errors}")
        
        return 1 if errors > 0 else 0
        
    except FileNotFoundError as e:
        logger.error(str(e))
        return 1
    except ValueError as e:
        logger.error(str(e))
        return 1
    except KeyboardInterrupt:
        logger.info("\nInterrupted by user")
        return 130


if __name__ == "__main__":
    sys.exit(main())
