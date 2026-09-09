"""Extract statements from split markdown files with an LLM.

Each request sends the full split markdown chunk plus the extraction prompt and
writes the normalized completion payload to the corresponding ``llm_output``
part JSON. This stage owns extraction only; reference-audit runners read these
payloads later and must not change the extraction artifact in place.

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
import hashlib
import logging
import sys
import time
from pathlib import Path
from typing import Optional

from doc_processing.extraction.contracts import DEFAULT_EXTRACTION_PROMPT_FILE
from doc_processing.extraction.normalization import (
    as_normalized_extraction_payload,
    normalize_extraction_completion,
)
from doc_processing.llm_io.client_config import get_client
from doc_processing.llm_io.jobs import load_prompt_file, run_llm_jobs
from doc_processing.llm_io.litellm_client import send_llm_request

from ..config import ResearchLlmSettings
from ..llm_artifacts.model_paths import llm_output_path_for_split
from .runner_helpers import (
    PathOutputJob,
    collect_unique_paths,
    configure_cli_logging,
    find_split_files,  # noqa: F401 - re-exported for existing imports
    log_llm_result_summary,
    partition_existing_outputs,
    publish_resumable_json,
    print_dry_run_report,
    resumable_json_is_complete,
    setup_runner_signal_handlers,
    validate_input_paths,
)
from .shutdown import is_shutdown_requested

# ── Research-pipeline defaults ─────────────────────────────────────────
DEFAULT_MODEL = "GLM-5"
DEFAULT_PROMPT_FILE = DEFAULT_EXTRACTION_PROMPT_FILE
DEFAULT_DELAY_SECONDS = 15.0
DEFAULT_DELAY_AFTER_REQUEST = 5.0
DEFAULT_CONCURRENCY = 3

logger = logging.getLogger(__name__)

FileJob = PathOutputJob


async def _process_single_file_body(
    client,
    split_file: Path,
    output_path: Path,
    system_prompt: str,
    model: str,
    idx: int,
    total: int,
    resume_identity: dict[str, object],
) -> tuple[bool, Optional[str]]:
    """Run one extraction request and persist the normalized completion payload."""
    logger.info("[%d/%d] Processing: %s", idx, total, split_file)

    source_bytes = split_file.read_bytes()
    content = source_bytes.decode("utf-8")
    source_sha256 = hashlib.sha256(source_bytes).hexdigest()

    start_time = time.monotonic()
    completion = await send_llm_request(
        client,
        content,
        system_prompt,
        model,
    )
    normalized_output = normalize_extraction_completion(split_file, completion)

    # The normalization layer is the redaction/safety boundary for persisted
    # completions; this runner does not inspect or rewrite model text.
    publish_resumable_json(
        output_path,
        normalized_output,
        source_path=split_file,
        source_sha256=source_sha256,
        identity=resume_identity,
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

    return True, None


async def process_files_async(
    input_paths: list[Path],
    prompt_file: Path,
    model: str = DEFAULT_MODEL,
    delay: float = DEFAULT_DELAY_SECONDS,
    delay_after_request: float = DEFAULT_DELAY_AFTER_REQUEST,
    concurrency: int = DEFAULT_CONCURRENCY,
    dry_run: bool = False,
    skip_existing: bool = True,
    api_key: str | None = None,
    base_url: str | None = None,
    llm_retries_after_initial: int | None = None,
) -> tuple[int, int, int]:
    """Process split markdown files through the extraction job contract.

    Only schema-valid outputs whose resume manifests match the current source,
    model, and prompt are complete unless ``force`` is passed by the CLI. Returns
    ``(processed_count, skipped_count, error_count)``.
    """
    settings = (
        ResearchLlmSettings()
        if llm_retries_after_initial is None
        else ResearchLlmSettings(llm_retries_after_initial=llm_retries_after_initial)
    )
    system_prompt = load_prompt_file(prompt_file)

    logger.info("Using prompt from: %s (%d chars)", prompt_file, len(system_prompt))

    # Find all files to process across provided paths
    split_files = collect_unique_paths(input_paths, find_split_files)
    if not split_files:
        joined_paths = ", ".join(str(p) for p in input_paths)
        logger.error("No split markdown files found under: %s", joined_paths)
        return 0, 0, 0

    logger.info("Found %d split files to check", len(split_files))

    resume_identity: dict[str, object] = {
        "artifact_kind": "statement_extraction",
        "model": model,
        "prompt_sha256": hashlib.sha256(system_prompt.encode("utf-8")).hexdigest(),
        "base_url": base_url,
    }

    def output_is_complete(source_path: Path, output_path: Path) -> bool:
        def validate(payload: object) -> bool:
            if not isinstance(payload, dict):
                return False
            try:
                normalized = as_normalized_extraction_payload(payload)
            except ValueError:
                return False
            return normalized["source_file"] == str(source_path)

        return resumable_json_is_complete(
            source_path,
            output_path,
            identity=resume_identity,
            validate_payload=validate,
        )

    files_to_process, skipped = partition_existing_outputs(
        split_files,
        lambda split_file: llm_output_path_for_split(split_file, model),
        skip_existing=skip_existing,
        is_complete=output_is_complete,
        logger=logger,
        skip_log_message="Skipping (validated output complete): %s",
    )

    logger.info(
        "Files to process: %d (skipping %d existing)", len(files_to_process), skipped
    )

    if dry_run:
        print_dry_run_report(
            [
                f"Total files found: {len(split_files)}",
                f"Already processed: {skipped}",
                f"Would process: {len(files_to_process)}",
                f"Concurrency: {concurrency}",
            ],
            files_to_process,
            preview_formatter=lambda job: f"  [{job[0]}] {job[1]}",
        )
        return len(files_to_process), skipped, 0

    if not files_to_process:
        logger.info("All files already processed!")
        return 0, skipped, 0

    # Initialize client
    client = get_client(
        api_key=api_key,
        base_url=base_url,
        retries_after_initial=settings.llm_retries_after_initial,
    )

    # Process files with controlled concurrency
    processed = 0
    errors = 0
    total = len(split_files)

    async def run_file_job(
        job: FileJob, _position: int, _scheduled_total: int
    ) -> tuple[bool, Optional[str]]:
        idx, split_file, output_path = job
        return await _process_single_file_body(
            client,
            split_file,
            output_path,
            system_prompt,
            model,
            idx,
            total,
            resume_identity,
        )

    results = await run_llm_jobs(
        files_to_process,
        run_file_job,
        concurrency=concurrency,
        delay_between_starts=delay,
        delay_after_success=delay_after_request,
        stop_requested=is_shutdown_requested,
    )

    log_llm_result_summary(
        logger,
        results_count=len(results),
        scheduled_count=len(files_to_process),
        result_log_template="Processing %d task results...",
    )

    for result in results:
        if result.succeeded:
            assert result.value is not None
            success, error_msg = result.value
            if success:
                processed += 1
            elif error_msg != "Shutdown requested":
                errors += 1
            continue
        if result.error != "Shutdown requested":
            errors += 1
            logger.error("Task failed with exception: %s", result.error)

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
        help=f"Model to use via LiteLLM (default: {DEFAULT_MODEL})",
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
        help="Reprocess files even if output already exists",
    )
    parser.add_argument(
        "-v",
        "--verbose",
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

    parser.add_argument(
        "--llm-retries-after-initial",
        type=int,
        choices=range(11),
        default=None,
        help="Retries after the initial request (environment/.env default: 2)",
    )

    args = parser.parse_args()

    configure_cli_logging(verbose=args.verbose)

    if not validate_input_paths(args.input_paths, logger):
        return 1

    setup_runner_signal_handlers(logger)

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
                llm_retries_after_initial=args.llm_retries_after_initial,
            )
        )

        if not args.dry_run:
            print("\n=== Complete ===")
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
