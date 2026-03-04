"""Process split markdown files using OpenRouter API with concurrent requests.

This script reads split markdown chunks from arXiv papers and sends them
to the OpenRouter API for LLM processing (e.g., extraction, summarization).

Features:
    - Concurrent requests for faster processing
    - Automatic resume: skips files that already have output
    - Graceful interruption: Ctrl+C waits for in-flight requests to complete

Usage:
    python scripts/pipeline/s04_llm_inference/run_openrouter_inference.py processed_data/1-100 --prompt prompt.md
    python scripts/pipeline/s04_llm_inference/run_openrouter_inference.py processed_data/1-100 --prompt prompt.md --dry-run
    python scripts/pipeline/s04_llm_inference/run_openrouter_inference.py processed_data/401-500 --prompt prompt.md --concurrency 18
"""
import argparse
import asyncio
import json
import logging
import os
import signal
import sys
import time
from pathlib import Path
from typing import Iterator, Optional

import httpx
from dotenv import load_dotenv
from openai import AsyncOpenAI, RateLimitError, APIStatusError, APIConnectionError

# Allow running this file directly without requiring PYTHONPATH tweaks.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from llm_io.model_paths import llm_output_path_for_split

# Load environment variables
load_dotenv()

# Default configuration
# Old OpenRouter default:
# DEFAULT_MODEL = "stepfun/step-3.5-flash:free"
DEFAULT_MODEL = "GLM-5"
DEFAULT_PROMPT_FILE = "NEW.md"
DEFAULT_DELAY_SECONDS = 15  # Delay between starting requests (rate limit protection)
DEFAULT_DELAY_AFTER_REQUEST = 5.0  # Delay after a request finishes before starting next
DEFAULT_CONCURRENCY = 3  # Number of concurrent requests
MAX_RETRIES = 3
INITIAL_RETRY_DELAY = 10.0  # Seconds

logger = logging.getLogger(__name__)

# Global flag for graceful shutdown
shutdown_requested = False


class HeaderLoggingTransport(httpx.AsyncHTTPTransport):
    """Custom transport that logs response headers for 429 responses."""

    async def handle_async_request(self, request):
        response = await super().handle_async_request(request)
        if response.status_code == 429:
            logger.warning(f"429 Response headers: {dict(response.headers)}")
            retry_after = response.headers.get("retry-after") or response.headers.get("Retry-After")
            if retry_after:
                logger.warning(f"  -> Retry-After header: {retry_after}")
        return response


def get_client() -> AsyncOpenAI:
    """Create LLM client using OpenAI SDK.

    Configurable via environment variables:
        LLM_BASE_URL: API base URL (default: Z.AI Coding API)
        LLM_API_KEY:  API key (falls back to OPENROUTER_API_KEY)
    """
    api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError(
            "LLM_API_KEY (or OPENROUTER_API_KEY) not found in environment. "
            "Please add it to your .env file."
        )

    base_url = os.getenv("LLM_BASE_URL", "https://api.z.ai/api/coding/paas/v4")
    # Old OpenRouter settings:
    # base_url = "https://openrouter.ai/api/v1"
    # api_key  = os.getenv("OPENROUTER_API_KEY")

    # Use custom httpx client with header logging transport
    http_client = httpx.AsyncClient(
        transport=HeaderLoggingTransport(),
        timeout=httpx.Timeout(1200.0, connect=30.0),  # 10 min total, 30s connect
    )

    return AsyncOpenAI(
        base_url=base_url,
        api_key=api_key,
        max_retries=0,  # Disable built-in retries so we can handle them
        http_client=http_client,
    )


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


async def send_to_openrouter(
    client: AsyncOpenAI,
    content: str,
    system_prompt: str,
    model: str,
) -> dict:
    """Send a markdown chunk to the LLM API with retry logic.
    
    Returns the raw completion object as a dictionary (via model_dump).
    Uses exponential backoff for rate limit errors.
    """
    retry_delay = INITIAL_RETRY_DELAY
    
    for attempt in range(MAX_RETRIES):
        try:
            completion = await client.chat.completions.create(
                extra_headers={
                    "HTTP-Referer": "https://github.com/arxiv-coding-agent",
                    "X-Title": "ArXiv Coding Agent",
                },
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": content},
                ],
                # OpenRouter reasoning parameter:
                # extra_body={"reasoning": {"enabled": True}},
                # Z.AI thinking parameter:
                extra_body={"thinking": {"type": "enabled"}},
            )
            
            return completion.model_dump()
            
        except RateLimitError as e:
            retry_after = None
            if hasattr(e, 'response') and hasattr(e.response, 'headers'):
                retry_after = e.response.headers.get('retry-after') or e.response.headers.get('Retry-After')
            if attempt < MAX_RETRIES - 1:
                retry_info = f" (Retry-After: {retry_after})" if retry_after else ""
                logger.warning(
                    "Rate limited (attempt %d/%d). Waiting %.1fs...%s",
                    attempt + 1, MAX_RETRIES, retry_delay, retry_info
                )
                await asyncio.sleep(retry_delay)
                retry_delay *= 2  # Exponential backoff
            else:
                raise
                
        except APIStatusError as e:
            if attempt < MAX_RETRIES - 1 and e.status_code >= 500:
                logger.warning(
                    "API error %d (attempt %d/%d). Retrying in %.1fs...",
                    e.status_code, attempt + 1, MAX_RETRIES, retry_delay
                )
                await asyncio.sleep(retry_delay)
                retry_delay *= 2
            else:
                raise
                
        except APIConnectionError as e:
            if attempt < MAX_RETRIES - 1:
                logger.warning(
                    "Connection/Timeout error: %s (attempt %d/%d). Retrying in %.1fs...",
                    str(e), attempt + 1, MAX_RETRIES, retry_delay
                )
                await asyncio.sleep(retry_delay)
                retry_delay *= 2
            else:
                raise
                
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                logger.warning(
                    "Unexpected error: %s (attempt %d/%d). Retrying in %.1fs...",
                    str(e), attempt + 1, MAX_RETRIES, retry_delay
                )
                await asyncio.sleep(retry_delay)
                retry_delay *= 2
            else:
                raise


async def process_single_file(
    client: AsyncOpenAI,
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
    global shutdown_requested
    
    async with semaphore:
        if shutdown_requested:
            return False, "Shutdown requested"
        
        logger.info("[%d/%d] Processing: %s", idx, total, split_file)
        
        try:
            # Read input
            content = split_file.read_text(encoding="utf-8")

            # Send to API and track time
            start_time = time.monotonic()
            raw_completion = await send_to_openrouter(client, content, system_prompt, model)

            # Save raw completion with source metadata
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_data = {
                "source_file": str(split_file),
                "raw_completion": raw_completion,
            }
            output_path.write_text(
                json.dumps(output_data, indent=2, ensure_ascii=False),
                encoding="utf-8"
            )
            elapsed = time.monotonic() - start_time

            # Log useful summary
            usage = raw_completion.get("usage")
            token_info = ""
            if usage:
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
    delay_after_request: float = DEFAULT_DELAY_AFTER_REQUEST,
    concurrency: int = DEFAULT_CONCURRENCY,
    dry_run: bool = False,
    skip_existing: bool = True,
) -> tuple[int, int, int]:
    """Process all split markdown files with concurrency.
    
    Returns (processed_count, skipped_count, error_count).
    """
    global shutdown_requested
    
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
    client = get_client()
    
    # Create semaphore for concurrency control
    semaphore = asyncio.Semaphore(concurrency)
    
    # Process files with controlled concurrency
    processed = 0
    errors = 0
    total = len(split_files)
    
    # Create tasks with staggered start to avoid burst
    tasks: list[asyncio.Task] = []
    
    for i, (idx, split_file, output_path) in enumerate(files_to_process):
        if shutdown_requested:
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


def setup_signal_handlers():
    """Setup graceful shutdown on SIGINT/SIGTERM."""
    global shutdown_requested
    
    def signal_handler(signum, frame):
        global shutdown_requested
        if shutdown_requested:
            logger.warning("Force quit! (press Ctrl+C again for immediate exit)")
            sys.exit(1)
        logger.info("\nShutdown requested. Waiting for in-flight requests to complete...")
        logger.info("(Press Ctrl+C again to force quit)")
        shutdown_requested = True
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Process split markdown files using OpenRouter API.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Process all papers with concurrent requests
    python scripts/pipeline/s04_llm_inference/run_openrouter_inference.py processed_data/1-100 --prompt prompt.md
    
    # Use 10 concurrent requests
    python scripts/pipeline/s04_llm_inference/run_openrouter_inference.py processed_data/1-100 --prompt prompt.md -c 10
    
    # Dry run to see what would be processed
    python scripts/pipeline/s04_llm_inference/run_openrouter_inference.py processed_data/1-100 --prompt prompt.md --dry-run
    
    # Process single paper directory
    python scripts/pipeline/s04_llm_inference/run_openrouter_inference.py processed_data/1-100/2012.40044 --prompt prompt.md

    # Process multiple specific split files in one run
    python scripts/pipeline/s04_llm_inference/run_openrouter_inference.py \\
        processed_data/.../split/2012.40082_part_001.md \\
        processed_data/.../split/2012.40040_part_007.md --prompt prompt.md --force
    
    # Use different model with verbose output
    python scripts/pipeline/s04_llm_inference/run_openrouter_inference.py processed_data/1-100 --prompt prompt.md \\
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
        help=f"OpenRouter model to use (default: {DEFAULT_MODEL})",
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
    setup_signal_handlers()
    
    try:
        processed, skipped, errors = asyncio.run(
            process_files_async(
                input_paths=args.input_paths,
                prompt_file=args.prompt,
                model=args.model,
                delay=args.delay,
                delay_after_request=args.delay_after_request,
                concurrency=args.concurrency,
                dry_run=args.dry_run,
                skip_existing=not args.force,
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
