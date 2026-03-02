"""Process split markdown files using NVIDIA API with concurrent requests.

This script reads split markdown chunks from arXiv papers and sends them
to the NVIDIA API for LLM processing (e.g., extraction, summarization).

Features:
    - Concurrent requests for faster processing
    - Automatic resume: skips files that already have output
    - Graceful interruption: Ctrl+C waits for in-flight requests to complete
    - Streaming support for NVIDIA's SSE-based responses

Usage:
    python scripts/pipeline/s04_llm_inference/run_nvidia_inference.py processed_data/1-100 --prompt NEW.md
    python scripts/pipeline/s04_llm_inference/run_nvidia_inference.py processed_data/1-100 --prompt NEW.md --dry-run
    python scripts/pipeline/s04_llm_inference/run_nvidia_inference.py processed_data/1-100 --prompt NEW.md --concurrency 5
"""
import argparse
import asyncio
import json
import logging
import os
import signal
import sys
from pathlib import Path
from typing import Iterator, Optional

import aiohttp
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Default configuration
DEFAULT_MODEL = "z-ai/glm5"
DEFAULT_PROMPT_FILE = "NEW.md"
DEFAULT_DELAY_SECONDS = 2  # Delay between starting requests (rate limit protection)
DEFAULT_CONCURRENCY = 3  # Number of concurrent requests
MAX_RETRIES = 3
INITIAL_RETRY_DELAY = 1.0  # Seconds
INVOKE_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
MAX_TOKENS = 131072

logger = logging.getLogger(__name__)

# Global flag for graceful shutdown
shutdown_requested = False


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


def sanitize_model_name(model: str) -> str:
    """Convert a model identifier to a filesystem-safe directory name.

    Example: 'moonshotai/kimi-k2.5' -> 'moonshotai_kimi-k2.5'
    """
    return model.replace("/", "_")


def get_output_path(split_file: Path, model: str, existing_model: Optional[str] = None) -> Path:
    """Get the output path for an LLM response.

    For input: .../split/2012.40044_part_001.md  (model='moonshotai/kimi-k2.5')
    Returns:   .../llm_output/moonshotai_kimi-k2.5/2012.40044_part_001.json

    Args:
        split_file: Path to the split markdown file
        model: Model name to use for output folder
        existing_model: If set, check this folder for existing outputs (for resume)
    """
    split_dir = split_file.parent
    paper_dir = split_dir.parent
    # Use existing_model for output path if specified, otherwise use model
    output_model = existing_model if existing_model else model
    output_dir = paper_dir / "llm_output" / sanitize_model_name(output_model)
    return output_dir / f"{split_file.stem}.json"


async def send_to_nvidia(
    session: aiohttp.ClientSession,
    headers: dict,
    content: str,
    system_prompt: str,
    model: str,
) -> dict:
    """Send a markdown chunk to the NVIDIA API with retry logic.

    Uses streaming (SSE) to collect content, reasoning, and usage.
    Uses exponential backoff for rate limit and server errors.
    """
    retry_delay = INITIAL_RETRY_DELAY

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [{"type": "text", "text": content}],
            },
        ],
        "max_tokens": MAX_TOKENS,
        "temperature": 1.00,
        "top_p": 1.00,
        "stream": True,
        "chat_template_kwargs": {"thinking": True},
    }

    for attempt in range(MAX_RETRIES):
        try:
            full_content = ""
            full_reasoning = ""
            final_usage = None

            async with session.post(
                INVOKE_URL, headers=headers, json=payload
            ) as resp:
                if resp.status == 429:
                    retry_after = resp.headers.get("Retry-After") or resp.headers.get("retry-after")
                    if attempt < MAX_RETRIES - 1:
                        retry_info = f" (Retry-After: {retry_after})" if retry_after else ""
                        logger.warning(
                            "Rate limited (attempt %d/%d). Waiting %.1fs...%s",
                            attempt + 1, MAX_RETRIES, retry_delay, retry_info
                        )
                        await asyncio.sleep(retry_delay)
                        retry_delay *= 2
                        continue
                    else:
                        body = await resp.text()
                        raise RuntimeError(f"Rate limited after {MAX_RETRIES} attempts: {body[:300]}")

                if resp.status >= 500:
                    if attempt < MAX_RETRIES - 1:
                        body = await resp.text()
                        logger.warning(
                            "API error %d (attempt %d/%d). Retrying in %.1fs...",
                            resp.status, attempt + 1, MAX_RETRIES, retry_delay
                        )
                        await asyncio.sleep(retry_delay)
                        retry_delay *= 2
                        continue
                    else:
                        body = await resp.text()
                        raise RuntimeError(f"Server error {resp.status} after {MAX_RETRIES} attempts: {body[:300]}")

                if resp.status != 200:
                    body = await resp.text()
                    raise RuntimeError(f"API error {resp.status}: {body[:300]}")

                # Parse SSE stream
                async for raw_line in resp.content:
                    line = raw_line.decode("utf-8").strip()
                    if not line or not line.startswith("data: "):
                        continue
                    data_str = line[6:]
                    if data_str.strip() == "[DONE]":
                        continue
                    try:
                        data = json.loads(data_str)
                        if "usage" in data and data["usage"]:
                            final_usage = data["usage"]
                        choices = data.get("choices", [])
                        if choices:
                            delta = choices[0].get("delta", {})
                            if "content" in delta and delta["content"]:
                                full_content += delta["content"]
                            if "reasoning_content" in delta and delta["reasoning_content"]:
                                full_reasoning += delta["reasoning_content"]
                    except json.JSONDecodeError:
                        pass

            return {
                "model": model,
                "reasoning": full_reasoning,
                "output": full_content,
                "usage": final_usage,
            }

        except aiohttp.ClientError as e:
            if attempt < MAX_RETRIES - 1:
                logger.warning(
                    "Connection error: %s (attempt %d/%d). Retrying in %.1fs...",
                    str(e), attempt + 1, MAX_RETRIES, retry_delay
                )
                await asyncio.sleep(retry_delay)
                retry_delay *= 2
            else:
                raise

        except RuntimeError:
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
    session: aiohttp.ClientSession,
    headers: dict,
    split_file: Path,
    output_path: Path,
    system_prompt: str,
    model: str,
    idx: int,
    total: int,
    semaphore: asyncio.Semaphore,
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

            # Send to API
            result = await send_to_nvidia(session, headers, content, system_prompt, model)

            # Save result with source metadata
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_data = {
                "source_file": str(split_file),
                **result,
            }
            output_path.write_text(
                json.dumps(output_data, indent=2, ensure_ascii=False),
                encoding="utf-8"
            )

            # Log useful summary
            usage = result.get("usage")
            token_info = ""
            if usage:
                pt = usage.get("prompt_tokens", "?")
                ct = usage.get("completion_tokens", "?")
                token_info = f" (prompt: {pt}, completion: {ct})"
            logger.info("  -> Saved: %s%s", output_path, token_info)
            return True, None

        except Exception as e:
            logger.error("  -> Error processing %s: %s", split_file.name, e)
            return False, str(e)


async def process_files_async(
    input_path: Path,
    prompt_file: Path,
    model: str = DEFAULT_MODEL,
    delay: float = DEFAULT_DELAY_SECONDS,
    concurrency: int = DEFAULT_CONCURRENCY,
    dry_run: bool = False,
    skip_existing: bool = True,
    existing_model: Optional[str] = None,
) -> tuple[int, int, int]:
    """Process all split markdown files with concurrency.

    Args:
        existing_model: If set, check this folder for existing outputs (for resume)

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

    # Find all files to process
    split_files = list(find_split_files(input_path))
    if not split_files:
        logger.error("No split markdown files found under: %s", input_path)
        return 0, 0, 0

    logger.info("Found %d split files to check", len(split_files))

    # Filter to files that need processing
    files_to_process: list[tuple[int, Path, Path]] = []
    skipped = 0

    for idx, split_file in enumerate(split_files, 1):
        output_path = get_output_path(split_file, model, existing_model)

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

    # Initialize API key
    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key:
        raise ValueError(
            "NVIDIA_API_KEY not found in environment. "
            "Please add it to your .env file."
        )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "text/event-stream",
    }

    # Create semaphore for concurrency control
    semaphore = asyncio.Semaphore(concurrency)

    # Process files with controlled concurrency
    processed = 0
    errors = 0
    total = len(split_files)

    # Create tasks with staggered start to avoid burst
    tasks: list[asyncio.Task] = []

    async with aiohttp.ClientSession() as session:
        for i, (idx, split_file, output_path) in enumerate(files_to_process):
            if shutdown_requested:
                logger.info("Shutdown requested, stopping new task creation...")
                break

            task = asyncio.create_task(
                process_single_file(
                    session, headers, split_file, output_path, system_prompt,
                    model, idx, total, semaphore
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
        description="Process split markdown files using NVIDIA API.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
    # Process all papers with concurrent requests
    python scripts/pipeline/s04_llm_inference/run_nvidia_inference.py processed_data/1-100 --prompt NEW.md

    # Use 10 concurrent requests
    python scripts/pipeline/s04_llm_inference/run_nvidia_inference.py processed_data/1-100 --prompt NEW.md -c 10

    # Dry run to see what would be processed
    python scripts/pipeline/s04_llm_inference/run_nvidia_inference.py processed_data/1-100 --prompt NEW.md --dry-run

    # Process single paper directory
    python scripts/pipeline/s04_llm_inference/run_nvidia_inference.py processed_data/1-100/2012.40044 --prompt NEW.md

    # Use different model with verbose output
    python scripts/pipeline/s04_llm_inference/run_nvidia_inference.py processed_data/1-100 --prompt NEW.md \\
        --model nvidia/llama-3.1-nemotron-70b-instruct -v
        """,
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help="Path to paper directory or processed_data root",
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
        help=f"Model to use (default: {DEFAULT_MODEL})",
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
        "--existing-model",
        type=str,
        default=None,
        help="Check this model folder for existing outputs (e.g., 'GLM-5' to resume from run_openrouter_inference.py)",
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

    # Validate input path
    if not args.input_path.exists():
        logger.error("Input path does not exist: %s", args.input_path)
        return 1

    # Setup signal handlers for graceful shutdown
    setup_signal_handlers()

    try:
        processed, skipped, errors = asyncio.run(
            process_files_async(
                input_path=args.input_path,
                prompt_file=args.prompt,
                model=args.model,
                delay=args.delay,
                concurrency=args.concurrency,
                dry_run=args.dry_run,
                skip_existing=not args.force,
                existing_model=args.existing_model,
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
