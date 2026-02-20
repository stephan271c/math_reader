#!/usr/bin/env python3
"""
Async batch processor for sending markdown files to the NVIDIA Kimi K2.5 API.

Usage:
    uv run python nvidia.py processed_data/1-100/
    uv run python nvidia.py processed_data/1-100/ --concurrency 10
"""

import os
import sys
import json
import asyncio
import argparse
from pathlib import Path

import aiohttp
from dotenv import load_dotenv

load_dotenv()

# ── Configuration ────────────────────────────────────────────────────────────
MAX_CONCURRENCY = 5              # Max concurrent API requests
MODEL = "moonshotai/kimi-k2.5"
OUTPUT_DIR_NAME = "kimi-2.5"     # Subdirectory name under llm_output/
SYSTEM_PROMPT_FILE = "NEW.md"
INVOKE_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
MAX_TOKENS = 131072
# ─────────────────────────────────────────────────────────────────────────────


def read_file(filepath: str) -> str:
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read().strip()


def discover_tasks(base_dir: str) -> list[dict]:
    """
    Walk the base directory, find all split/*.md files,
    and return a sorted list of task dicts with input/output paths.
    """
    base_path = Path(base_dir)
    tasks = []

    for split_dir in sorted(base_path.rglob("split")):
        if not split_dir.is_dir():
            continue

        item_dir = split_dir.parent
        output_dir = item_dir / "llm_output" / OUTPUT_DIR_NAME

        for md_file in sorted(split_dir.glob("*.md")):
            output_file = output_dir / md_file.with_suffix(".json").name
            tasks.append({
                "input_path": md_file,
                "output_path": output_file,
                "output_dir": output_dir,
            })

    return tasks


async def process_file(
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    task: dict,
    system_prompt: str,
    headers: dict,
    task_index: int,
    total_tasks: int,
) -> None:
    """Process a single markdown file: send to API & save JSON output."""

    input_path: Path = task["input_path"]
    output_path: Path = task["output_path"]
    output_dir: Path = task["output_dir"]

    # Skip if output already exists and is non-empty
    if output_path.exists() and output_path.stat().st_size > 0:
        print(f"[{task_index}/{total_tasks}] Skipping {input_path.name} — output exists")
        return

    user_content = read_file(str(input_path))

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [{"type": "text", "text": user_content}],
            },
        ],
        "max_tokens": MAX_TOKENS,
        "temperature": 1.00,
        "top_p": 1.00,
        "stream": True,
        "chat_template_kwargs": {"thinking": True},
    }

    async with semaphore:
        print(f"[{task_index}/{total_tasks}] Processing {input_path.name} ...")
        full_content = ""
        full_reasoning = ""
        final_usage = None

        try:
            async with session.post(
                INVOKE_URL, headers=headers, json=payload
            ) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    print(
                        f"[{task_index}/{total_tasks}] ERROR {resp.status} "
                        f"for {input_path.name}: {body[:300]}"
                    )
                    return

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

        except Exception as e:
            print(f"[{task_index}/{total_tasks}] ERROR for {input_path.name}: {e}")
            return

        # Build output JSON
        output_data = {
            "source_file": str(input_path),
            "model": MODEL,
            "reasoning": full_reasoning,
            "output": full_content,
        }
        if final_usage:
            output_data["usage"] = final_usage

        # Write output
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)

        token_info = ""
        if final_usage:
            pt = final_usage.get("prompt_tokens", "?")
            ct = final_usage.get("completion_tokens", "?")
            token_info = f" (prompt: {pt}, completion: {ct})"

        print(
            f"[{task_index}/{total_tasks}] Done {input_path.name} → "
            f"{output_path.name}{token_info}"
        )


async def main(base_dir: str, concurrency: int) -> None:
    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key:
        print("Error: NVIDIA_API_KEY not set in environment / .env")
        sys.exit(1)

    system_prompt_path = Path(SYSTEM_PROMPT_FILE)
    if not system_prompt_path.exists():
        print(f"Error: System prompt file not found: {system_prompt_path.resolve()}")
        sys.exit(1)
    system_prompt = read_file(str(system_prompt_path))

    # Discover all tasks
    tasks = discover_tasks(base_dir)
    if not tasks:
        print(f"No .md files found under split/ directories in {base_dir}")
        sys.exit(0)

    print(f"Found {len(tasks)} files to process (concurrency={concurrency})")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "text/event-stream",
    }

    semaphore = asyncio.Semaphore(concurrency)

    async with aiohttp.ClientSession() as session:
        coros = [
            process_file(
                session, semaphore, task, system_prompt, headers,
                idx + 1, len(tasks),
            )
            for idx, task in enumerate(tasks)
        ]
        await asyncio.gather(*coros)

    print("\nAll done!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Batch-process .md files through NVIDIA Kimi K2.5 API"
    )
    parser.add_argument(
        "directory",
        help="Base directory to scan (e.g. processed_data/1-100/)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=MAX_CONCURRENCY,
        help=f"Max concurrent requests (default: {MAX_CONCURRENCY})",
    )
    args = parser.parse_args()
    asyncio.run(main(args.directory, args.concurrency))
