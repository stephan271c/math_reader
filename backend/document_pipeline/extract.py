from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path
from typing import Any

from backend.llm_io.openrouter import (
    DEFAULT_CONCURRENCY,
    DEFAULT_DELAY_AFTER_REQUEST,
    DEFAULT_DELAY_SECONDS,
    DEFAULT_PROMPT_FILE,
    get_client,
    reset_shutdown_requested,
    setup_signal_handlers,
)
from backend.research_pipeline.s04_llm_inference.run_openrouter_inference import DEFAULT_MODEL, process_single_file
from backend.research_pipeline.s05_postprocess.parse_llm_response_json import process_file

from .contracts import ExtractionConfig
from .manifest import record_stage
from .paths import DocumentWorkspace

logger = logging.getLogger(__name__)


def _iter_chunk_files(workspace: DocumentWorkspace) -> list[Path]:
    return sorted(path for path in workspace.chunks_dir.glob("*.md") if path.is_file())


def _raw_output_path(workspace: DocumentWorkspace, model: str, chunk_file: Path) -> Path:
    return workspace.llm_raw_dir(model) / f"{chunk_file.stem}.json"


def _normalized_output_path(workspace: DocumentWorkspace, model: str, raw_file: Path) -> Path:
    return workspace.llm_normalized_dir(model) / raw_file.name


async def _run_openrouter_raw(
    workspace: DocumentWorkspace,
    config: ExtractionConfig,
) -> dict[str, int]:
    prompt_path = Path(config.prompt_file)
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")

    system_prompt = prompt_path.read_text(encoding="utf-8").strip()
    if not system_prompt:
        raise ValueError(f"Prompt file is empty: {prompt_path}")

    chunk_files = _iter_chunk_files(workspace)
    if not chunk_files:
        raise FileNotFoundError(f"No chunk files found in {workspace.chunks_dir}")

    raw_dir = workspace.llm_raw_dir(config.model)
    raw_dir.mkdir(parents=True, exist_ok=True)

    files_to_process: list[tuple[int, Path, Path]] = []
    skipped = 0
    for idx, chunk_file in enumerate(chunk_files, start=1):
        output_path = _raw_output_path(workspace, config.model, chunk_file)
        if config.skip_existing and output_path.exists():
            skipped += 1
            continue
        files_to_process.append((idx, chunk_file, output_path))

    if not files_to_process:
        return {"processed": 0, "skipped": skipped, "errors": 0}

    setup_signal_handlers(logger)
    reset_shutdown_requested()
    client = get_client()
    semaphore = asyncio.Semaphore(max(1, config.concurrency))
    tasks = [
        asyncio.create_task(
            process_single_file(
                client=client,
                split_file=chunk_file,
                output_path=output_path,
                system_prompt=system_prompt,
                model=config.model,
                idx=idx,
                total=len(chunk_files),
                semaphore=semaphore,
                delay_after_request=config.delay_after_request,
            )
        )
        for idx, chunk_file, output_path in files_to_process
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    await client.close()

    processed = 0
    errors = 0
    for result in results:
        if isinstance(result, Exception):
            errors += 1
            continue
        success, error_message = result
        if success:
            processed += 1
        elif error_message != "Shutdown requested":
            errors += 1
    return {"processed": processed, "skipped": skipped, "errors": errors}


def normalize_raw_outputs(workspace: DocumentWorkspace, model: str) -> dict[str, int]:
    raw_dir = workspace.llm_raw_dir(model)
    normalized_dir = workspace.llm_normalized_dir(model)
    normalized_dir.mkdir(parents=True, exist_ok=True)

    processed = 0
    for raw_file in sorted(raw_dir.glob("*.json")):
        process_file(raw_file, _normalized_output_path(workspace, model, raw_file))
        processed += 1
    return {"normalized": processed}


def run_extraction(workspace: DocumentWorkspace, config: ExtractionConfig) -> dict[str, Any]:
    workspace.ensure_dirs()
    record_stage(
        workspace,
        "extraction",
        status="running",
        details={"provider": config.provider, "model": config.model},
    )

    provider = config.provider.strip().lower()
    if provider == "openrouter":
        raw_summary = asyncio.run(_run_openrouter_raw(workspace, config))
    elif provider == "fixture":
        raw_summary = {"processed": 0, "skipped": 0, "errors": 0}
    else:
        raise ValueError(f"Unsupported extraction provider: {config.provider}")

    normalized_summary = normalize_raw_outputs(workspace, config.model)
    details = {
        "status": "completed",
        "provider": config.provider,
        "model": config.model,
        "prompt_file": str(config.prompt_file),
        "raw_dir": str(workspace.llm_raw_dir(config.model)),
        "normalized_dir": str(workspace.llm_normalized_dir(config.model)),
        **raw_summary,
        **normalized_summary,
    }
    record_stage(workspace, "extraction", status="completed", details=details)
    return details


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run statement extraction for a document workspace.")
    parser.add_argument("workspace", type=Path, help="Path to an existing document workspace")
    parser.add_argument("--provider", default="openrouter", choices=["openrouter", "fixture"])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--prompt", type=Path, default=Path(DEFAULT_PROMPT_FILE))
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--delay-seconds", type=float, default=DEFAULT_DELAY_SECONDS)
    parser.add_argument("--delay-after-request", type=float, default=DEFAULT_DELAY_AFTER_REQUEST)
    parser.add_argument("--no-skip-existing", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    workspace = DocumentWorkspace(root=args.workspace.resolve(), document_id=args.workspace.name)
    config = ExtractionConfig(
        provider=args.provider,
        model=args.model,
        prompt_file=args.prompt,
        concurrency=args.concurrency,
        delay_seconds=args.delay_seconds,
        delay_after_request=args.delay_after_request,
        skip_existing=not args.no_skip_existing,
    )
    run_extraction(workspace, config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
