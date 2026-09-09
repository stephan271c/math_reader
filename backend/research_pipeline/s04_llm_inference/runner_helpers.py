"""Shared filesystem and CLI policies for the LLM inference runners.

These helpers define how runners discover input artifacts, skip existing
outputs, present dry runs, and share cooperative shutdown behavior. They do not
parse or mutate extraction/audit payload contents.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any
from typing import TypeVar

from .shutdown import reset_shutdown_requested, setup_signal_handlers

PART_FILE_RE = re.compile(r".+_part_\d+\.json$", re.IGNORECASE)

PathOutputJob = tuple[int, Path, Path]
PreviewT = TypeVar("PreviewT")
RESUME_MANIFEST_SCHEMA_VERSION = "research-llm-resume-v1"


def collect_unique_paths(
    input_paths: Sequence[Path],
    path_finder: Callable[[Path], Iterable[Path]],
) -> list[Path]:
    """Collect unique paths across multiple input roots with stable sorting."""
    seen: set[Path] = set()
    collected: list[Path] = []

    for input_path in input_paths:
        for path in path_finder(input_path):
            canonical = path.resolve(strict=False)
            if canonical in seen:
                continue
            seen.add(canonical)
            collected.append(path)

    return sorted(collected)


def find_split_files(input_path: Path) -> Iterator[Path]:
    """Yield split markdown files from explicit files or scanned directories."""
    if input_path.is_file():
        if "_part_" in input_path.name and input_path.suffix == ".md":
            yield input_path
        return

    yield from sorted(input_path.rglob("split/*_part_*.md"))


def find_source_part_files(input_path: Path, source_model: str) -> Iterator[Path]:
    """Yield explicit part JSON files or scanned files for the source model."""
    if input_path.is_file():
        if input_path.suffix.lower() == ".json" and PART_FILE_RE.fullmatch(
            input_path.name
        ):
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


def collect_source_part_files(
    input_paths: Sequence[Path], source_model: str
) -> list[Path]:
    """Collect unique source part JSON files across multiple input paths."""
    return collect_unique_paths(
        input_paths, lambda input_path: find_source_part_files(input_path, source_model)
    )


def partition_existing_outputs(
    source_paths: Sequence[Path],
    output_path_for_source: Callable[[Path], Path],
    *,
    skip_existing: bool,
    is_complete: Callable[[Path, Path], bool],
    logger: logging.Logger,
    skip_log_message: str,
) -> tuple[list[PathOutputJob], int]:
    """Build indexed jobs, skipping only outputs that pass their full contract."""
    jobs: list[PathOutputJob] = []
    skipped = 0

    for idx, source_path in enumerate(source_paths, 1):
        output_path = output_path_for_source(source_path)
        if skip_existing and is_complete(source_path, output_path):
            logger.debug(skip_log_message, source_path)
            skipped += 1
            continue
        jobs.append((idx, source_path, output_path))

    return jobs, skipped


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resume_manifest_path(output_path: Path) -> Path:
    return output_path.with_name(f"{output_path.name}.resume.json")


def atomic_write_json(path: Path, payload: Any) -> None:
    """Publish JSON by replacing a same-directory temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def publish_resumable_json(
    output_path: Path,
    payload: Any,
    *,
    source_path: Path,
    source_sha256: str,
    identity: dict[str, Any],
) -> None:
    """Publish output and retained consumed-source provenance atomically per file.

    ``source_sha256`` must be captured from the bytes used to produce ``payload``.
    The source path is deliberately not reread here: if it changes during model
    work, the retained digest makes the published artifact fail the next resume
    completeness check instead of certifying the newer, unprocessed bytes.
    """
    atomic_write_json(output_path, payload)
    manifest = {
        "schema_version": RESUME_MANIFEST_SCHEMA_VERSION,
        "source_file": str(source_path.resolve()),
        "source_sha256": source_sha256,
        "output_sha256": sha256_file(output_path),
        "identity": identity,
    }
    atomic_write_json(resume_manifest_path(output_path), manifest)


def resumable_json_is_complete(
    source_path: Path,
    output_path: Path,
    *,
    identity: dict[str, Any],
    validate_payload: Callable[[Any], bool],
    current_source_sha256: str | None = None,
) -> bool:
    """Return whether output, manifest, source, and config still agree."""
    manifest_path = resume_manifest_path(output_path)
    if not output_path.is_file() or not manifest_path.is_file():
        return False
    try:
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            return False
        return (
            manifest.get("schema_version") == RESUME_MANIFEST_SCHEMA_VERSION
            and manifest.get("source_file") == str(source_path.resolve())
            and manifest.get("source_sha256")
            == (
                current_source_sha256
                if current_source_sha256 is not None
                else sha256_file(source_path)
            )
            and manifest.get("output_sha256") == sha256_file(output_path)
            and manifest.get("identity") == identity
            and validate_payload(payload)
        )
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False


def print_dry_run_report(
    summary_lines: Sequence[str],
    preview_items: Sequence[PreviewT],
    *,
    preview_formatter: Callable[[PreviewT], str],
    preview_limit: int = 20,
) -> None:
    """Print the common dry-run report frame and preview overflow line."""
    print("\n=== DRY RUN ===")
    for line in summary_lines:
        print(line)
    print()
    for item in preview_items[:preview_limit]:
        print(preview_formatter(item))
    if len(preview_items) > preview_limit:
        print(f"  ... and {len(preview_items) - preview_limit} more")


def configure_cli_logging(*, verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )


def validate_input_paths(input_paths: Sequence[Path], logger: logging.Logger) -> bool:
    missing_paths = [path for path in input_paths if not path.exists()]
    if not missing_paths:
        return True

    for missing_path in missing_paths:
        logger.error("Input path does not exist: %s", missing_path)
    return False


def setup_runner_signal_handlers(logger: logging.Logger) -> None:
    reset_shutdown_requested()
    setup_signal_handlers(logger)


def log_llm_result_summary(
    logger: logging.Logger,
    *,
    results_count: int,
    scheduled_count: int,
    result_log_template: str,
) -> None:
    if results_count < scheduled_count:
        logger.info("Shutdown requested, stopping new task creation...")

    if results_count:
        logger.info(result_log_template, results_count)


__all__ = [
    "PathOutputJob",
    "atomic_write_json",
    "collect_source_part_files",
    "collect_unique_paths",
    "configure_cli_logging",
    "find_source_part_files",
    "find_split_files",
    "log_llm_result_summary",
    "partition_existing_outputs",
    "publish_resumable_json",
    "print_dry_run_report",
    "resumable_json_is_complete",
    "resume_manifest_path",
    "sha256_file",
    "setup_runner_signal_handlers",
    "validate_input_paths",
]
