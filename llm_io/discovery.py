from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator

PART_FILE_RE = re.compile(r".+_part_\d+\.json$", re.IGNORECASE)


def iter_llm_part_json_files(input_path: Path, include_reports: bool = False) -> Iterator[Path]:
    """Iterate LLM part JSON files.

    Rules:
    - If input_path is a file, yield it when it has a .json suffix.
    - If input_path is a directory, recursively yield only *_part_*.json.
    - If include_reports is True, also include verification_report.json in directory scans.
    """
    if input_path.is_file():
        if input_path.suffix.lower() == ".json":
            yield input_path
        return

    if include_reports:
        candidates = sorted(path for path in input_path.rglob("*.json") if path.is_file())
        for path in candidates:
            if PART_FILE_RE.fullmatch(path.name) or path.name == "verification_report.json":
                yield path
        return

    for path in sorted(input_path.rglob("*_part_*.json")):
        if path.is_file() and PART_FILE_RE.fullmatch(path.name):
            yield path


def discover_paper_ids_from_llm_parts(processed_dir: Path) -> list[str]:
    """Discover paper IDs from paths containing llm_output/*_part_*.json artifacts."""
    paper_ids: set[str] = set()
    for path in iter_llm_part_json_files(processed_dir):
        llm_idx: int | None = None
        for idx, part in enumerate(path.parts):
            if part == "llm_output":
                llm_idx = idx
        if llm_idx is None or llm_idx == 0:
            continue
        paper_ids.add(path.parts[llm_idx - 1])
    return sorted(paper_ids)
