"""Path contracts for research-pipeline LLM artifacts.

Split inputs and JSON outputs are paired by the persisted
``<paper_id>_part_<n>`` stem. Model names are stored as directory names after
slash replacement, so producers and discovery code must share that sanitizer.
"""

from __future__ import annotations

import re
from pathlib import Path

PART_FILE_RE = re.compile(r"^(?P<paper_id>.+)_part_\d+$", re.IGNORECASE)


def sanitize_model_name(model: str) -> str:
    """Convert the provider/model id into the persisted model directory name."""
    return model.replace("/", "_")


def extract_paper_id_from_part(part: str | Path) -> str:
    """Extract the paper id from a persisted part stem or path.

    The stem contract is shared by split markdown files and generated JSON
    outputs; unsupported names fail instead of guessing at paper ids.
    """
    part_stem = part.stem if isinstance(part, Path) else part
    match = PART_FILE_RE.fullmatch(part_stem)
    if match is None:
        raise ValueError(f"Unsupported part file stem: {part_stem}")
    return match.group("paper_id")


def find_paper_dir(processed_dir: Path, paper_id: str) -> Path | None:
    """Find a paper directory from either a processed root or bucket directory."""
    direct = processed_dir / paper_id
    if direct.is_dir():
        return direct

    matches = sorted(
        path for path in processed_dir.glob(f"*/{paper_id}") if path.is_dir()
    )
    if matches:
        return matches[0]
    return None


def find_llm_output_dir(processed_dir: Path, paper_id: str) -> Path | None:
    """Find the persisted llm_output directory for a paper.

    Discovery accepts both bucketed processed roots and older nested OCR
    layouts because existing artifacts were written under both shapes.
    """
    paper_dir = find_paper_dir(processed_dir, paper_id)
    if paper_dir is not None:
        # Some OCR engine outputs repeated the paper id in nested directories.
        # Our LLM scripts wrote outputs beside the OCR-produced paper directory.
        candidates = (
            paper_dir / "llm_output",
            paper_dir / paper_id / "llm_output",
            paper_dir / paper_id / paper_id / "llm_output",
        )
        for llm_output_dir in candidates:
            if llm_output_dir.is_dir():
                return llm_output_dir

    # Fallback for OCR-created layouts that are deeper than the common cases above.
    matches = sorted(
        path
        for path in processed_dir.rglob("llm_output")
        if path.is_dir() and path.parent.name == paper_id
    )
    return matches[0] if matches else None


def find_llm_model_dir(processed_dir: Path, paper_id: str, model: str) -> Path | None:
    """Find the sanitized model artifact directory for a paper."""
    llm_output_dir = find_llm_output_dir(processed_dir, paper_id)
    if llm_output_dir is None:
        return None
    model_dir = llm_output_dir / sanitize_model_name(model)
    return model_dir if model_dir.is_dir() else None


def default_report_path(
    processed_dir: Path,
    paper_id: str,
    report_name: str,
    bucket: str | None = None,
) -> Path:
    """Build the conventional report path under the paper's llm_output directory."""
    paper_dir = find_paper_dir(processed_dir, paper_id)
    if paper_dir is None:
        if bucket and processed_dir.name != bucket:
            paper_dir = processed_dir / bucket / paper_id
        else:
            paper_dir = processed_dir / paper_id
    return paper_dir / "llm_output" / report_name


def llm_output_path_for_split(
    split_file: Path, model: str, output_model: str | None = None
) -> Path:
    """Build the JSON output path paired with a flat-layout split markdown file."""
    split_dir = split_file.parent
    if split_dir.name != "split":
        raise ValueError(f"Split file must live under a split/ directory: {split_file}")

    paper_dir = split_dir.parent
    paper_id = extract_paper_id_from_part(split_file)
    if paper_dir.name != paper_id:
        raise ValueError(
            f"Split file paper id {paper_id!r} does not match parent paper directory {paper_dir.name!r}"
        )

    selected_model = output_model if output_model else model
    output_dir = paper_dir / "llm_output" / sanitize_model_name(selected_model)
    return output_dir / f"{split_file.stem}.json"


def llm_output_path_for_reference_audit(
    source_part_file: Path, output_model: str
) -> Path:
    """Build the reference-audit path beside model outputs.

    Audit files retain the source part stem and append ``.reference_audit`` so
    they can coexist with the original LLM response JSON for the same part.
    """
    llm_output_dir = source_part_file.parent.parent
    output_dir = llm_output_dir / sanitize_model_name(output_model)
    return output_dir / f"{source_part_file.stem}.reference_audit.json"
