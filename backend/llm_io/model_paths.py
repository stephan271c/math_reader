from __future__ import annotations

import re
from pathlib import Path

PART_FILE_RE = re.compile(r"^(?P<paper_id>.+)_part_\d+$", re.IGNORECASE)


def sanitize_model_name(model: str) -> str:
    """Convert a model identifier to a filesystem-safe directory name."""
    return model.replace("/", "_")


def extract_paper_id_from_part_stem(part_stem: str) -> str:
    """Extract the paper id from a split/output part stem."""
    match = PART_FILE_RE.fullmatch(part_stem)
    if match is None:
        raise ValueError(f"Unsupported part file stem: {part_stem}")
    return match.group("paper_id")


def extract_paper_id_from_part_path(part_path: Path) -> str:
    """Extract the paper id from a split/output part path."""
    return extract_paper_id_from_part_stem(part_path.stem)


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


def build_paper_dir(processed_dir: Path, paper_id: str, bucket: str | None = None) -> Path:
    """Build a flat paper directory path from a processed root or bucket directory."""
    existing = find_paper_dir(processed_dir, paper_id)
    if existing is not None:
        return existing

    if bucket and processed_dir.name != bucket:
        return processed_dir / bucket / paper_id
    return processed_dir / paper_id


def llm_output_dir_for_paper_dir(paper_dir: Path) -> Path:
    """Return the llm_output directory for a flat paper directory."""
    return paper_dir / "llm_output"


def llm_model_dir_for_paper_dir(paper_dir: Path, model: str) -> Path:
    """Return a model directory under a paper's llm_output directory."""
    return llm_output_dir_for_paper_dir(paper_dir) / sanitize_model_name(model)


def find_llm_output_dir(processed_dir: Path, paper_id: str) -> Path | None:
    """Find the llm_output directory for a paper from a processed root or bucket."""
    paper_dir = find_paper_dir(processed_dir, paper_id)
    if paper_dir is None:
        return None
    llm_output_dir = llm_output_dir_for_paper_dir(paper_dir)
    return llm_output_dir if llm_output_dir.is_dir() else None


def find_llm_model_dir(processed_dir: Path, paper_id: str, model: str) -> Path | None:
    """Find a model directory for a paper from a processed root or bucket."""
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
    """Build a default report path under the paper's llm_output directory."""
    paper_dir = build_paper_dir(processed_dir, paper_id, bucket=bucket)
    return llm_output_dir_for_paper_dir(paper_dir) / report_name


def llm_output_path_for_split(split_file: Path, model: str, output_model: str | None = None) -> Path:
    """Build the output JSON path for a flat-layout split markdown file and model."""
    split_dir = split_file.parent
    if split_dir.name != "split":
        raise ValueError(f"Split file must live under a split/ directory: {split_file}")

    paper_dir = split_dir.parent
    paper_id = extract_paper_id_from_part_path(split_file)
    if paper_dir.name != paper_id:
        raise ValueError(
            f"Split file paper id {paper_id!r} does not match parent paper directory {paper_dir.name!r}"
        )

    selected_model = output_model if output_model else model
    output_dir = llm_model_dir_for_paper_dir(paper_dir, selected_model)
    return output_dir / f"{split_file.stem}.json"


def llm_output_path_for_reference_audit(source_part_file: Path, output_model: str) -> Path:
    """Build the audit output path for a source part JSON file."""
    llm_output_dir = source_part_file.parent.parent
    output_dir = llm_output_dir / sanitize_model_name(output_model)
    return output_dir / f"{source_part_file.stem}.reference_audit.json"
