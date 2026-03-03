from __future__ import annotations

from pathlib import Path


def sanitize_model_name(model: str) -> str:
    """Convert a model identifier to a filesystem-safe directory name."""
    return model.replace("/", "_")


def llm_output_path_for_split(split_file: Path, model: str, output_model: str | None = None) -> Path:
    """Build the output JSON path for a split markdown file and model."""
    split_dir = split_file.parent
    paper_dir = split_dir.parent
    selected_model = output_model if output_model else model
    output_dir = paper_dir / "llm_output" / sanitize_model_name(selected_model)
    return output_dir / f"{split_file.stem}.json"
