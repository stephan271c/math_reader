from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from project_paths import ARTIFACTS_ROOT

from .contracts import IngestionConfig
from .manifest import ensure_manifest, record_stage
from .paths import DocumentWorkspace


def prepare_workspace(
    document_id: str,
    source_pdf: Path,
    *,
    root_dir: Path = ARTIFACTS_ROOT,
) -> DocumentWorkspace:
    workspace = DocumentWorkspace(root=(root_dir / document_id).resolve(), document_id=document_id)
    workspace.ensure_dirs()

    source_pdf = source_pdf.resolve()
    if source_pdf != workspace.input_pdf_path.resolve(strict=False):
        shutil.copy2(source_pdf, workspace.input_pdf_path)

    ensure_manifest(workspace)
    return workspace


def _format_ocr_command(workspace: DocumentWorkspace, command: list[str]) -> list[str]:
    values = {
        "input_pdf": str(workspace.input_pdf_path),
        "output_md": str(workspace.ocr_markdown_path),
        "output_blocks": str(workspace.ocr_blocks_path),
        "workspace": str(workspace.root),
        "document_id": workspace.document_id,
    }
    return [part.format(**values) for part in command]


def _validate_ocr_outputs(workspace: DocumentWorkspace) -> dict[str, Any]:
    if not workspace.ocr_markdown_path.exists():
        raise FileNotFoundError(f"OCR markdown output not found: {workspace.ocr_markdown_path}")
    if not workspace.ocr_blocks_path.exists():
        raise FileNotFoundError(f"OCR blocks output not found: {workspace.ocr_blocks_path}")

    markdown = workspace.ocr_markdown_path.read_text(encoding="utf-8")
    if not markdown.strip():
        raise ValueError(f"OCR markdown output is empty: {workspace.ocr_markdown_path}")

    blocks = json.loads(workspace.ocr_blocks_path.read_text(encoding="utf-8"))
    if not isinstance(blocks, (list, dict)):
        raise ValueError("OCR blocks output must be a JSON object or array")

    block_count = len(blocks) if isinstance(blocks, list) else len(blocks.get("blocks", []))
    return {
        "ocr_markdown_path": str(workspace.ocr_markdown_path),
        "ocr_blocks_path": str(workspace.ocr_blocks_path),
        "markdown_chars": len(markdown),
        "block_count": block_count,
    }


def run_ingestion(
    document_id: str,
    source_pdf: Path,
    config: IngestionConfig,
    *,
    root_dir: Path = ARTIFACTS_ROOT,
) -> DocumentWorkspace:
    workspace = prepare_workspace(document_id, source_pdf, root_dir=root_dir)
    if not workspace.input_pdf_path.exists():
        raise FileNotFoundError(f"Input PDF not found: {workspace.input_pdf_path}")
    if not config.ocr.command:
        raise ValueError("OCR command must not be empty")

    source_pdf = source_pdf.resolve()
    command = _format_ocr_command(workspace, config.ocr.command)
    base_details = {
        "source_pdf": str(source_pdf),
        "workspace": str(workspace.root),
        "input_pdf_path": str(workspace.input_pdf_path),
        "ocr_command": command,
    }
    record_stage(workspace, "ingestion", status="running", details=base_details)

    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        details = {
            **base_details,
            "returncode": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }
        record_stage(workspace, "ingestion", status="failed", details=details)
        raise subprocess.CalledProcessError(
            completed.returncode,
            command,
            output=completed.stdout,
            stderr=completed.stderr,
        )

    details = {
        **base_details,
        "returncode": completed.returncode,
        **_validate_ocr_outputs(workspace),
    }
    record_stage(workspace, "ingestion", status="completed", details=details)
    return workspace
