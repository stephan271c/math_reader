from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

from .contracts import OCRConfig
from .manifest import record_stage
from .paths import DocumentWorkspace


def _format_command(workspace: DocumentWorkspace, command: list[str]) -> list[str]:
    values = {
        "input_pdf": str(workspace.input_pdf_path),
        "output_md": str(workspace.ocr_markdown_path),
        "output_blocks": str(workspace.ocr_blocks_path),
        "workspace": str(workspace.root),
        "document_id": workspace.document_id,
    }
    return [part.format(**values) for part in command]


def _validate_outputs(workspace: DocumentWorkspace) -> dict[str, Any]:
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
        "markdown_chars": len(markdown),
        "block_count": block_count,
    }


def run_ocr(workspace: DocumentWorkspace, config: OCRConfig) -> dict[str, Any]:
    workspace.ensure_dirs()
    if not workspace.input_pdf_path.exists():
        raise FileNotFoundError(f"Input PDF not found: {workspace.input_pdf_path}")
    if not config.command:
        raise ValueError("OCR command must not be empty")

    command = _format_command(workspace, config.command)
    record_stage(workspace, "ocr", status="running", details={"command": command})

    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        details = {
            "command": command,
            "returncode": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }
        record_stage(workspace, "ocr", status="failed", details=details)
        raise subprocess.CalledProcessError(
            completed.returncode,
            command,
            output=completed.stdout,
            stderr=completed.stderr,
        )

    details = {
        "command": command,
        "returncode": completed.returncode,
        "ocr_markdown_path": str(workspace.ocr_markdown_path),
        "ocr_blocks_path": str(workspace.ocr_blocks_path),
        **_validate_outputs(workspace),
    }
    record_stage(workspace, "ocr", status="completed", details=details)
    return details


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run OCR for a document workspace.")
    parser.add_argument("workspace", type=Path, help="Path to an existing document workspace")
    parser.add_argument(
        "--ocr-command",
        nargs="+",
        required=True,
        help="OCR command with placeholders: {input_pdf} {output_md} {output_blocks} {workspace} {document_id}",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    workspace = DocumentWorkspace(root=args.workspace.resolve(), document_id=args.workspace.name)
    run_ocr(workspace, OCRConfig(command=list(args.ocr_command)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
