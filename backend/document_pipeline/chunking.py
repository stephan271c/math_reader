from __future__ import annotations

import argparse
from pathlib import Path

from backend.research_pipeline.s03_ocr_prep.split_ocr_markdown import DEFAULT_CHUNK_LIMIT, split_markdown_file_to_files

from .manifest import record_stage
from .paths import DocumentWorkspace


def run_chunking(workspace: DocumentWorkspace, *, limit: int = DEFAULT_CHUNK_LIMIT) -> dict[str, object]:
    input_path = workspace.ocr_markdown_path
    if not input_path.exists():
        raise FileNotFoundError(f"OCR markdown output not found: {input_path}")

    record_stage(workspace, "chunking", status="running", details={"limit": limit})
    written = split_markdown_file_to_files(input_path, workspace.chunks_dir, limit=limit)
    details = {
        "status": "completed",
        "limit": limit,
        "chunks_dir": str(workspace.chunks_dir),
        "chunk_count": len(written),
        "chunk_files": [str(path) for path in written],
    }
    record_stage(workspace, "chunking", status="completed", details=details)
    return details


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Split OCR markdown into chunk files.")
    parser.add_argument("workspace", type=Path, help="Path to an existing document workspace")
    parser.add_argument("--limit", type=int, default=DEFAULT_CHUNK_LIMIT)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    workspace = DocumentWorkspace(root=args.workspace.resolve(), document_id=args.workspace.name)
    run_chunking(workspace, limit=args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
