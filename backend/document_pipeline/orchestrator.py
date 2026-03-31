from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any

from .chunking import run_chunking
from .contracts import DocumentPipelineConfig, EnrichmentConfig, ExtractionConfig, OCRConfig
from .extract import run_extraction
from .manifest import ensure_manifest, load_manifest, record_stage
from .ocr import run_ocr
from .paths import DocumentWorkspace
from .enrich import run_enrichment


def prepare_workspace(
    document_id: str,
    source_pdf: Path,
    *,
    root_dir: Path = Path("artifacts"),
) -> DocumentWorkspace:
    workspace = DocumentWorkspace(root=(root_dir / document_id).resolve(), document_id=document_id)
    workspace.ensure_dirs()

    source_pdf = source_pdf.resolve()
    if source_pdf != workspace.input_pdf_path.resolve(strict=False):
        shutil.copy2(source_pdf, workspace.input_pdf_path)

    ensure_manifest(workspace)
    record_stage(
        workspace,
        "workspace",
        status="completed",
        details={
            "source_pdf": str(source_pdf),
            "workspace": str(workspace.root),
            "input_pdf_path": str(workspace.input_pdf_path),
        },
    )
    return workspace


def run_document(
    document_id: str,
    source_pdf: Path,
    config: DocumentPipelineConfig,
) -> dict[str, Any]:
    workspace = prepare_workspace(document_id, source_pdf, root_dir=config.root_dir)
    run_ocr(workspace, config.ocr)
    run_chunking(workspace, limit=config.chunk_limit)
    run_extraction(workspace, config.extraction)
    run_enrichment(workspace, model=config.extraction.model, config=config.enrichment)
    return load_manifest(workspace)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the full document pipeline for one PDF.")
    parser.add_argument("document_id")
    parser.add_argument("source_pdf", type=Path)
    parser.add_argument("--root-dir", type=Path, default=Path("artifacts"))
    parser.add_argument(
        "--ocr-command",
        nargs="+",
        required=True,
        help="OCR command with placeholders: {input_pdf} {output_md} {output_blocks} {workspace} {document_id}",
    )
    parser.add_argument("--chunk-limit", type=int, default=30_000)
    parser.add_argument("--provider", default="openrouter", choices=["openrouter", "fixture"])
    parser.add_argument("--model", default=ExtractionConfig().model)
    parser.add_argument("--prompt", type=Path, default=Path("backend/prompts/extract_statements.md"))
    parser.add_argument("--concurrency", type=int, default=ExtractionConfig().concurrency)
    parser.add_argument("--delay-seconds", type=float, default=ExtractionConfig().delay_seconds)
    parser.add_argument("--delay-after-request", type=float, default=ExtractionConfig().delay_after_request)
    parser.add_argument("--no-skip-existing", action="store_true")
    parser.add_argument("--bbox-near-window", type=int, default=EnrichmentConfig().bbox_near_window)
    parser.add_argument("--no-bbox-global-fallback", action="store_true")
    parser.add_argument("--bbox-anchor-topk", type=int, default=EnrichmentConfig().bbox_anchor_topk)
    parser.add_argument("--highlight-topk", type=int, default=EnrichmentConfig().highlight_window_topk)
    parser.add_argument("--highlight-max-block-span", type=int, default=EnrichmentConfig().highlight_max_block_span)
    parser.add_argument("--no-link-equation-bboxes", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = DocumentPipelineConfig(
        root_dir=args.root_dir,
        chunk_limit=args.chunk_limit,
        ocr=OCRConfig(command=list(args.ocr_command)),
        extraction=ExtractionConfig(
            provider=args.provider,
            model=args.model,
            prompt_file=args.prompt,
            concurrency=args.concurrency,
            delay_seconds=args.delay_seconds,
            delay_after_request=args.delay_after_request,
            skip_existing=not args.no_skip_existing,
        ),
        enrichment=EnrichmentConfig(
            link_equation_bboxes=not args.no_link_equation_bboxes,
            bbox_near_window=args.bbox_near_window,
            bbox_global_fallback=not args.no_bbox_global_fallback,
            bbox_anchor_topk=args.bbox_anchor_topk,
            highlight_window_topk=args.highlight_topk,
            highlight_max_block_span=args.highlight_max_block_span,
        ),
    )
    run_document(args.document_id, args.source_pdf, config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
