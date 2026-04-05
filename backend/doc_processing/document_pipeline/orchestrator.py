from __future__ import annotations

from pathlib import Path
from typing import Any

from .contracts import DocumentPipelineConfig
from .ingestion import run_ingestion
from .manifest import load_manifest
from .rag_chunking import run_rag_chunking
from .statement_pipeline import run_statement_pipeline_async


async def run_document_async(
    document_id: str,
    source_pdf: Path,
    config: DocumentPipelineConfig,
) -> dict[str, Any]:
    workspace = run_ingestion(document_id, source_pdf, config.ingestion, root_dir=config.root_dir)
    await run_statement_pipeline_async(workspace, config.statements)
    if config.rag is not None:
        run_rag_chunking(workspace, config.rag)
    return load_manifest(workspace)


def run_document(
    document_id: str,
    source_pdf: Path,
    config: DocumentPipelineConfig,
) -> dict[str, Any]:
    import asyncio

    return asyncio.run(run_document_async(document_id, source_pdf, config))
