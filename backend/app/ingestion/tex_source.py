"""Load the optional persisted arXiv source into the typed TeX pipeline."""

from __future__ import annotations

import asyncio
from pathlib import Path
import tempfile
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.arxiv.repository import ArxivDocumentSourceRepository
from app.tex_aux.compiler import RestrictedAuxCompiler
from doc_processing.tex_source import TexExtractionResult, extract_tex_source


class PersistedTexSourceInvariantError(RuntimeError):
    """Raised when app-written arXiv source state cannot be processed safely."""


def _extract_source_archive(source_archive: bytes) -> TexExtractionResult:
    with tempfile.TemporaryDirectory(prefix="math-reader-tex-") as raw_workspace:
        workspace = Path(raw_workspace)
        archive_path = workspace / "source-artifact"
        archive_path.write_bytes(source_archive)
        return extract_tex_source(
            archive_path,
            workspace,
            aux_compiler=RestrictedAuxCompiler(),
        )


async def load_document_tex_result(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    document_id: UUID,
) -> TexExtractionResult | None:
    """Return typed source facts, or ``None`` for ordinary PDF-only documents."""

    async with session_factory() as session:
        source = await ArxivDocumentSourceRepository(session).get(document_id)
        if source is None or source.source_fetch_status != "downloaded":
            return None
        source_archive = source.source_archive
        if source_archive is None:
            raise PersistedTexSourceInvariantError(
                "Downloaded arXiv source provenance is missing its archive payload."
            )

    # Archive inspection and optional AUX compilation are bounded blocking work.
    return await asyncio.to_thread(_extract_source_archive, source_archive)


__all__ = ["PersistedTexSourceInvariantError", "load_document_tex_result"]
