"""Load the optional persisted arXiv source into the typed TeX pipeline."""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
import tempfile
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.arxiv.models import ArxivDocumentSource
from app.arxiv.reference import normalize_arxiv_reference
from app.arxiv.repository import ArxivDocumentSourceRepository
from app.tex_aux.compiler import RestrictedAuxCompiler
from doc_processing.tex_source import TexExtractionResult, extract_tex_source


class PersistedTexSourceInvariantError(RuntimeError):
    """Raised when app-written arXiv source state cannot be processed safely."""


class OptionalTexSourceFailure(RuntimeError):
    """Expected malformed-source or optional-tool failure at the app boundary."""


_COMPILABLE_SOURCE_MAGIC_TYPES = frozenset({"gzip_tar", "tar", "gzip_tex", "tex"})


def _canonical_downloaded_source_archive(source: ArxivDocumentSource) -> bytes | None:
    """Return bytes only for complete, exact-version canonical arXiv provenance."""

    if source.source_fetch_status != "downloaded":
        return None

    try:
        exact = normalize_arxiv_reference(f"{source.base_id}v{source.resolved_version}")
    except ValueError as exc:
        raise PersistedTexSourceInvariantError(
            "Downloaded arXiv source provenance has an invalid exact identity."
        ) from exc
    if (
        exact.requested_version is None
        or source.resolved_arxiv_id != exact.requested_id
        or source.abstract_url != exact.abstract_url
        or source.pdf_url != exact.pdf_url
        or source.source_url != exact.source_url
        or (
            source.requested_version is not None
            and source.requested_version != exact.requested_version
        )
    ):
        raise PersistedTexSourceInvariantError(
            "Downloaded arXiv source provenance is not canonical and exact-versioned."
        )

    payload = source.source_archive
    if (
        payload is None
        or source.source_size != len(payload)
        or source.source_sha256 != hashlib.sha256(payload).hexdigest()
        or source.source_magic_type not in _COMPILABLE_SOURCE_MAGIC_TYPES
    ):
        raise PersistedTexSourceInvariantError(
            "Downloaded arXiv source provenance is incomplete or inconsistent."
        )
    return payload


def _extract_source_archive(
    source_archive: bytes,
    *,
    aux_compilation_enabled: bool,
) -> TexExtractionResult:
    try:
        with tempfile.TemporaryDirectory(prefix="math-reader-tex-") as raw_workspace:
            workspace = Path(raw_workspace)
            archive_path = workspace / "source-artifact"
            archive_path.write_bytes(source_archive)
            return extract_tex_source(
                archive_path,
                workspace,
                # Only the validated canonical arXiv path may construct this trusted
                # local runner. RestrictedAuxCompiler is not a hostile-input sandbox.
                aux_compiler=(
                    RestrictedAuxCompiler() if aux_compilation_enabled else None
                ),
            )
    except (OSError, ValueError) as exc:
        raise OptionalTexSourceFailure(
            f"optional TeX source processing failed: {type(exc).__name__}"
        ) from exc


async def load_document_tex_result(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    document_id: UUID,
    aux_compilation_enabled: bool = True,
) -> TexExtractionResult | None:
    """Return typed source facts, or ``None`` for ordinary PDF-only documents."""

    async with session_factory() as session:
        source = await ArxivDocumentSourceRepository(session).get(document_id)
        if source is None:
            return None
        source_archive = _canonical_downloaded_source_archive(source)
        if source_archive is None:
            return None

    # Archive inspection and optional AUX compilation are bounded blocking work.
    return await asyncio.to_thread(
        _extract_source_archive,
        source_archive,
        aux_compilation_enabled=aux_compilation_enabled,
    )


__all__ = [
    "OptionalTexSourceFailure",
    "PersistedTexSourceInvariantError",
    "load_document_tex_result",
]
