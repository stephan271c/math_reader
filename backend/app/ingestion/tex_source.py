"""Load the optional persisted arXiv source into the typed TeX pipeline."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import asdict
import hashlib
from pathlib import Path
import tempfile
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.arxiv.models import ArxivDocumentSource
from app.arxiv.repository import ArxivDocumentSourceRepository
from app.core.config import TEX_AUX_COMPILER_IDENTITY_DEFAULT
from app.tex_aux.compiler import build_aux_compiler
from core.digests import canonical_json_sha256
from doc_processing.tex_source import TexExtractionResult, extract_tex_source
from doc_processing.arxiv import normalize_arxiv_reference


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
    aux_compiler_identity: str,
    persisted_aux_payload: dict[str, object] | None,
    persisted_aux_sha256: str | None,
) -> TexExtractionResult:
    try:
        with tempfile.TemporaryDirectory(prefix="math-reader-tex-") as raw_workspace:
            workspace = Path(raw_workspace)
            archive_path = workspace / "source-artifact"
            archive_path.write_bytes(source_archive)
            return extract_tex_source(
                archive_path,
                workspace,
                source_artifact_hash=hashlib.sha256(source_archive).hexdigest(),
                # Only validated canonical arXiv source may reach this trusted local
                # runner. It is a reliability boundary, not a hostile-input sandbox.
                aux_compiler=(
                    build_aux_compiler(
                        compiler_identity=aux_compiler_identity,
                        persisted_payload=persisted_aux_payload,
                        persisted_sha256=persisted_aux_sha256,
                    )
                    if aux_compilation_enabled
                    else None
                ),
            )
    except OSError as exc:
        raise OptionalTexSourceFailure(
            f"optional TeX source processing failed: {type(exc).__name__}"
        ) from exc


async def load_document_tex_result(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    document_id: UUID,
    aux_compilation_enabled: bool = True,
    aux_compiler_identity: str = TEX_AUX_COMPILER_IDENTITY_DEFAULT,
) -> TexExtractionResult | None:
    """Return typed source facts, or ``None`` for ordinary PDF-only documents."""

    async with session_factory() as session:
        source = await ArxivDocumentSourceRepository(session).get(document_id)
        if source is None:
            return None
        source_archive = _canonical_downloaded_source_archive(source)
        if source_archive is None:
            return None
        persisted_aux_payload = (
            dict(source.aux_compilation_json)
            if source.aux_compilation_json is not None
            else None
        )
        persisted_aux_sha256 = source.aux_compilation_sha256

    # Archive inspection and optional AUX compilation are bounded blocking work.
    result = await asyncio.to_thread(
        _extract_source_archive,
        source_archive,
        aux_compilation_enabled=aux_compilation_enabled,
        aux_compiler_identity=aux_compiler_identity,
        persisted_aux_payload=persisted_aux_payload,
        persisted_aux_sha256=persisted_aux_sha256,
    )
    metadata = result.aux.metadata
    cache_key = metadata.get("cache_key") if isinstance(metadata, Mapping) else None
    compiler_identity = (
        metadata.get("compiler_identity") if isinstance(metadata, Mapping) else None
    )
    if (
        aux_compilation_enabled
        and result.aux.status in {"available", "unavailable"}
        and isinstance(cache_key, str)
        and cache_key
        and isinstance(compiler_identity, str)
        and compiler_identity
        and compiler_identity == aux_compiler_identity
    ):
        # Commit the reusable compiler result in its own transaction. Later
        # reconciliation or statement-storage failures must not discard it.
        aux_payload = asdict(result.aux)
        async with session_factory() as aux_session:
            await ArxivDocumentSourceRepository(
                aux_session
            ).store_aux_compilation_cache(
                document_id=document_id,
                aux_compilation_json=aux_payload,
                aux_compilation_sha256=canonical_json_sha256(aux_payload),
                aux_compiler_version=compiler_identity,
            )
            await aux_session.commit()
    return result


__all__ = [
    "OptionalTexSourceFailure",
    "PersistedTexSourceInvariantError",
    "load_document_tex_result",
]
