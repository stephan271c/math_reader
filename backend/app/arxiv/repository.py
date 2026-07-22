"""Persistence boundary for one-to-one arXiv document provenance."""

from __future__ import annotations

from collections.abc import Mapping
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.arxiv.contracts import ArxivSourceFetch, ResolvedArxivMetadata
from app.arxiv.models import ArxivDocumentSource
from app.arxiv.reference import ArxivReference


class ArxivDocumentSourceRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(
        self,
        *,
        document_id: UUID,
        requested: ArxivReference,
        metadata: ResolvedArxivMetadata,
        source: ArxivSourceFetch,
    ) -> ArxivDocumentSource:
        exact = metadata.reference
        if exact.requested_version is None:
            raise ValueError("Persisted arXiv provenance requires an exact version.")
        record = ArxivDocumentSource(
            document_id=document_id,
            base_id=exact.base_id,
            requested_version=requested.requested_version,
            resolved_arxiv_id=exact.requested_id,
            resolved_version=exact.requested_version,
            abstract_url=exact.abstract_url,
            pdf_url=exact.pdf_url,
            source_url=exact.source_url,
            metadata_title=metadata.title,
            license_uri=metadata.license_uri,
            source_fetch_status=source.status.value,
            source_fetch_diagnostic=source.diagnostic[:255],
            source_archive=source.payload,
            source_size=source.size_bytes,
            source_magic_type=(
                source.magic_type.value if source.magic_type is not None else None
            ),
            source_sha256=source.sha256,
        )
        self.session.add(record)
        await self.session.flush()
        await self.session.refresh(record)
        return record

    async def get(self, document_id: UUID) -> ArxivDocumentSource | None:
        return await self.session.get(ArxivDocumentSource, document_id)

    async def store_statement_enrichment(
        self,
        *,
        document_id: UUID,
        tex_extraction_json: Mapping[str, object],
        tex_extraction_sha256: str,
        tex_extractor_version: str,
        aux_compilation_json: Mapping[str, object],
        aux_compilation_sha256: str,
        aux_compiler_version: str,
        reconciliation_json: Mapping[str, object],
        reconciliation_sha256: str,
        matcher_version: str,
    ) -> None:
        """Persist detailed TeX provenance beside the atomic statement result."""

        record = await self.get(document_id)
        if record is None:
            return
        record.tex_extraction_json = dict(tex_extraction_json)
        record.tex_extraction_sha256 = tex_extraction_sha256
        record.tex_extractor_version = tex_extractor_version
        record.aux_compilation_json = dict(aux_compilation_json)
        record.aux_compilation_sha256 = aux_compilation_sha256
        record.aux_compiler_version = aux_compiler_version
        record.reconciliation_json = dict(reconciliation_json)
        record.reconciliation_sha256 = reconciliation_sha256
        record.matcher_version = matcher_version
        await self.session.flush()
