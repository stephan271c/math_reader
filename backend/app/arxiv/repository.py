"""Persistence boundary for one-to-one arXiv document provenance."""

from __future__ import annotations

from collections.abc import Mapping
import re
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.arxiv.models import ArxivDocumentSource
from core.digests import canonical_json_sha256
from doc_processing.arxiv import ArxivReference, ArxivSourceFetch, ResolvedArxivMetadata


_SHA256_RE = re.compile(r"[0-9a-f]{64}")


def _require_cacheable_aux_result(
    *,
    aux: Mapping[str, object],
    aux_hash: str,
    aux_version: str,
) -> None:
    """Validate the stable AUX-only cache written before reconciliation."""

    if canonical_json_sha256(aux) != aux_hash:
        raise ValueError("AUX cache digest mismatch")
    if aux.get("status") not in {"available", "unavailable"}:
        raise ValueError("only stable AUX results may be cached")
    metadata = aux.get("metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError("AUX cache requires metadata provenance")
    cache_key = metadata.get("cache_key")
    if not isinstance(cache_key, str) or _SHA256_RE.fullmatch(cache_key) is None:
        raise ValueError("AUX cache requires a complete cache identity")
    if (
        not aux_version
        or metadata.get("compiler_identity") != aux_version
        or not isinstance(metadata.get("aux_parser_version"), str)
        or not metadata["aux_parser_version"]
        or not isinstance(metadata.get("runner_policy_version"), str)
        or not metadata["runner_policy_version"]
    ):
        raise ValueError("AUX cache requires compiler and policy provenance")


def _require_versioned_enrichment(
    *,
    tex: Mapping[str, object],
    tex_hash: str,
    tex_version: str,
    aux: Mapping[str, object],
    aux_hash: str,
    aux_version: str,
    reconciliation: Mapping[str, object],
    reconciliation_hash: str,
    matcher_version: str,
) -> None:
    schema = tex.get("schema_version")
    if not isinstance(schema, int) or tex_version != f"schema-{schema}":
        raise ValueError("TeX enrichment requires matching schema provenance")
    if canonical_json_sha256(tex) != tex_hash or canonical_json_sha256(aux) != aux_hash:
        raise ValueError("TeX/AUX enrichment digest mismatch")
    if canonical_json_sha256(reconciliation) != reconciliation_hash:
        raise ValueError("reconciliation enrichment digest mismatch")
    if not isinstance(reconciliation.get("schema_version"), int):
        raise ValueError("reconciliation enrichment requires schema provenance")
    if reconciliation.get("policy_version") != matcher_version:
        raise ValueError("reconciliation matcher version mismatch")
    metadata = aux.get("metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError("AUX enrichment requires metadata provenance")
    if aux_version == "disabled-or-unavailable":
        if aux.get("status") != "unavailable" or metadata:
            raise ValueError("disabled AUX enrichment cannot claim compiler provenance")
        return
    if (
        metadata.get("compiler_identity") != aux_version
        or not isinstance(metadata.get("aux_parser_version"), str)
        or not metadata["aux_parser_version"]
    ):
        raise ValueError("AUX enrichment requires parser schema provenance")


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

    async def store_aux_compilation_cache(
        self,
        *,
        document_id: UUID,
        aux_compilation_json: Mapping[str, object],
        aux_compilation_sha256: str,
        aux_compiler_version: str,
    ) -> None:
        """Persist one stable reusable AUX result independently of reconciliation."""

        _require_cacheable_aux_result(
            aux=aux_compilation_json,
            aux_hash=aux_compilation_sha256,
            aux_version=aux_compiler_version,
        )
        record = await self.get(document_id)
        if record is None:
            return
        record.aux_compilation_json = dict(aux_compilation_json)
        record.aux_compilation_sha256 = aux_compilation_sha256
        record.aux_compiler_version = aux_compiler_version
        await self.session.flush()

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

        _require_versioned_enrichment(
            tex=tex_extraction_json,
            tex_hash=tex_extraction_sha256,
            tex_version=tex_extractor_version,
            aux=aux_compilation_json,
            aux_hash=aux_compilation_sha256,
            aux_version=aux_compiler_version,
            reconciliation=reconciliation_json,
            reconciliation_hash=reconciliation_sha256,
            matcher_version=matcher_version,
        )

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
