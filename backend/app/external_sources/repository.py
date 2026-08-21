"""Persistence boundary for mutable external-source corpora."""

from __future__ import annotations

from base64 import urlsafe_b64encode
from hashlib import sha256
from typing import TYPE_CHECKING

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.external_sources.models import (
    ExternalSourceSyncState,
    ExternalSourceDocument,
    ExternalSourceSearchChunk,
    ExternalSourceSection,
    ExternalSourceLinkOccurrence,
    ExternalSource,
)
from app.external_sources.references import occurrence_reference_dict
from doc_processing.retrieval.search_normalization import normalize_search_query

if TYPE_CHECKING:
    from app.external_sources.contracts import (
        ParsedExternalSourceDocument,
        ExternalSourceSearchChunk as ChunkDraft,
    )


class ExternalSourceRepository:
    """Read and replace external-source documents in a caller-owned transaction."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def current_commit(self, source: ExternalSource | str) -> str | None:
        state = await self.session.get(ExternalSourceSyncState, str(source))
        return state.upstream_commit if state is not None else None

    async def replace_document(
        self,
        document: "ParsedExternalSourceDocument",
        chunks: "tuple[ChunkDraft, ...]",
        *,
        embeddings: "tuple[tuple[float, ...], ...] | None" = None,
        content_hash: str | None = None,
        upstream_revision: str | None = None,
        parser_version: str = "legacy-v1",
        chunker_version: str = "legacy-v1",
        embedding_fingerprint: str = "pending-backfill",
    ) -> ExternalSourceDocument:
        """Replace one document and all authoritative/derived children."""

        source = ExternalSource(document.source).value
        if embeddings is not None and len(embeddings) != len(chunks):
            raise ValueError("External-source embedding count must match chunks.")
        await self.delete_document(source, document.source_key)
        record = ExternalSourceDocument(
            source=source,
            source_key=document.source_key,
            public_id=external_source_document_public_id(source, document.source_key),
            title=document.title,
            normalized_title=normalize_external_source_identity(document.title),
            canonical_url=document.canonical_url,
            raw_source=document.raw_source,
            markdown=document.markdown,
            content_hash=content_hash
            or sha256(document.raw_source.encode("utf-8")).hexdigest(),
            upstream_revision=upstream_revision,
            parser_version=parser_version,
            chunker_version=chunker_version,
            embedding_fingerprint=embedding_fingerprint,
        )
        record.sections = [
            ExternalSourceSection(
                source=source,
                section_key=section.key,
                kind=section.kind,
                title=section.title,
                heading_path=list(section.heading_path),
                parent_key=section.parent_key,
                ordinal=section.ordinal,
                start_offset=section.start_offset,
                end_offset=section.end_offset,
                content=section.content,
                tag=section.tag.upper() if section.tag else None,
                label=section.label,
                linked_section_keys=list(section.linked_section_keys),
            )
            for section in document.sections
        ]
        record.chunks = [
            ExternalSourceSearchChunk(
                source=source,
                chunk_key=chunk.chunk_key,
                represented_section_keys=list(chunk.represented_section_keys),
                kind=chunk.kind,
                heading_path=list(chunk.heading_path),
                canonical_text=chunk.canonical_text,
                model_text=chunk.model_text,
                search_text=chunk.search_text,
                start_offset=chunk.start_offset,
                end_offset=chunk.end_offset,
                references_json=[
                    occurrence_reference_dict(reference)
                    for reference in chunk.references
                ],
                is_oversized=chunk.is_oversized,
                diagnostics=list(chunk.diagnostics),
                embedding=(list(embeddings[index]) if embeddings is not None else None),
            )
            for index, chunk in enumerate(chunks)
        ]
        record.link_occurrences = [
            ExternalSourceLinkOccurrence(
                source=source,
                ordinal=occurrence.ordinal,
                start_offset=occurrence.start_offset,
                end_offset=occurrence.end_offset,
                syntax=occurrence.syntax,
                relation=occurrence.relation,
                raw_target=occurrence.raw_target,
                display_text=occurrence.display_text,
                fragment=occurrence.fragment,
                resolution_status=occurrence.resolution_status,
                target_source=(occurrence.target.source if occurrence.target else None),
                target_title=(occurrence.target.title if occurrence.target else None),
                target_source_key=occurrence.target_source_key,
                target_section_key=(
                    occurrence.target.section_key if occurrence.target else None
                ),
                source_chunk_keys=[
                    chunk.chunk_key
                    for chunk in chunks
                    if chunk.start_offset <= occurrence.start_offset
                    and occurrence.end_offset <= chunk.end_offset
                ],
            )
            for occurrence in document.link_occurrences
        ]
        self.session.add(record)
        await self.session.flush()
        return record

    async def delete_document(
        self, source: ExternalSource | str, source_key: str
    ) -> bool:
        result = await self.session.execute(
            delete(ExternalSourceDocument).where(
                ExternalSourceDocument.source == ExternalSource(source).value,
                ExternalSourceDocument.source_key == source_key,
            )
        )
        return bool(getattr(result, "rowcount", 0))

    async def get_document(
        self,
        source: ExternalSource | str,
        source_key: str,
        *,
        with_sections: bool = True,
    ) -> ExternalSourceDocument | None:
        statement = select(ExternalSourceDocument).where(
            ExternalSourceDocument.source == ExternalSource(source).value,
            ExternalSourceDocument.source_key == source_key,
        )
        if with_sections:
            statement = statement.options(selectinload(ExternalSourceDocument.sections))
        return await self.session.scalar(statement)

    async def get_section(
        self,
        source: ExternalSource | str,
        source_key: str,
        section_key: str,
    ) -> ExternalSourceSection | None:
        return await self.session.scalar(
            select(ExternalSourceSection)
            .join(ExternalSourceDocument)
            .where(
                ExternalSourceDocument.source == ExternalSource(source).value,
                ExternalSourceDocument.source_key == source_key,
                ExternalSourceSection.section_key == section_key,
            )
        )

    async def get_tagged_section(self, tag: str) -> ExternalSourceSection | None:
        return await self.session.scalar(
            select(ExternalSourceSection)
            .where(
                ExternalSourceSection.source == ExternalSource.STACKS.value,
                ExternalSourceSection.tag == tag.strip().upper(),
            )
            .order_by(ExternalSourceSection.ordinal, ExternalSourceSection.section_key)
        )

    async def get_tagged_document_section(
        self, tag: str
    ) -> (
        tuple[
            ExternalSourceDocument,
            ExternalSourceSection,
            tuple[ExternalSourceSection, ...],
        ]
        | None
    ):
        """Resolve a Stacks public tag and its explicitly linked proof sections."""

        row = (
            await self.session.execute(
                select(ExternalSourceDocument, ExternalSourceSection)
                .join(ExternalSourceSection)
                .where(
                    ExternalSourceSection.source == ExternalSource.STACKS.value,
                    ExternalSourceSection.tag == tag.strip().upper(),
                )
                .order_by(
                    ExternalSourceDocument.source_key, ExternalSourceSection.ordinal
                )
                .limit(1)
            )
        ).one_or_none()
        if row is None:
            return None
        document, section = row
        linked = ()
        if section.linked_section_keys:
            linked = tuple(
                await self.session.scalars(
                    select(ExternalSourceSection)
                    .where(
                        ExternalSourceSection.document_id == document.id,
                        ExternalSourceSection.section_key.in_(
                            section.linked_section_keys
                        ),
                    )
                    .order_by(ExternalSourceSection.ordinal)
                )
            )
        return document, section, linked

    async def document_references(
        self,
        source: ExternalSource | str,
        source_key: str,
    ) -> tuple[dict[str, str], ...]:
        rows = list(
            await self.session.scalars(
                select(ExternalSourceLinkOccurrence)
                .join(ExternalSourceDocument)
                .where(
                    ExternalSourceDocument.source == ExternalSource(source).value,
                    ExternalSourceDocument.source_key == source_key,
                    ExternalSourceLinkOccurrence.resolution_status == "resolved",
                )
                .order_by(ExternalSourceLinkOccurrence.ordinal)
            )
        )
        references: list[dict[str, str]] = []
        seen: set[tuple[str, str, str | None]] = set()
        for row in rows:
            if (
                not row.source_chunk_keys
                or row.target_source is None
                or row.target_title is None
            ):
                continue
            key = (row.target_source, row.target_title, row.target_section_key)
            if key in seen:
                continue
            seen.add(key)
            value = {"source": row.target_source, "title": row.target_title}
            if row.target_section_key is not None:
                value["section_key"] = row.target_section_key
            references.append(value)
        return tuple(references)

    async def used_by(
        self,
        *,
        target_source: ExternalSource | str,
        target_source_key: str,
        target_section_key: str | None = None,
        limit: int = 50,
    ) -> tuple[tuple[str, str, tuple[str, ...]], ...]:
        if limit <= 0 or limit > 100:
            raise ValueError("used_by limit must be between 1 and 100")
        statement = (
            select(ExternalSourceLinkOccurrence, ExternalSourceDocument)
            .join(ExternalSourceDocument)
            .where(
                ExternalSourceLinkOccurrence.target_source
                == ExternalSource(target_source).value,
                ExternalSourceLinkOccurrence.target_source_key == target_source_key,
            )
            .order_by(
                ExternalSourceDocument.source,
                ExternalSourceDocument.source_key,
                ExternalSourceLinkOccurrence.ordinal,
            )
        )
        if target_section_key is not None:
            statement = statement.where(
                ExternalSourceLinkOccurrence.target_section_key == target_section_key
            )
        sources: dict[tuple[str, str], tuple[str, list[str]]] = {}
        for occurrence, document in (await self.session.execute(statement)).all():
            if not occurrence.source_chunk_keys:
                continue
            key = (document.source, document.source_key)
            if key not in sources and len(sources) >= limit:
                break
            title, chunk_keys = sources.setdefault(key, (document.title, []))
            for chunk_key in occurrence.source_chunk_keys:
                if chunk_key not in chunk_keys:
                    chunk_keys.append(chunk_key)
        return tuple(
            (source, title, tuple(chunk_keys))
            for (source, _), (title, chunk_keys) in sources.items()
        )


def normalize_external_source_identity(value: object) -> str:
    """Normalize an exact page/title identity without changing BM25 content."""

    return " ".join(normalize_search_query(str(value or "").replace("_", " ")).split())


def external_source_document_public_id(
    source: ExternalSource | str, source_key: str
) -> str:
    """Return a stable opaque identity without disclosing upstream file layout."""

    source_value = ExternalSource(source).value
    digest = sha256(f"{source_value}\0{source_key}".encode("utf-8")).digest()
    return urlsafe_b64encode(digest).decode("ascii").rstrip("=")
