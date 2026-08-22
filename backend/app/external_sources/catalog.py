"""Reference identities owned by already admitted external-source documents."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import PurePosixPath

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.external_sources.models import (
    ExternalSource,
    ExternalSourceDocument,
    ExternalSourceLinkOccurrence,
    ExternalSourceSection,
)
from app.external_sources.references import ExternalSourceReferenceCatalog


async def stored_reference_catalog(
    session: AsyncSession,
    *,
    exclude_source: ExternalSource,
) -> ExternalSourceReferenceCatalog:
    """Catalog persisted targets without hydrating document content or vectors."""

    catalog = ExternalSourceReferenceCatalog()
    document_identities = await session.execute(
        select(
            ExternalSourceDocument.source,
            ExternalSourceDocument.source_key,
            ExternalSourceDocument.title,
        )
        .where(ExternalSourceDocument.source != exclude_source.value)
        .order_by(
            ExternalSourceDocument.source,
            ExternalSourceDocument.source_key,
        )
    )
    for source, source_key, title in document_identities:
        if source == ExternalSource.NLAB.value:
            catalog.add(
                source="nlab",
                lookup=title,
                title=title,
                source_key=source_key,
            )
        elif source == ExternalSource.WIKIPEDIA.value:
            add_wikipedia_identities(
                catalog,
                path=source_key,
                title=title,
                sections=(),
            )

    section_identities = await session.execute(
        select(
            ExternalSourceDocument.source,
            ExternalSourceDocument.source_key,
            ExternalSourceDocument.title,
            ExternalSourceSection.section_key,
            ExternalSourceSection.title,
            ExternalSourceSection.tag,
            ExternalSourceSection.label,
        )
        .join(
            ExternalSourceSection,
            ExternalSourceSection.document_id == ExternalSourceDocument.id,
        )
        .where(ExternalSourceDocument.source != exclude_source.value)
        .order_by(
            ExternalSourceDocument.source,
            ExternalSourceDocument.source_key,
            ExternalSourceSection.ordinal,
        )
    )
    for (
        source,
        source_key,
        title,
        section_key,
        section_title,
        tag,
        label,
    ) in section_identities:
        if source == ExternalSource.NLAB.value:
            add_nlab_section_identities(
                catalog,
                source_key=source_key,
                title=title,
                section_key=section_key,
                section_title=section_title,
                label=label,
            )
        elif source == ExternalSource.STACKS.value and tag:
            add_stacks_tag_identity(
                catalog,
                source_key=source_key,
                tag=tag,
                full_label=(
                    f"{PurePosixPath(source_key).stem}-{label}" if label else None
                ),
            )
        elif source == ExternalSource.WIKIPEDIA.value and section_title:
            _add_wikipedia_section_identity(
                catalog,
                path=source_key,
                title=title,
                section_key=section_key,
                section_title=section_title,
            )

    redirect_identities = await session.execute(
        select(
            ExternalSourceDocument.source_key,
            ExternalSourceDocument.title,
            ExternalSourceLinkOccurrence.raw_target,
        )
        .join(
            ExternalSourceLinkOccurrence,
            ExternalSourceLinkOccurrence.document_id == ExternalSourceDocument.id,
        )
        .where(
            ExternalSourceDocument.source == ExternalSource.NLAB.value,
            ExternalSourceDocument.source != exclude_source.value,
            ExternalSourceLinkOccurrence.relation == "redirect_alias",
        )
        .order_by(
            ExternalSourceDocument.source_key,
            ExternalSourceLinkOccurrence.ordinal,
        )
    )
    for source_key, title, raw_target in redirect_identities:
        catalog.add(
            source="nlab",
            lookup=raw_target,
            title=title,
            source_key=source_key,
        )
    return catalog


def add_nlab_section_identities(
    catalog: ExternalSourceReferenceCatalog,
    *,
    source_key: str,
    title: str,
    section_key: str,
    section_title: str | None,
    label: str | None,
) -> None:
    """Register the title and parser-owned label of one stable nLab section."""

    identities = tuple(
        dict.fromkeys(
            identity.strip()
            for identity in (section_title, label)
            if identity and identity.strip()
        )
    )
    for identity in identities:
        lookup = f"{title}#{identity}"
        for scope_source_key in (None, source_key):
            catalog.add(
                source="nlab",
                lookup=lookup,
                title=title,
                source_key=source_key,
                section_key=section_key,
                scope_source_key=scope_source_key,
            )


def add_stacks_tag_identity(
    catalog: ExternalSourceReferenceCatalog,
    *,
    source_key: str,
    tag: str,
    full_label: str | None,
) -> None:
    """Add one Stacks-owned tag with the historical source-key title policy."""

    if full_label:
        catalog.add(
            source="stacks",
            lookup=full_label,
            title=source_key,
            source_key=source_key,
            section_key=f"tag:{tag}",
        )
        local_label = full_label.removeprefix(f"{PurePosixPath(source_key).stem}-")
        catalog.add(
            source="stacks",
            lookup=local_label,
            title=source_key,
            source_key=source_key,
            section_key=f"tag:{tag}",
            scope_source_key=source_key,
        )
    catalog.add(
        source="stacks",
        lookup=tag,
        title=source_key,
        source_key=source_key,
        section_key=f"tag:{tag}",
    )


def add_wikipedia_identities(
    catalog: ExternalSourceReferenceCatalog,
    *,
    path: str,
    title: str,
    sections: Iterable[tuple[str, str | None]],
) -> None:
    """Add one admitted Wikipedia article and its stable titled sections."""

    title = " ".join(title.split())
    article_lookups = tuple(dict.fromkeys((path, title)))
    for lookup in article_lookups:
        catalog.add(
            source="wikipedia",
            lookup=lookup,
            title=title,
            source_key=path,
        )
    for section_key, section_title in sections:
        if not section_title:
            continue
        _add_wikipedia_section_identity(
            catalog,
            path=path,
            title=title,
            section_key=section_key,
            section_title=section_title,
        )


def _add_wikipedia_section_identity(
    catalog: ExternalSourceReferenceCatalog,
    *,
    path: str,
    title: str,
    section_key: str,
    section_title: str,
) -> None:
    title = " ".join(title.split())
    for lookup in dict.fromkeys((path, title)):
        catalog.add(
            source="wikipedia",
            lookup=f"{lookup}#{section_title}",
            title=title,
            source_key=path,
            section_key=section_key,
        )


__all__ = [
    "add_nlab_section_identities",
    "add_stacks_tag_identity",
    "add_wikipedia_identities",
    "stored_reference_catalog",
]
