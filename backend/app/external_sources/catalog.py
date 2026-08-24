"""Reference identities owned by already admitted external-source documents."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import PurePosixPath

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.external_sources.models import (
    ExternalSourceCatalogIdentity as StoredCatalogIdentity,
    ExternalSource,
    ExternalSourceDocument,
    ExternalSourceNlabAlias,
    ExternalSourceSection,
)
from app.external_sources.references import ExternalSourceReferenceCatalog
from app.external_sources.contracts import (
    ExternalSourceCatalogIdentity,
    ExternalSourceCatalogLookup,
    ParsedExternalSourceDocument,
)


async def stored_reference_catalog(
    session: AsyncSession,
    *,
    exclude_source: ExternalSource | None = None,
) -> ExternalSourceReferenceCatalog:
    """Catalog persisted targets without hydrating document content or vectors."""

    catalog = ExternalSourceReferenceCatalog()
    statement = select(
        StoredCatalogIdentity.target_source,
        StoredCatalogIdentity.lookup_kind,
        StoredCatalogIdentity.lookup_identity,
        StoredCatalogIdentity.scope_source_key,
        StoredCatalogIdentity.target_source_key,
        StoredCatalogIdentity.target_title,
        StoredCatalogIdentity.target_section_key,
    )
    if exclude_source is not None:
        statement = statement.where(
            StoredCatalogIdentity.target_source != exclude_source.value
        )
    stored_rows = (
        await session.execute(
            statement.order_by(
                StoredCatalogIdentity.target_source,
                StoredCatalogIdentity.lookup_kind,
                StoredCatalogIdentity.lookup_hash,
                StoredCatalogIdentity.target_source_key,
            )
        )
    ).all()
    for row in stored_rows:
        catalog.add_identity(
            ExternalSourceCatalogIdentity(
                lookup=ExternalSourceCatalogLookup(
                    target_source=row.target_source,
                    lookup_kind=row.lookup_kind,
                    lookup_identity=row.lookup_identity,
                    scope_source_key=row.scope_source_key or None,
                ),
                target_source_key=row.target_source_key,
                target_title=row.target_title,
                target_section_key=row.target_section_key or None,
            )
        )
    # Compatibility for databases created before the dependency projection was
    # populated. Full reconciliation replaces this fallback snapshot.
    document_statement = select(
        ExternalSourceDocument.source,
        ExternalSourceDocument.source_key,
        ExternalSourceDocument.title,
    )
    if exclude_source is not None:
        document_statement = document_statement.where(
            ExternalSourceDocument.source != exclude_source.value
        )
    document_identities = await session.execute(
        document_statement.order_by(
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

    section_statement = select(
        ExternalSourceDocument.source,
        ExternalSourceDocument.source_key,
        ExternalSourceDocument.title,
        ExternalSourceSection.section_key,
        ExternalSourceSection.title,
        ExternalSourceSection.tag,
        ExternalSourceSection.label,
    ).join(
        ExternalSourceSection,
        ExternalSourceSection.document_id == ExternalSourceDocument.id,
    )
    if exclude_source is not None:
        section_statement = section_statement.where(
            ExternalSourceDocument.source != exclude_source.value
        )
    section_identities = await session.execute(
        section_statement.order_by(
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

    redirect_statement = (
        select(
            ExternalSourceDocument.source_key,
            ExternalSourceDocument.title,
            ExternalSourceNlabAlias.alias,
        )
        .join(
            ExternalSourceNlabAlias,
            ExternalSourceNlabAlias.document_id == ExternalSourceDocument.id,
        )
        .where(
            ExternalSourceDocument.source == ExternalSource.NLAB.value,
        )
    )
    if exclude_source is not None:
        redirect_statement = redirect_statement.where(
            ExternalSourceDocument.source != exclude_source.value
        )
    redirect_identities = await session.execute(
        redirect_statement.order_by(
            ExternalSourceDocument.source_key,
            ExternalSourceNlabAlias.alias,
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


def reference_identity_projection(
    document: ParsedExternalSourceDocument,
) -> tuple[ExternalSourceCatalogIdentity, ...]:
    """Build exactly the identities one admitted document contributes."""

    catalog = ExternalSourceReferenceCatalog()
    if document.source == ExternalSource.NLAB.value:
        catalog.add(
            source="nlab",
            lookup=document.title,
            title=document.title,
            source_key=document.source_key,
        )
        for section in document.sections:
            add_nlab_section_identities(
                catalog,
                source_key=document.source_key,
                title=document.title,
                section_key=section.key,
                section_title=section.title,
                label=section.label,
            )
        for occurrence in document.link_occurrences:
            if occurrence.relation == "redirect_alias":
                catalog.add(
                    source="nlab",
                    lookup=occurrence.raw_target,
                    title=document.title,
                    source_key=document.source_key,
                )
    elif document.source == ExternalSource.STACKS.value:
        for section in document.sections:
            if section.tag:
                full_label = (
                    f"{PurePosixPath(document.source_key).stem}-{section.label}"
                    if section.label
                    else None
                )
                add_stacks_tag_identity(
                    catalog,
                    source_key=document.source_key,
                    tag=section.tag,
                    full_label=full_label,
                )
    elif document.source == ExternalSource.WIKIPEDIA.value:
        add_wikipedia_identities(
            catalog,
            path=document.source_key,
            title=document.title,
            sections=((section.key, section.title) for section in document.sections),
        )
    return catalog.identities()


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
    "reference_identity_projection",
]
