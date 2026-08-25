"""Reference identities owned by already admitted external-source documents."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import PurePosixPath

from sqlalchemy import select, tuple_
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.external_sources.models import (
    ExternalSourceCatalogIdentity as StoredCatalogIdentity,
    ExternalSource,
    ExternalSourceDocument,
    ExternalSourceSyncState,
)
from app.external_sources.references import ExternalSourceReferenceCatalog
from app.external_sources.contracts import (
    ExternalSourceCatalogIdentity,
    ExternalSourceCatalogLookup,
    ExternalSourceIdentityProjection,
    ExternalSourceIdentitySection,
    ParsedExternalSourceDocument,
)


async def stored_reference_catalog(
    session: AsyncSession,
    *,
    exclude_source: ExternalSource | None = None,
    exclude_documents: set[tuple[str, str]] | None = None,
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
    if exclude_documents:
        statement = statement.where(
            tuple_(
                StoredCatalogIdentity.target_source,
                StoredCatalogIdentity.target_source_key,
            ).not_in(tuple(sorted(exclude_documents)))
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
    incomplete_statement = select(ExternalSourceSyncState.source).where(
        ExternalSourceSyncState.reconciliation_incomplete.is_(True)
    )
    if exclude_source is not None:
        incomplete_statement = incomplete_statement.where(
            ExternalSourceSyncState.source != exclude_source.value
        )
    incomplete_sources = tuple(await session.scalars(incomplete_statement))
    if not incomplete_sources:
        return catalog

    # Migration compatibility is gated by reconciliation state and reconstructs
    # only documents whose compact identity projection has not been populated.
    legacy_documents = await session.scalars(
        select(ExternalSourceDocument)
        .where(
            ExternalSourceDocument.source.in_(incomplete_sources),
            ~ExternalSourceDocument.catalog_identities.any(),
        )
        .options(
            selectinload(ExternalSourceDocument.sections),
            selectinload(ExternalSourceDocument.nlab_aliases),
        )
        .order_by(
            ExternalSourceDocument.source,
            ExternalSourceDocument.source_key,
        )
    )
    for document in legacy_documents:
        for identity in legacy_reference_identity_projection(document):
            catalog.add_identity(identity)
    return catalog


def reference_identity_projection(
    document: ParsedExternalSourceDocument,
) -> tuple[ExternalSourceCatalogIdentity, ...]:
    """Build exactly the identities one admitted document contributes."""

    return identity_projection_catalog_identities(
        reference_identity_discovery_projection(document)
    )


def reference_identity_discovery_projection(
    document: ParsedExternalSourceDocument,
) -> ExternalSourceIdentityProjection:
    """Project a full parse onto the content-free identity-discovery contract."""

    if document.identity_projection is not None:
        return document.identity_projection

    aliases = (
        occurrence.raw_target
        for occurrence in document.link_occurrences
        if occurrence.relation == "redirect_alias"
    )
    return ExternalSourceIdentityProjection(
        source=document.source,
        source_key=document.source_key,
        title=document.title,
        sections=tuple(
            ExternalSourceIdentitySection(
                key=section.key,
                title=section.title,
                tag=section.tag,
                label=section.label,
            )
            for section in document.sections
        ),
        nlab_aliases=tuple(aliases),
    )


def identity_projection_catalog_identities(
    projection: ExternalSourceIdentityProjection,
) -> tuple[ExternalSourceCatalogIdentity, ...]:
    """Normalize one content-free discovery projection into catalog identities."""

    return external_source_identity_projection(
        source=projection.source,
        source_key=projection.source_key,
        title=projection.title,
        sections=(
            (section.key, section.title, section.tag, section.label)
            for section in projection.sections
        ),
        nlab_aliases=projection.nlab_aliases,
    )


def legacy_reference_identity_projection(
    document: ExternalSourceDocument,
) -> tuple[ExternalSourceCatalogIdentity, ...]:
    """Reconstruct one pre-0091 identity projection from canonical stored rows."""

    return external_source_identity_projection(
        source=document.source,
        source_key=document.source_key,
        title=document.title,
        sections=(
            (section.section_key, section.title, section.tag, section.label)
            for section in document.sections
        ),
        nlab_aliases=(alias.alias for alias in document.nlab_aliases),
    )


def external_source_identity_projection(
    *,
    source: str,
    source_key: str,
    title: str,
    sections: Iterable[tuple[str, str | None, str | None, str | None]],
    nlab_aliases: Iterable[str] = (),
) -> tuple[ExternalSourceCatalogIdentity, ...]:
    """Build the historical catalog contribution from canonical row-shaped data."""

    catalog = ExternalSourceReferenceCatalog()
    if source == ExternalSource.NLAB.value:
        catalog.add(
            source="nlab",
            lookup=title,
            title=title,
            source_key=source_key,
        )
        for section_key, section_title, _tag, label in sections:
            add_nlab_section_identities(
                catalog,
                source_key=source_key,
                title=title,
                section_key=section_key,
                section_title=section_title,
                label=label,
            )
        for alias in nlab_aliases:
            catalog.add(
                source="nlab",
                lookup=alias,
                title=title,
                source_key=source_key,
            )
    elif source == ExternalSource.STACKS.value:
        for _section_key, _section_title, tag, label in sections:
            if tag:
                full_label = (
                    f"{PurePosixPath(source_key).stem}-{label}" if label else None
                )
                add_stacks_tag_identity(
                    catalog,
                    source_key=source_key,
                    tag=tag,
                    full_label=full_label,
                )
    elif source == ExternalSource.WIKIPEDIA.value:
        add_wikipedia_identities(
            catalog,
            path=source_key,
            title=title,
            sections=(
                (section_key, section_title)
                for section_key, section_title, _tag, _label in sections
            ),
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
