"""Original evidence retained with generated Markdown, independently of chats.

These values are admitted from tool artifacts, never from generated note text.
The body only selects which previously observed source references are retained.
"""

from __future__ import annotations

import re
from typing import Annotated, Literal
from urllib.parse import unquote

from pydantic import BaseModel, ConfigDict, Field

from app.chat.assistant_payloads import (
    TOOL_DOCUMENT_TITLE_MAX_CHARS,
    TOOL_RESULT_PREVIEW_MAX_CHARS,
    AssistantCitationExclusionsData,
    AssistantExternalSourceArtifactEntry,
    AssistantExternalSourceToolDisplayData,
    AssistantRagCitationSource,
    AssistantRagSourcesData,
    AssistantReadFileArtifact,
    AssistantReadFileDisplayData,
    AssistantSavedArtifactReceipt,
    AssistantStatementSearchSourceData,
)
from app.chat.public_metadata import (
    PublicCitationExclusionsData,
    PublicCitationExclusionsPart,
    PublicExternalSourceToolResultPart,
    PublicRagSourcesPart,
    PublicReadFileResultPart,
    PublicStatementSearchSourcePart,
    project_public_external_source_data,
    project_public_rag_data,
    project_public_read_file_data,
    project_public_statement_source_data,
)


class _OriginalEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ArtifactReadEvidence(_OriginalEvidence):
    kind: Literal["project_read"] = "project_read"
    artifact: AssistantReadFileArtifact
    exact_model_visible_text: str


class ArtifactRetrievalEvidence(_OriginalEvidence):
    kind: Literal["retrieval"] = "retrieval"
    source: AssistantRagCitationSource


class ArtifactStatementEvidence(_OriginalEvidence):
    kind: Literal["statement"] = "statement"
    source: AssistantStatementSearchSourceData


class ArtifactExternalEvidence(_OriginalEvidence):
    kind: Literal["external"] = "external"
    entry: AssistantExternalSourceArtifactEntry


type ArtifactSourceEvidence = Annotated[
    ArtifactReadEvidence
    | ArtifactRetrievalEvidence
    | ArtifactStatementEvidence
    | ArtifactExternalEvidence,
    Field(discriminator="kind"),
]

type _SourceIdentity = tuple[Literal["pdf", "external_ref", "external_url"], str]

type ProjectArtifactCitationPart = Annotated[
    PublicReadFileResultPart
    | PublicRagSourcesPart
    | PublicStatementSearchSourcePart
    | PublicExternalSourceToolResultPart
    | PublicCitationExclusionsPart,
    Field(discriminator="type"),
]


class ArtifactCitationProvenance(_OriginalEvidence):
    version: Literal[1] = 1
    sources: tuple[ArtifactSourceEvidence, ...] = ()

    def referenced_by(self, content: str) -> ArtifactCitationProvenance:
        """Keep source identities actually used by the current Markdown body."""
        references = {
            reference.strip().replace("\\_", "_")
            for match in re.finditer(r"\[(?:source|citation):([^\]]+)\]", content, re.I)
            for reference in match.group(1).split(",")
        }
        references.update(
            match.group(1).replace("\\_", "_")
            for match in re.finditer(r"\[(ext(?:_|\\_)\d{3,})\]", content)
        )
        references.update(
            unquote(match.group(1))
            for match in re.finditer(r"\]\(citation:([^\s)]+)\)", content, re.I)
        )
        references.update(
            match.group(1)
            for match in re.finditer(
                r"\]\((https?://[^\s]+?)\)(?=\s|[.,;:!?]|$)", content
            )
        )
        identities = {
            _source_identity(source)
            for source in self.sources
            if references.intersection(_source_references(source))
        }
        return ArtifactCitationProvenance(
            sources=tuple(
                source
                for source in self.sources
                if _source_identity(source) in identities
            )
        )

    def with_additional(
        self, additional: ArtifactCitationProvenance
    ) -> ArtifactCitationProvenance:
        """Keep exact evidence, including conflicting reuse of a compact marker.

        Conflicts remain durable so another edit cannot accidentally reintroduce
        an ambiguous reference as a unique source. Renderers omit those markers.
        """
        retained: list[ArtifactSourceEvidence] = []
        keys: list[tuple[object, ...]] = []
        for source in (*self.sources, *additional.sources):
            # Aliases are query observations, not canonical evidence identity.
            # Keep them so a later note can cite any observed spelling.
            references = _source_references(source)
            key = (_evidence_identity(source), references)
            if references and key not in keys:
                retained.append(source)
                keys.append(key)
        return ArtifactCitationProvenance(sources=tuple(retained))

    def unambiguous_sources(self) -> tuple[ArtifactSourceEvidence, ...]:
        """Reject conflicting canonical evidence, leaving aliases to CitationIndex.

        Distinct PDF targets may share a compact alias across searches. Both
        targets must reach the index so their canonical IDs remain usable and
        the shared alias remains ambiguous. External located excerpts instead
        have only a source_ref identity; a URL may contain many source windows.
        """
        sources = self.with_additional(ArtifactCitationProvenance()).sources
        evidence_by_identity: dict[
            _SourceIdentity | None, list[tuple[object, ...]]
        ] = {}
        for source in sources:
            evidence = _evidence_identity(source)
            observed = evidence_by_identity.setdefault(_source_identity(source), [])
            if evidence not in observed:
                observed.append(evidence)
        return tuple(
            source
            for source in sources
            if (
                isinstance(source, ArtifactExternalEvidence)
                and source.entry.source_ref is None
            )
            or len(evidence_by_identity[_source_identity(source)]) == 1
        )

    def public_parts(self) -> tuple[ProjectArtifactCitationPart, ...]:
        """Use the same privacy projection and renderer contracts as chat citations."""
        parts: list[ProjectArtifactCitationPart] = []
        for index, evidence in enumerate(self.unambiguous_sources()):
            part_id = f"artifact-source-{index}"
            if isinstance(evidence, ArtifactReadEvidence):
                source = evidence.artifact
                data = AssistantReadFileDisplayData(
                    document_title=source.title[:TOOL_DOCUMENT_TITLE_MAX_CHARS],
                    show_document_label=True,
                    requested_offset=source.requested_offset,
                    effective_limit=source.effective_limit,
                    start_line=source.start_line,
                    end_line=source.end_line,
                    total_lines=source.total_lines,
                    preview=evidence.exact_model_visible_text[
                        :TOOL_RESULT_PREVIEW_MAX_CHARS
                    ],
                    source=source.source,
                )
                parts.append(
                    PublicReadFileResultPart(
                        id=part_id,
                        type="data-read-file-result",
                        data=project_public_read_file_data(data),
                    )
                )
            elif isinstance(evidence, ArtifactRetrievalEvidence):
                parts.append(
                    PublicRagSourcesPart(
                        id=part_id,
                        type="data-rag-sources",
                        data=project_public_rag_data(
                            AssistantRagSourcesData(sources=(evidence.source,))
                        ),
                    )
                )
            elif isinstance(evidence, ArtifactStatementEvidence):
                parts.append(
                    PublicStatementSearchSourcePart(
                        id=part_id,
                        type="data-statement-search-source",
                        data=project_public_statement_source_data(evidence.source),
                    )
                )
            else:
                parts.append(
                    PublicExternalSourceToolResultPart(
                        id=part_id,
                        type="data-external-source-tool-result",
                        data=project_public_external_source_data(
                            AssistantExternalSourceToolDisplayData(
                                result_kind=evidence.entry.result_kind,
                                entries=(evidence.entry,),
                            )
                        ),
                    )
                )
        exclusions = self.citation_exclusions()
        if exclusions.canonical_ids or exclusions.aliases:
            parts.append(
                PublicCitationExclusionsPart(
                    id="artifact-citation-exclusions",
                    type="data-citation-exclusions",
                    data=PublicCitationExclusionsData(
                        canonicalIds=list(exclusions.canonical_ids),
                        aliases=list(exclusions.aliases),
                    ),
                )
            )
        return tuple(parts)

    def citation_exclusions(self) -> AssistantCitationExclusionsData:
        """Keep omitted conflicting evidence from making an alias look unique."""
        admitted = {_source_identity(source) for source in self.unambiguous_sources()}
        canonical_ids: set[str] = set()
        aliases: set[str] = set()
        for source in self.sources:
            identity = _source_identity(source)
            if identity in admitted:
                continue
            references = _source_references(source)
            if (
                not isinstance(source, ArtifactExternalEvidence)
                and identity is not None
            ):
                canonical_ids.add(identity[1])
                references.discard(identity[1])
            aliases.update(references)
        return AssistantCitationExclusionsData(
            canonicalIds=tuple(sorted(canonical_ids)), aliases=tuple(sorted(aliases))
        )


class ArtifactTaskResult(_OriginalEvidence):
    """Committed subagent writes and original evidence handed back to its caller."""

    kind: Literal["saved_artifacts"] = "saved_artifacts"
    receipts: tuple[AssistantSavedArtifactReceipt, ...] = ()
    citation_provenance: ArtifactCitationProvenance = Field(
        default_factory=ArtifactCitationProvenance
    )


def _source_references(source: ArtifactSourceEvidence) -> set[str]:
    if isinstance(source, ArtifactReadEvidence):
        citation = source.artifact.source
        return {citation.citation_id} if citation is not None else set()
    if isinstance(source, ArtifactExternalEvidence):
        return {source.entry.canonical_url} | (
            {source.entry.source_ref} if source.entry.source_ref is not None else set()
        )
    references = {source.source.citation_id}
    if source.source.source_ref is not None:
        references.add(source.source.source_ref)
    if isinstance(source, ArtifactRetrievalEvidence):
        references.add(source.source.chunk_id)
    return references


def _source_identity(source: ArtifactSourceEvidence) -> _SourceIdentity | None:
    if isinstance(source, ArtifactReadEvidence):
        citation = source.artifact.source
        return ("pdf", citation.citation_id) if citation is not None else None
    if isinstance(source, ArtifactExternalEvidence):
        return (
            ("external_ref", source.entry.source_ref)
            if source.entry.source_ref is not None
            else ("external_url", source.entry.canonical_url)
        )
    return ("pdf", source.source.citation_id)


def _evidence_identity(source: ArtifactSourceEvidence) -> tuple[object, ...]:
    """Compare original source content/locations, ignoring query/display metadata."""
    identity = (source.kind, _source_identity(source))
    if isinstance(source, ArtifactReadEvidence):
        artifact = source.artifact
        return (
            *identity,
            artifact.document_id,
            artifact.start_line,
            artifact.end_line,
            artifact.source.target if artifact.source is not None else None,
            source.exact_model_visible_text,
        )
    if isinstance(source, ArtifactExternalEvidence):
        entry = source.entry
        return (
            *identity,
            entry.source,
            entry.article_id,
            entry.canonical_url,
            entry.start_offset,
            entry.end_offset,
            entry.canonical_text,
            entry.exact_model_visible_text,
        )
    if isinstance(source, ArtifactRetrievalEvidence):
        item = source.source
        return (
            *identity,
            item.document_id,
            item.chunk_id,
            item.markdown_location,
            item.target,
            item.companions,
            item.snippet,
        )
    item = source.source
    return (
        *identity,
        item.document_id,
        item.statement_index,
        item.target,
        item.snippet,
    )
