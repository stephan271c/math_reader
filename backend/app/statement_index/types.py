"""Typed response and metadata payloads emitted by the statement index.

These shapes are app-owned API/metadata contracts. They use canonical statement
display names and preserve persisted markdown offsets and one-based line
numbers as nullable fields.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, NotRequired, Self, TypedDict

from app.documents.regions import AppLineRegionPayload, AppPdfRegionPayload
from app.statement_index.identifier_presentations import (
    StatementNameIdentifierPayload,
)
from app.statement_index.location_evidence import StatementLocationEvidencePayload
from app.statement_index.normalization import StatementTypeMatchMethod
from app.statement_index.resolution import StatementNameResolutionMethod


class MentionedStatementSnapshotMetadata(TypedDict):
    """Stable SQL representation of one historical mentioned statement."""

    statement_index: int
    name: str
    reference_names: list[str]
    used_by_names: list[str]
    markdown_start_line: int | None
    markdown_end_line: int | None
    proof_markdown_start_line: int | None
    proof_markdown_end_line: int | None


@dataclass(frozen=True, slots=True)
class MentionedStatementSnapshot:
    """Immutable model-visible statement facts captured for one chat turn."""

    statement_index: int
    name: str
    reference_names: tuple[str, ...]
    used_by_names: tuple[str, ...]
    markdown_start_line: int | None
    markdown_end_line: int | None
    proof_markdown_start_line: int | None
    proof_markdown_end_line: int | None

    @classmethod
    def from_metadata(cls, value: object) -> Self:
        """Mechanically hydrate the stable application-written SQL shape."""

        if not isinstance(value, Mapping):
            raise TypeError("mentioned statement metadata must be an object")
        if frozenset(value) != {
            "statement_index",
            "name",
            "reference_names",
            "used_by_names",
            "markdown_start_line",
            "markdown_end_line",
            "proof_markdown_start_line",
            "proof_markdown_end_line",
        }:
            raise TypeError("mentioned statement metadata must have canonical keys")
        statement_index = value["statement_index"]
        name = value["name"]
        reference_names = value["reference_names"]
        used_by_names = value["used_by_names"]
        line_values = (
            value["markdown_start_line"],
            value["markdown_end_line"],
            value["proof_markdown_start_line"],
            value["proof_markdown_end_line"],
        )
        if (
            isinstance(statement_index, bool)
            or not isinstance(statement_index, int)
            or not isinstance(name, str)
            or not isinstance(reference_names, list)
            or not all(isinstance(item, str) for item in reference_names)
            or not isinstance(used_by_names, list)
            or not all(isinstance(item, str) for item in used_by_names)
            or any(
                line_value is not None
                and (isinstance(line_value, bool) or not isinstance(line_value, int))
                for line_value in line_values
            )
        ):
            raise TypeError("mentioned statement metadata is mechanically undecodable")
        return cls(
            statement_index=statement_index,
            name=name,
            reference_names=tuple(reference_names),
            used_by_names=tuple(used_by_names),
            markdown_start_line=line_values[0],
            markdown_end_line=line_values[1],
            proof_markdown_start_line=line_values[2],
            proof_markdown_end_line=line_values[3],
        )

    def to_metadata(self) -> MentionedStatementSnapshotMetadata:
        return {
            "statement_index": self.statement_index,
            "name": self.name,
            "reference_names": list(self.reference_names),
            "used_by_names": list(self.used_by_names),
            "markdown_start_line": self.markdown_start_line,
            "markdown_end_line": self.markdown_end_line,
            "proof_markdown_start_line": self.proof_markdown_start_line,
            "proof_markdown_end_line": self.proof_markdown_end_line,
        }


class StatementContextResult(TypedDict):
    """Full app response for one statement and its source locations."""

    document_id: str
    document_title: str | None
    statement_index: int
    name: str
    statement_type: str
    author_label: str | None
    system_number: str
    labels: list[dict[str, str]]
    aliases: list[str]
    references: NotRequired[list[int]]
    used_by: NotRequired[list[int]]
    reference_names: NotRequired[list[str]]
    used_by_names: NotRequired[list[str]]
    statement: str
    proof: str | None
    markdown_start_offset: int | None
    markdown_end_offset: int | None
    markdown_start_line: int | None
    markdown_end_line: int | None
    page_indices: list[int]
    pdf_regions: list[AppPdfRegionPayload]
    line_regions: list[AppLineRegionPayload]
    statement_location: StatementLocationEvidencePayload | None
    proof_markdown_start_offset: int | None
    proof_markdown_end_offset: int | None
    proof_markdown_start_line: int | None
    proof_markdown_end_line: int | None
    proof_page_indices: list[int]
    proof_pdf_regions: list[AppPdfRegionPayload]
    proof_line_regions: list[AppLineRegionPayload]
    proof_location: StatementLocationEvidencePayload | None
    snippet: str | None


class StatementRetrievalMetadataResult(TypedDict):
    """Lean graph metadata nested under an ordinary retrieved chunk."""

    name: str
    references: list[str]
    used_by: list[str]


class StatementMarkdownLocation(TypedDict):
    """Nullable markdown span using persisted offsets and one-based lines."""

    start_line: int | None
    end_line: int | None
    start_offset: int | None
    end_offset: int | None


MARKDOWN_LOCATION_KEYS = (
    "start_line",
    "end_line",
    "start_offset",
    "end_offset",
)


def statement_markdown_location(
    *,
    start_line: int | None,
    end_line: int | None,
    start_offset: int | None,
    end_offset: int | None,
) -> StatementMarkdownLocation:
    return {
        "start_line": start_line,
        "end_line": end_line,
        "start_offset": start_offset,
        "end_offset": end_offset,
    }


class StatementRelationshipResult(TypedDict):
    """Minimal relationship target exposed in detailed statement responses."""

    document_id: str
    statement_index: int
    citation_id: str
    name: str
    statement_type: str
    author_label: str | None
    system_number: str


class StatementSearchResult(TypedDict):
    """Compact search response returned to model-facing statement tools."""

    document_id: str
    document_title: str
    name: str
    statement: str
    proof: str | None
    markdown_location: StatementMarkdownLocation
    proof_markdown_location: StatementMarkdownLocation
    equations: list[Any]
    references: list[str]
    used_by: list[str]
    name_resolution: "StatementNameResolutionOutcome"


class StatementNameResolutionOutcome(TypedDict):
    """Small categorical projection safe for model-facing search output."""

    method: StatementNameResolutionMethod
    type_match_method: StatementTypeMatchMethod | None
    ambiguous: bool
    candidate_count: int


class StatementSearchSourceTarget(TypedDict):
    """Highlight target for one source span in a statement search artifact."""

    kind: str
    label: str
    page_indices: list[int]
    line_regions: list[AppLineRegionPayload]
    pdf_regions: list[AppPdfRegionPayload]


class StatementSearchSourceArtifact(TypedDict):
    """Tool-call source artifact that lets clients highlight statement regions."""

    toolCallId: str | None
    document_id: str
    document_title: str
    statement_index: int
    name: str
    statement_type: str
    author_label: str | None
    system_number: str
    identifiers: list[StatementNameIdentifierPayload]
    aliases: list[str]
    targets: list[StatementSearchSourceTarget]
