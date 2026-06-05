from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, TypedDict, cast

ReferenceMentionKind = Literal["absolute", "semantic", "unknown"]
ReferenceTargetKind = Literal[
    "statement",
    "equation",
    "bibliography",
    "label",
    "non_math",
]
ReferenceResolutionStatus = Literal["linked", "unlinked", "out_of_scope"]


class UsedByReferencePayload(TypedDict, total=False):
    raw: str
    kind: str
    resolved_type: str
    resolution_method: str
    resolution_confidence: str


class UsedByStatementPayload(TypedDict):
    statement_index: int
    references: list[UsedByReferencePayload]


class ReferenceResolverStatementPayload(TypedDict, total=False):
    """Statement payload shape owned by the shared reference resolver."""

    type: str
    author_label: str | None
    system_number: str | None
    inferred: bool
    statement: str
    proof: str | None
    equations: list[str]
    references: list[Any]
    index: int
    markdown_start_offset: int | None
    markdown_end_offset: int | None
    markdown_start_line: int | None
    markdown_end_line: int | None
    pdf_regions: list[dict[str, object]]
    line_regions: list[dict[str, object]]
    proof_markdown_start_offset: int | None
    proof_markdown_end_offset: int | None
    proof_markdown_start_line: int | None
    proof_markdown_end_line: int | None
    proof_pdf_regions: list[dict[str, object]]
    proof_line_regions: list[dict[str, object]]
    used_by: list[UsedByStatementPayload]


RESOLVER_STATEMENT_FIELDS = frozenset(
    {
        "type",
        "author_label",
        "system_number",
        "inferred",
        "statement",
        "proof",
        "equations",
        "references",
        "index",
        "markdown_start_offset",
        "markdown_end_offset",
        "markdown_start_line",
        "markdown_end_line",
        "pdf_regions",
        "line_regions",
        "proof_markdown_start_offset",
        "proof_markdown_end_offset",
        "proof_markdown_start_line",
        "proof_markdown_end_line",
        "proof_pdf_regions",
        "proof_line_regions",
    }
)


def build_reference_resolver_statements(
    statements: Sequence[Mapping[str, Any]],
) -> list[ReferenceResolverStatementPayload]:
    """Project inputs into the statement payload shape owned by the resolver."""
    resolver_statements: list[ReferenceResolverStatementPayload] = []
    for statement in statements:
        resolver_statement = {
            key: value
            for key, value in statement.items()
            if key in RESOLVER_STATEMENT_FIELDS
        }
        resolver_statements.append(resolver_statement)
    return cast(list[ReferenceResolverStatementPayload], resolver_statements)


@dataclass(frozen=True, slots=True)
class ReferenceMention:
    raw_text: str
    kind: ReferenceMentionKind
    ref_type: str | None = None
    locator: str | None = None
    label: str | None = None
    command: str | None = None
    citation: str | None = None
    citation_items: tuple[str, ...] = ()
    equation_labels: tuple[str, ...] = ()
    confidence_tier: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ReferenceTarget:
    target_kind: ReferenceTargetKind
    index: int
    statement_index: int | None = None
    label: str | None = None
    locator: str | None = None
    display_text: str | None = None
    payload: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ReferenceResolutionResult:
    mention: ReferenceMention
    status: ReferenceResolutionStatus
    target: ReferenceTarget | None = None
    reason: str | None = None
    candidate_count: int = 0
    candidate_targets: tuple[ReferenceTarget, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)


def _string_or_none(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _string_tuple(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        stripped = value.strip()
        return (stripped,) if stripped else ()
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(str(item).strip() for item in value if str(item).strip())


def reference_mention_from_payload(
    payload: Mapping[str, Any],
) -> ReferenceMention | None:
    raw_text = _string_or_none(payload.get("raw"))
    if raw_text is None:
        return None

    raw_kind = _string_or_none(payload.get("kind"))
    kind: ReferenceMentionKind
    if raw_kind in {"absolute", "semantic"}:
        kind = raw_kind
    else:
        kind = "unknown"

    citation_items = _string_tuple(
        payload.get("citation_items") or payload.get("_citation_items")
    )
    citation_item = _string_or_none(payload.get("_citation_item"))
    if citation_item and citation_item not in citation_items:
        citation_items = (*citation_items, citation_item)

    metadata: dict[str, Any] = {}
    for key, value in payload.items():
        if key.startswith("_"):
            metadata[key] = value
    for key in (
        "citation_items",
        "citation_statement_type",
        "citation_statement_number",
        "citation_locator",
        "citation_statement_name",
    ):
        if key in payload:
            metadata[key] = payload.get(key)
    if "target" in payload:
        metadata["target"] = payload.get("target")

    return ReferenceMention(
        raw_text=raw_text,
        kind=kind,
        ref_type=_string_or_none(
            payload.get("_parsed_type") or payload.get("citation_statement_type")
        ),
        locator=_string_or_none(
            payload.get("_parsed_label")
            or payload.get("citation_statement_number")
            or payload.get("citation_locator")
            or payload.get("target")
        ),
        label=_string_or_none(payload.get("_ref_label")),
        command=_string_or_none(payload.get("_command")),
        citation=_string_or_none(payload.get("citation")),
        citation_items=citation_items,
        equation_labels=_string_tuple(
            payload.get("_equation_labels") or payload.get("equation_labels")
        ),
        confidence_tier=_string_or_none(
            payload.get("_confidence_tier") or payload.get("confidence_tier")
        ),
        metadata=metadata,
    )


def reference_mention_to_payload(mention: ReferenceMention) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "raw": mention.raw_text,
        "kind": mention.kind,
        "citation": mention.citation,
        "target": mention.metadata.get("target"),
    }
    if mention.kind == "semantic":
        if mention.ref_type is not None:
            payload["citation_statement_type"] = mention.metadata.get(
                "citation_statement_type", mention.ref_type
            )
        if "citation_statement_number" in mention.metadata:
            payload["citation_statement_number"] = mention.metadata[
                "citation_statement_number"
            ]
        elif mention.locator is not None and "citation_locator" not in mention.metadata:
            payload["citation_statement_number"] = mention.locator
        if "citation_locator" in mention.metadata:
            payload["citation_locator"] = mention.metadata["citation_locator"]
        elif mention.locator is not None:
            payload["citation_locator"] = mention.locator
        if "citation_statement_name" in mention.metadata:
            payload["citation_statement_name"] = mention.metadata[
                "citation_statement_name"
            ]
    elif mention.ref_type is not None:
        payload["_parsed_type"] = mention.ref_type
    if (
        mention.kind != "semantic"
        and mention.locator is not None
        and mention.command is None
    ):
        payload["_parsed_label"] = mention.locator
        payload["target"] = mention.locator
    if mention.label is not None:
        payload["_ref_label"] = mention.label
    if mention.command is not None:
        payload["_command"] = mention.command
    if mention.citation_items:
        if "citation_items" in mention.metadata:
            payload["citation_items"] = list(mention.citation_items)
        elif len(mention.citation_items) > 1:
            payload["_citation_items"] = list(mention.citation_items)
        payload["_citation_item"] = mention.citation_items[0]
    if mention.equation_labels:
        payload["_equation_labels"] = list(mention.equation_labels)
    if mention.confidence_tier is not None:
        payload["_confidence_tier"] = mention.confidence_tier
    for key, value in mention.metadata.items():
        if key.startswith("_"):
            payload[key] = value
    return payload


def reference_resolution_to_legacy_payload(
    result: ReferenceResolutionResult,
    *,
    base_payload: Mapping[str, Any],
) -> dict[str, Any]:
    payload = dict(base_payload)
    target = result.target

    payload["candidate_count"] = (
        0 if result.status == "out_of_scope" else result.candidate_count
    )
    payload["resolution_status"] = result.status

    if result.status == "linked" and target is not None:
        payload["target_collection"] = (
            "statements" if target.target_kind == "statement" else "ref_objects"
        )
        payload["target_index"] = (
            target.statement_index
            if target.statement_index is not None
            else target.index
        )
        payload["target"] = (
            target.display_text or target.locator
            if target.target_kind == "statement"
            else None
        )
        payload["orphaned"] = False
        payload["orphan_reason"] = None
    else:
        payload["target_collection"] = None
        payload["target_index"] = None
        payload["orphaned"] = True
        payload["orphan_reason"] = result.reason

    scope_reason = result.metadata.get("scope_reason")
    if target is not None and target.target_kind == "non_math":
        payload["ref_scope"] = "non_math"
        payload["out_of_scope_reason"] = scope_reason
    elif result.status == "out_of_scope" or scope_reason:
        payload["ref_scope"] = "non_math"
        payload["out_of_scope_reason"] = scope_reason or result.reason
    else:
        payload["ref_scope"] = "math"
        payload["out_of_scope_reason"] = None

    if result.status == "out_of_scope":
        payload["orphan_reason"] = "out_of_scope"

    return payload


__all__ = [
    "ReferenceMention",
    "ReferenceMentionKind",
    "ReferenceResolutionResult",
    "ReferenceResolutionStatus",
    "ReferenceResolverStatementPayload",
    "ReferenceTarget",
    "ReferenceTargetKind",
    "RESOLVER_STATEMENT_FIELDS",
    "UsedByReferencePayload",
    "UsedByStatementPayload",
    "build_reference_resolver_statements",
    "reference_mention_from_payload",
    "reference_mention_to_payload",
    "reference_resolution_to_legacy_payload",
]
