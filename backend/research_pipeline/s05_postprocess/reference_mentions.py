"""Research-only dictionary projection for canonical TeX reference mentions."""

from __future__ import annotations

from typing import Any

from doc_processing.latex_utils.references.policy import ReferencePolicy
from doc_processing.tex_source.latex_utils.references.mentions import (
    extract_reference_mentions_from_text,
)
from doc_processing.tex_source.reference_linking.mention_contracts import (
    ReferenceMention,
)


def _payload_from_mention(mention: ReferenceMention) -> dict[str, Any]:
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
        if mention.locator is not None:
            payload["citation_statement_number"] = mention.metadata.get(
                "citation_statement_number", mention.locator
            )
            payload["citation_locator"] = mention.metadata.get(
                "citation_locator", mention.locator
            )
        if "citation_statement_name" in mention.metadata:
            payload["citation_statement_name"] = mention.metadata[
                "citation_statement_name"
            ]
    elif mention.ref_type is not None:
        payload["_parsed_type"] = mention.ref_type
    if mention.kind != "semantic" and mention.locator is not None:
        payload["_parsed_label"] = mention.locator
        payload["target"] = mention.locator
    if mention.label is not None:
        payload["_ref_label"] = mention.label
    if mention.command is not None:
        payload["_command"] = mention.command
    if mention.citation_items:
        payload["_citation_item"] = mention.citation_items[0]
    if mention.equation_labels:
        payload["_equation_labels"] = list(mention.equation_labels)
    if mention.confidence_tier is not None:
        payload["_confidence_tier"] = mention.confidence_tier
    for key, value in mention.metadata.items():
        if key.startswith("_"):
            payload[key] = value
    return payload


def extract_references_from_text(
    text: str,
    *,
    reference_policy: ReferencePolicy,
) -> list[dict[str, Any]]:
    return [
        _payload_from_mention(mention)
        for mention in extract_reference_mentions_from_text(
            text,
            reference_policy=reference_policy,
        )
    ]


__all__ = ["extract_references_from_text"]
