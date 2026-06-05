"""Shared extraction of reference mentions from free-form LaTeX text."""

from __future__ import annotations

from typing import Any

from doc_processing.latex_utils.references.mention_contracts import ReferenceMention
from doc_processing.latex_utils.references.parsing import (
    TEXTUAL_LABEL_TOKEN as TEXTUAL_LABEL_TOKEN,
)
from doc_processing.latex_utils.references.parsing import (
    extract_reference_mentions_from_text,
)
from doc_processing.latex_utils.references.policy import ReferencePolicy

from ...reference_linking.legacy_payloads import reference_mention_to_payload


def extract_references_from_text(
    text: str, *, reference_policy: ReferencePolicy
) -> list[dict[str, Any]]:
    refs: list[dict[str, Any]] = []
    for mention in extract_reference_mentions_from_text(
        text,
        reference_policy=reference_policy,
    ):
        refs.extend(_legacy_payloads_from_mention(mention))
    return refs


def _legacy_payloads_from_mention(mention: ReferenceMention) -> list[dict[str, Any]]:
    payload = reference_mention_to_payload(mention)
    if (
        mention.kind != "semantic"
        or len(mention.citation_items) <= 1
        or "citation_items" in mention.metadata
    ):
        return [payload]

    payload.pop("_citation_items", None)
    return [
        {
            **payload,
            "_citation_item": citation_item,
        }
        for citation_item in mention.citation_items
    ]
