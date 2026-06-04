"""Shared extraction of reference mentions from free-form LaTeX text."""

from __future__ import annotations

import re
from typing import Any

from doc_processing.references.contracts import (
    ReferenceMention,
    reference_mention_to_payload,
)

from ..statements.types import ABSOLUTE_TYPE_GROUP
from .commands import CITE_COMMAND_RE, REF_COMMAND_RE
from .policy import ReferencePolicy
from .parsing import extract_reference_mentions_from_text
from .normalization import (
    normalize_reference_label_verbatim,
    normalize_type,
)

TEXTUAL_LABEL_TOKEN = (
    r"(?:"
    r"[A-Za-z]?\d+(?:\.(?:\d+|[A-Za-z]|\([A-Za-z]\)))*(?:[A-Za-z])?"
    r"|[A-Za-z]\.\d+(?:\.(?:\d+|[A-Za-z]|\([A-Za-z]\)))*(?:[A-Za-z])?"
    r")"
)
GROUPED_TEXTUAL_REFERENCE_RE = re.compile(
    rf"\b(?P<type>{ABSOLUTE_TYPE_GROUP})(?:s)?\b"
    r"\.?"
    r"(?:\s+(?:no\.?|number))?"
    r"\s*[:#]?\s*"
    r"(?P<body>"
    rf"[\(\[]?\s*{TEXTUAL_LABEL_TOKEN}\s*[\)\]]?"
    rf"(?:"
    r"(?:\s*(?:,|;|\band\b|\bor\b|-)\s*)+"
    rf"[\(\[]?\s*{TEXTUAL_LABEL_TOKEN}\s*[\)\]]?"
    r")+"
    r")",
    re.IGNORECASE,
)


def _split_label_list(raw_labels: str) -> list[str]:
    labels: list[str] = []
    for token in raw_labels.split(","):
        stripped = token.strip()
        if stripped:
            labels.append(stripped)
    return labels


def _textual_confidence_tier(raw_match: str, parsed_label: str) -> str:
    raw = raw_match.strip()
    if not raw or not parsed_label:
        return "low"

    if (raw.endswith("]") and "[" not in raw) or (raw.endswith(")") and "(" not in raw):
        return "low"

    if "." in parsed_label:
        return "high"

    if re.fullmatch(r"[A-Za-z]?\d+", parsed_label):
        numeric_part = re.sub(r"[A-Za-z]", "", parsed_label)
        if len(numeric_part) >= 2:
            return "high"
        return "medium"

    return "low"


def _mask_textual_commands(text: str) -> str:
    chars = list(text)
    for pattern in (REF_COMMAND_RE, CITE_COMMAND_RE):
        for match in pattern.finditer(text):
            for idx in range(match.start(), match.end()):
                chars[idx] = " "
    return "".join(chars)


def _find_grouped_textual_absolute_references(
    text: str, *, mode: str
) -> list[dict[str, Any]]:
    if mode == "off":
        return []

    scan_text = _mask_textual_commands(text) if mode == "guarded" else text
    refs: list[dict[str, Any]] = []
    for match in GROUPED_TEXTUAL_REFERENCE_RE.finditer(scan_text):
        raw = text[match.start() : match.end()].strip()
        if not raw:
            continue

        first_locator_match = re.search(TEXTUAL_LABEL_TOKEN, raw)
        if not first_locator_match:
            continue

        parsed_label = normalize_reference_label_verbatim(first_locator_match.group(0))
        parsed_type = normalize_type(match.group("type"))
        if not parsed_type or not parsed_label:
            continue

        refs.append(
            {
                "raw": raw,
                "kind": "absolute",
                "citation": None,
                "target": None,
                "_parsed_type": parsed_type,
                "_parsed_label": parsed_label,
                "_textual_absolute": True,
                "_textual_grouped": True,
                "_confidence_tier": _textual_confidence_tier(raw, parsed_label),
            }
        )
    return refs


def _drop_truncated_group_members(refs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped_raws = [
        str(ref.get("raw") or "")
        for ref in refs
        if ref.get("_textual_grouped") and isinstance(ref.get("raw"), str)
    ]
    if not grouped_raws:
        return refs

    kept: list[dict[str, Any]] = []
    for ref in refs:
        if not ref.get("_textual_absolute") or ref.get("_textual_grouped"):
            kept.append(ref)
            continue

        raw = str(ref.get("raw") or "").strip()
        lowered = raw.lower()
        drop = False
        for grouped_raw in grouped_raws:
            grouped_lowered = grouped_raw.lower()
            if grouped_lowered == lowered or not grouped_lowered.startswith(lowered):
                continue
            remainder = grouped_raw[len(raw) :]
            if re.match(r"^\s*(?:,|;|\band\b|\bor\b|-)", remainder, re.IGNORECASE):
                drop = True
                break
        if not drop:
            kept.append(ref)
    return kept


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
