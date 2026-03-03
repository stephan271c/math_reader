"""Extraction of reference mentions from statement/proof text."""

from __future__ import annotations

import re
from typing import Any

from latex_utils.normalization import (
    normalize_reference_label_canonical,
    normalize_reference_label_verbatim,
    normalize_type,
)
from latex_utils.reference_parsing import (
    find_absolute_references,
    parse_bracket_citation_items,
    parse_equation_labels,
)

from .constants import CITE_COMMAND_RE, EQUATION_MENTION_RE, REF_COMMAND_RE
from .policy import ReferencePolicy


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


def extract_references_from_text(text: str, *, reference_policy: ReferencePolicy) -> list[dict[str, Any]]:
    refs: list[dict[str, Any]] = []

    for match in REF_COMMAND_RE.finditer(text):
        cmd = match.group("cmd")
        for label in _split_label_list(match.group("labels")):
            refs.append(
                {
                    "raw": f"\\{cmd}{{{label}}}",
                    "kind": "absolute",
                    "citation": None,
                    "target": None,
                    "_ref_label": normalize_reference_label_canonical(label),
                    "_command": cmd.lower(),
                }
            )

    for parsed in find_absolute_references(
        text,
        mode=reference_policy.textual_absolute_mode,
        normalize_type_fn=normalize_type,
        normalize_reference_label_fn=normalize_reference_label_verbatim,
    ):
        confidence_tier = _textual_confidence_tier(parsed["raw"], parsed["parsed_label"])
        refs.append(
            {
                "raw": parsed["raw"],
                "kind": "absolute",
                "citation": None,
                "target": parsed["parsed_label"],
                "_parsed_type": parsed["parsed_type"],
                "_parsed_label": parsed["parsed_label"],
                "_textual_absolute": True,
                "_confidence_tier": confidence_tier,
            }
        )

    for match in EQUATION_MENTION_RE.finditer(text):
        raw = match.group(0).strip()
        labels = parse_equation_labels(
            raw,
            normalize_reference_label_fn=normalize_reference_label_verbatim,
        )
        if not labels:
            continue
        refs.append(
            {
                "raw": raw,
                "kind": "absolute",
                "citation": None,
                "target": None,
                "_equation_labels": labels,
            }
        )

    for match in CITE_COMMAND_RE.finditer(text):
        keys = _split_label_list(match.group("keys"))
        for key in keys:
            refs.append(
                {
                    "raw": f"\\cite{{{key}}}",
                    "kind": "semantic",
                    "citation": f"[{key}]",
                    "target": None,
                    "_citation_item": key,
                }
            )

    if reference_policy.enable_bracket_citations:
        for item in parse_bracket_citation_items(text):
            refs.append(
                {
                    "raw": f"[{item}]",
                    "kind": "semantic",
                    "citation": f"[{item}]",
                    "target": None,
                    "_citation_item": item,
                }
            )

    deduped: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str | None]] = set()
    for ref in refs:
        key = (
            str(ref.get("kind") or ""),
            str(ref.get("raw") or ""),
            ref.get("citation") if isinstance(ref.get("citation"), str) else None,
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(ref)

    return deduped
