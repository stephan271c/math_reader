#!/usr/bin/env python3
"""Low-level LaTeX reference parsing helpers shared by extraction and tests."""

from __future__ import annotations

import re
from typing import Any


STATEMENT_ENVIRONMENTS = {
    "definition": ["definition", "defn", "def"],
    "notation": ["notation", "notn"],
    "algorithm": ["algorithm", "alg", "algo"],
    "example": ["example", "ex"],
    "exercise": ["exercise"],
    "problem": ["problem", "prob"],
    "remark": ["remark", "rem"],
    "observation": ["observation", "obs"],
    "assumption": ["assumption"],
    "lemma": ["lemma", "lem"],
    "proposition": ["proposition", "prop"],
    "theorem": ["theorem", "thm"],
    "corollary": ["corollary", "cor"],
    "conjecture": ["conjecture", "conj"],
    "claim": ["claim"],
}

TYPE_ALIASES: dict[str, str] = {}
for canonical, variants in STATEMENT_ENVIRONMENTS.items():
    TYPE_ALIASES[canonical] = canonical
    for variant in variants:
        TYPE_ALIASES[variant] = canonical

# Additional shorthand observed in textual references and theorem titles.
TYPE_ALIASES.update(
    {
        "assump": "assumption",
        "coro": "corollary",
    }
)

ABSOLUTE_TYPE_GROUP = "|".join(sorted(TYPE_ALIASES.keys(), key=len, reverse=True))

ABSOLUTE_REFERENCE_RE = re.compile(
    rf"\b(?P<type>{ABSOLUTE_TYPE_GROUP})(?:s)?\b"
    r"\.?"
    r"(?:\s+(?:no\.?|number))?"
    r"\s*[:#]?\s*"
    r"[\(\[]?\s*"
    r"(?P<label>"
    r"[A-Za-z]?\d+(?:\.(?:\d+|[A-Za-z]|\([A-Za-z]\)))*(?:[A-Za-z])?"
    r"|[A-Za-z]\.\d+(?:\.(?:\d+|[A-Za-z]|\([A-Za-z]\)))*(?:[A-Za-z])?"
    r")"
    r"\s*[\)\]]?",
    re.IGNORECASE,
)

SUBITEM_TRAILING_RE = re.compile(
    r"(?:\.\(\s*[a-zivxlcdm]+\s*\)|\(\s*[a-zivxlcdm]+\s*\))$",
    re.IGNORECASE,
)
EQUATION_PAREN_SEGMENT_RE = re.compile(r"\(\s*([A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*)\s*\)")
EQUATION_SUFFIX_STYLE_RE = re.compile(
    r"^\s*\(\s*[A-Za-z]?\d+(?:\.\d+)+\s*\)\s*\(\s*(?:[ivxlcdm]+|[a-z])\s*\)\s*$",
    re.IGNORECASE,
)
EQUATION_STYLE_RE = re.compile(
    r"^\s*(?:Eq(?:uation)?\.?\s*)?"
    r"\(\s*[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*\s*\)"
    r"(?:\s*(?:,|and|-)\s*\(\s*[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*\s*\))*\s*$",
    re.IGNORECASE,
)
BRACKET_GROUP_RE = re.compile(r"\[([^\]]+)\]")
CITE_COMMAND_RE = re.compile(
    r"\\cite[a-zA-Z*]*\s*(?:\[[^\]]*\]\s*)?(?:\[[^\]]*\]\s*)?\{(?P<keys>[^}]+)\}"
)


def normalize_type(raw_type: Any) -> str | None:
    if not isinstance(raw_type, str):
        return None
    compact = re.sub(r"[^a-z]", "", raw_type.lower())
    if not compact:
        return None
    if compact in TYPE_ALIASES:
        return TYPE_ALIASES[compact]
    if compact.endswith("s") and compact[:-1] in TYPE_ALIASES:
        return TYPE_ALIASES[compact[:-1]]
    return None


def normalize_label(raw_label: Any) -> str | None:
    if raw_label is None:
        return None
    text = str(raw_label).strip()
    if not text:
        return None
    text = text.strip("()[]{}")
    text = re.sub(r"\s+", "", text)
    return text.lower() if text else None


def normalize_reference_label(raw_label: Any) -> str | None:
    normalized = normalize_label(raw_label)
    if not normalized:
        return None

    current = normalized
    while True:
        candidate = SUBITEM_TRAILING_RE.sub("", current).rstrip(".")
        if candidate == current:
            break
        current = candidate

    return current or None


def _mask_citations(text: str) -> str:
    chars = list(text)
    for match in CITE_COMMAND_RE.finditer(text):
        for idx in range(match.start(), match.end()):
            chars[idx] = " "
    return "".join(chars)


def _has_clean_boundaries(text: str, start: int, end: int) -> bool:
    if start > 0:
        prev = text[start - 1]
        if prev.isalnum() or prev in {"\\", "_"}:
            return False
    if end < len(text):
        nxt = text[end]
        if nxt.isalnum() or nxt == "_":
            return False
    return True


def find_absolute_references(raw_text: Any, *, mode: str = "legacy") -> list[dict[str, str]]:
    if not isinstance(raw_text, str):
        return []
    if mode not in {"legacy", "guarded", "off"}:
        raise ValueError(f"Unsupported absolute reference mode: {mode}")
    if mode == "off":
        return []

    scan_text = raw_text if mode == "legacy" else _mask_citations(raw_text)
    matches: list[dict[str, str]] = []
    for match in ABSOLUTE_REFERENCE_RE.finditer(scan_text):
        parsed_type = normalize_type(match.group("type"))
        parsed_label = normalize_reference_label(match.group("label"))
        if not parsed_type or not parsed_label:
            continue

        raw_match = raw_text[match.start() : match.end()].strip()
        if not raw_match:
            continue

        if mode == "guarded":
            has_decimal = "." in parsed_label
            is_integer_like = bool(re.fullmatch(r"[A-Za-z]?\d+", parsed_label, re.IGNORECASE))
            if not has_decimal and not is_integer_like:
                continue
            if raw_match.endswith("]") and "[" not in raw_match:
                continue
            boundary_end = match.end()
            while boundary_end > match.start() and scan_text[boundary_end - 1].isspace():
                boundary_end -= 1
            if not _has_clean_boundaries(scan_text, match.start(), boundary_end):
                continue

        matches.append(
            {
                "raw": raw_match,
                "parsed_type": parsed_type,
                "parsed_label": parsed_label,
            }
        )
    return matches


def parse_equation_labels(raw_text: Any) -> list[str]:
    if not isinstance(raw_text, str):
        return []
    text = raw_text.strip()
    labels: list[str] = []
    seen: set[str] = set()
    for segment in EQUATION_PAREN_SEGMENT_RE.findall(text):
        normalized = normalize_reference_label(segment)
        if not normalized:
            continue
        if not re.fullmatch(r"[A-Za-z]?\d+(?:\.\d+)+", normalized, re.IGNORECASE):
            continue
        if normalized not in seen:
            seen.add(normalized)
            labels.append(normalized)

    if not labels:
        return []

    if EQUATION_STYLE_RE.match(text) or EQUATION_SUFFIX_STYLE_RE.match(text):
        return labels
    if re.search(r"\bEq(?:uation)?\b", text, re.IGNORECASE):
        return labels
    if re.fullmatch(r"\s*(?:\(\s*[A-Za-z]?\d+(?:\.\d+)+\s*\)\s*)+", text):
        return labels
    if re.search(r"\(\s*[A-Za-z]?\d+(?:\.\d+)+\s*\)\s*\(\s*[a-zivxlcdm]+\s*\)", text, re.IGNORECASE):
        return labels

    # Conservative fallback: keep single parenthesized equation-like mention.
    if len(labels) == 1 and re.search(r"\(\s*[A-Za-z]?\d+(?:\.\d+)+\s*\)", text):
        return labels

    return []


def parse_bracket_citation_items(raw_text: Any) -> list[str]:
    if not isinstance(raw_text, str):
        return []

    items: list[str] = []
    seen: set[str] = set()
    for match in BRACKET_GROUP_RE.finditer(raw_text):
        payload = match.group(1)
        tokens = [token.strip() for token in payload.split(",") if token.strip()]
        if not tokens:
            continue
        for token in tokens:
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9:-]*|\d+", token):
                continue
            if token not in seen:
                seen.add(token)
                items.append(token)

    return items
