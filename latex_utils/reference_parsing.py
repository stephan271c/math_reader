"""Low-level LaTeX reference parsing primitives."""

from __future__ import annotations

import re
from typing import Any, Callable

from .aliases import ABSOLUTE_TYPE_GROUP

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
EQUATION_PAREN_SEGMENT_RE = re.compile(r"\(\s*([A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*)\s*\)")
EQUATION_LABEL_GROUP = r"(?:[A-Za-z]?\d+(?:\.\d+)+|[A-Za-z]\.\d+(?:\.\d+)*)"
EQUATION_SUFFIX_STYLE_RE = re.compile(
    rf"^\s*\(\s*{EQUATION_LABEL_GROUP}\s*\)\s*\(\s*(?:[ivxlcdm]+|[a-z])\s*\)\s*$",
    re.IGNORECASE,
)
EQUATION_STYLE_RE = re.compile(
    r"^\s*(?:Eq(?:uation)?\.?\s*)?"
    rf"\(\s*{EQUATION_LABEL_GROUP}\s*\)"
    rf"(?:\s*(?:,|and|-)\s*\(\s*{EQUATION_LABEL_GROUP}\s*\))*\s*$",
    re.IGNORECASE,
)
BRACKET_GROUP_RE = re.compile(r"\[([^\]]+)\]")
SUB_LOCATOR_RE = re.compile(
    r"\b(?P<label>item|case|part|step|clause)\s*\(?\s*(?P<value>[ivxlcdm]+|[a-z]|\d+)\s*\)?",
    re.IGNORECASE,
)
CITE_COMMAND_RE = re.compile(
    r"\\cite[a-zA-Z*]*\s*(?:\[[^\]]*\]\s*)?(?:\[[^\]]*\]\s*)?\{(?P<keys>[^}]+)\}"
)
MASKED_COMMAND_RE = re.compile(
    r"\\(?:"
    r"label"
    r"|eqref|ref|cref|Cref|autoref|vref|Vref"
    r"|cite[a-zA-Z*]*\s*(?:\[[^\]]*\]\s*)?(?:\[[^\]]*\]\s*)?"
    r")\{[^}]*\}"
)

NormalizeTypeFn = Callable[[Any], str | None]
NormalizeReferenceLabelFn = Callable[[Any], str | None]


def _mask_citations(text: str) -> str:
    chars = list(text)
    for match in CITE_COMMAND_RE.finditer(text):
        for idx in range(match.start(), match.end()):
            chars[idx] = " "
    return "".join(chars)


def _mask_structured_reference_commands(text: str) -> str:
    chars = list(text)
    for match in MASKED_COMMAND_RE.finditer(text):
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
        if nxt.isalnum() or nxt in {"_", "-"}:
            return False
    return True


def find_absolute_references(
    raw_text: Any,
    *,
    mode: str = "legacy",
    normalize_type_fn: NormalizeTypeFn,
    normalize_reference_label_fn: NormalizeReferenceLabelFn,
) -> list[dict[str, str]]:
    if not isinstance(raw_text, str):
        return []
    if mode not in {"legacy", "guarded", "off"}:
        raise ValueError(f"Unsupported absolute reference mode: {mode}")
    if mode == "off":
        return []

    scan_text = raw_text if mode == "legacy" else _mask_structured_reference_commands(raw_text)
    matches: list[dict[str, str]] = []
    for match in ABSOLUTE_REFERENCE_RE.finditer(scan_text):
        parsed_type = normalize_type_fn(match.group("type"))
        parsed_label = normalize_reference_label_fn(match.group("label"))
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


def parse_absolute_reference(
    raw_text: Any,
    *,
    normalize_type_fn: NormalizeTypeFn,
    normalize_reference_label_fn: NormalizeReferenceLabelFn,
) -> tuple[str | None, str | None]:
    if not isinstance(raw_text, str):
        return None, None
    match = ABSOLUTE_REFERENCE_RE.search(raw_text)
    if not match:
        return None, None
    parsed_type = normalize_type_fn(match.group("type"))
    parsed_label = normalize_reference_label_fn(match.group("label"))
    return parsed_type, parsed_label


def parse_equation_labels(
    raw_text: Any,
    *,
    normalize_reference_label_fn: NormalizeReferenceLabelFn,
) -> list[str]:
    if not isinstance(raw_text, str):
        return []
    text = raw_text.strip()
    labels: list[str] = []
    seen: set[str] = set()
    for segment in EQUATION_PAREN_SEGMENT_RE.findall(text):
        normalized = normalize_reference_label_fn(segment)
        if not normalized:
            continue
        if not re.fullmatch(EQUATION_LABEL_GROUP, normalized, re.IGNORECASE):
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
    if re.fullmatch(rf"\s*(?:\(\s*{EQUATION_LABEL_GROUP}\s*\)\s*)+", text):
        return labels
    if re.search(rf"^\s*\(\s*{EQUATION_LABEL_GROUP}\s*\)\s*[)\]\.:,;]*\s*$", text):
        return labels
    if re.search(rf"\(\s*{EQUATION_LABEL_GROUP}\s*\)\s*\(\s*[a-zivxlcdm]+\s*\)", text, re.IGNORECASE):
        return labels
    if len(labels) == 1 and re.search(rf"\(\s*{EQUATION_LABEL_GROUP}\s*\)", text):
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


def parse_sub_locator(raw_text: Any) -> str | None:
    if not isinstance(raw_text, str):
        return None

    match = SUB_LOCATOR_RE.search(raw_text)
    if not match:
        return None

    label = match.group("label").lower()
    value = match.group("value").lower()
    return f"{label} {value}"
