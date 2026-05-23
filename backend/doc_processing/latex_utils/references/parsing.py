"""Low-level LaTeX reference and citation parsing primitives."""

from __future__ import annotations

import re
from typing import Any, Callable

from ..statements.types import ABSOLUTE_TYPE_GROUP
from .commands import CITE_COMMAND_RE, LABEL_RE, REF_COMMAND_RE
from .normalization import normalize_reference_label_canonical

BRACKET_GROUP_RE = re.compile(r"\[([^\]]+)\]")
EQUATION_LABEL_GROUP = r"(?:[A-Za-z]?\d+(?:\.\d+)+|[A-Za-z]\.\d+(?:\.\d+)*)"
TAG_RE = re.compile(r"\\tag\*?\{([^}]*)\}")
EQUATION_MENTION_RE = re.compile(
    r"(?:\b(?:Eq(?:uation)?|System|Formula|Identity|Estimate)s?\.?\s*)?"
    rf"\(\s*{EQUATION_LABEL_GROUP}\s*\)"
    rf"(?:\s*\(\s*[a-zivxlcdm]+\s*\))?"
    rf"(?:\s*(?:,|and|or|-)\s*\(\s*{EQUATION_LABEL_GROUP}\s*\)\s*(?:\(\s*[a-zivxlcdm]+\s*\))?)*",
    re.IGNORECASE,
)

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
SUB_LOCATOR_RE = re.compile(
    r"\b(?P<label>item|case|part|step|clause)\s*\(?\s*(?P<value>[ivxlcdm]+|[a-z]|\d+)\s*\)?",
    re.IGNORECASE,
)
SIMPLE_NUMERIC_CITATION_RE = re.compile(r"^\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]$")
PURE_CITATION_RE = re.compile(r"^\[\s*([^\]]+)\s*\]$")
ASSUMPTION_BLOCK_RE = re.compile(r"^\s*assumptions?\b(?P<body>.*)$", re.IGNORECASE)
ASSUMPTION_RANGE_RE = re.compile(r"(?P<start>\d+)\s*-\s*(?P<end>\d+)")
TYPE_WITH_LABEL_RE = re.compile(
    rf"\b(?P<type>{ABSOLUTE_TYPE_GROUP})\b\.?"
    r"(?:\s+(?:no\.?|number))?"
    r"\s*[:#]?\s*"
    r"[\(\[]?\s*"
    r"(?P<label>[A-Za-z]?\d+(?:\.\d+)*(?:\([a-zivxlcdm]+\))?|[A-Za-z]\.\d+(?:\.\d+)*)",
    re.IGNORECASE,
)
LOCATOR_TOKEN_RE = re.compile(
    r"^[A-Za-z]?\d+(?:\.\d+)*(?:\([a-zivxlcdm]+\))?$", re.IGNORECASE
)
NormalizeTypeFn = Callable[[Any], str | None]
NormalizeReferenceLabelFn = Callable[[Any], str | None]


def _mask_structured_reference_commands(text: str) -> str:
    chars = list(text)
    for pattern in (LABEL_RE, REF_COMMAND_RE, CITE_COMMAND_RE):
        for match in pattern.finditer(text):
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


def _normalize_citation_item(raw_item: Any) -> str | None:
    value = str(raw_item or "").strip().strip("{}")
    if not value:
        return None
    value = re.sub(r"\s+", "", value)
    return value or None


def _append_unique(items: list[str], seen: set[str], raw_item: Any) -> None:
    item = _normalize_citation_item(raw_item)
    if item and item not in seen:
        seen.add(item)
        items.append(item)


def _extract_bracket_groups(raw_text: Any) -> list[str]:
    if not isinstance(raw_text, str):
        return []
    return [match.group(1).strip() for match in BRACKET_GROUP_RE.finditer(raw_text)]


def _is_citation_id_token(token: str) -> bool:
    stripped = token.strip()
    if not stripped:
        return False
    return bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9:-]*|\d+", stripped))


def _is_locator_token(token: str) -> bool:
    stripped = token.strip()
    if not stripped:
        return False
    if LOCATOR_TOKEN_RE.fullmatch(stripped):
        return True
    return bool(
        TYPE_WITH_LABEL_RE.search(stripped)
        or re.search(rf"\b(?:{ABSOLUTE_TYPE_GROUP})\b", stripped, re.IGNORECASE)
    )


def _citation_numeric_indices(citation: Any) -> set[str]:
    if not isinstance(citation, str):
        return set()
    match = SIMPLE_NUMERIC_CITATION_RE.match(citation.strip())
    if not match:
        return set()
    return {token.strip().lower() for token in match.group(1).split(",")}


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

    scan_text = (
        raw_text if mode == "legacy" else _mask_structured_reference_commands(raw_text)
    )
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
            is_integer_like = bool(
                re.fullmatch(r"[A-Za-z]?\d+", parsed_label, re.IGNORECASE)
            )
            if not has_decimal and not is_integer_like:
                continue
            if raw_match.endswith("]") and "[" not in raw_match:
                continue
            boundary_end = match.end()
            while (
                boundary_end > match.start() and scan_text[boundary_end - 1].isspace()
            ):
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
    if re.search(
        rf"\(\s*{EQUATION_LABEL_GROUP}\s*\)\s*\(\s*[a-zivxlcdm]+\s*\)",
        text,
        re.IGNORECASE,
    ):
        return labels
    if len(labels) == 1 and re.search(rf"\(\s*{EQUATION_LABEL_GROUP}\s*\)", text):
        return labels

    return []


def parse_sub_locator(raw_text: Any) -> str | None:
    if not isinstance(raw_text, str):
        return None

    match = SUB_LOCATOR_RE.search(raw_text)
    if not match:
        return None

    label = match.group("label").lower()
    value = match.group("value").lower()
    return f"{label} {value}"


def parse_citation_groups(raw_text: Any) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    for payload in _extract_bracket_groups(raw_text):
        tokens = [token.strip() for token in payload.split(",") if token.strip()]
        if not tokens:
            continue

        citation_items: list[str] = []
        locator_tokens: list[str] = []
        first = tokens[0]
        if _is_citation_id_token(first):
            normalized_first = _normalize_citation_item(first)
            if normalized_first:
                citation_items.append(normalized_first)
        else:
            locator_tokens.append(first)

        for token in tokens[1:]:
            if token.isdigit() and first.isdigit():
                normalized_token = _normalize_citation_item(token)
                if normalized_token:
                    citation_items.append(normalized_token)
            elif _is_locator_token(token):
                locator_tokens.append(token)
            elif _is_citation_id_token(token):
                normalized_token = _normalize_citation_item(token)
                if normalized_token:
                    citation_items.append(normalized_token)
            else:
                locator_tokens.append(token)

        groups.append(
            {
                "payload": payload,
                "citation_items": citation_items,
                "locator_text": ", ".join(locator_tokens) if locator_tokens else None,
            }
        )

    return groups


def extract_citation_token(raw_text: Any, citation: Any) -> str | None:
    if isinstance(citation, str) and citation.strip():
        stripped = citation.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            return stripped
        command_items = parse_citation_command_items(stripped)
        if command_items:
            return f"[{', '.join(command_items)}]"
        return stripped
    groups = parse_citation_groups(raw_text)
    if not groups:
        command_items = parse_citation_command_items(raw_text)
        if command_items:
            return f"[{', '.join(command_items)}]"
        return None
    first_payload = groups[0].get("payload")
    return f"[{first_payload}]" if isinstance(first_payload, str) else None


def parse_pure_citation(raw_text: Any) -> list[str]:
    if not isinstance(raw_text, str):
        return []
    match = PURE_CITATION_RE.match(raw_text.strip())
    if not match:
        return []
    payload = match.group(1)
    parts = [part.strip() for part in payload.split(",")]
    items: list[str] = []
    seen: set[str] = set()
    for part in parts:
        _append_unique(items, seen, part)
    return items


def parse_citation_command_items(raw_text: Any) -> list[str]:
    if not isinstance(raw_text, str):
        return []

    items: list[str] = []
    seen: set[str] = set()
    for match in CITE_COMMAND_RE.finditer(raw_text):
        for raw_item in match.group("keys").split(","):
            _append_unique(items, seen, raw_item)
    return items


def extract_citation_items(raw_text: Any, citation: Any = None) -> list[str]:
    items: list[str] = []
    seen: set[str] = set()

    for source in (raw_text, citation):
        if not isinstance(source, str) or not source.strip():
            continue
        command_items = parse_citation_command_items(source)
        if command_items:
            for raw_item in command_items:
                _append_unique(items, seen, raw_item)
            continue
        groups = parse_citation_groups(source)
        for group in groups:
            for raw_item in group.get("citation_items", []):
                _append_unique(items, seen, raw_item)
        if not groups:
            for raw_item in parse_pure_citation(source):
                _append_unique(items, seen, raw_item)

    return items


def parse_assumption_labels(raw_text: Any) -> list[str]:
    if not isinstance(raw_text, str):
        return []
    match = ASSUMPTION_BLOCK_RE.match(raw_text)
    if not match:
        return []
    body = match.group("body")
    if not body:
        return []

    labels: list[str] = []
    seen: set[str] = set()
    body_work = body
    for range_match in ASSUMPTION_RANGE_RE.finditer(body):
        start = int(range_match.group("start"))
        end = int(range_match.group("end"))
        if end >= start and (end - start) <= 200:
            for value in range(start, end + 1):
                label = str(value)
                if label not in seen:
                    seen.add(label)
                    labels.append(label)
        body_work = body_work.replace(range_match.group(0), " ")

    for number in re.findall(r"\b\d+\b", body_work):
        label = number.lstrip("0") or "0"
        if label not in seen:
            seen.add(label)
            labels.append(label)

    return labels


def should_skip_semantic_citation_parse(
    raw_text: Any,
    citation: Any,
    parsed_label: str | None,
) -> bool:
    if not isinstance(raw_text, str) or not parsed_label:
        return False
    if not re.fullmatch(r"\d+", parsed_label):
        return False

    citation_indices = _citation_numeric_indices(citation)
    if parsed_label not in citation_indices:
        return False

    type_before_bracket_pattern = re.compile(
        rf"\b(?:{ABSOLUTE_TYPE_GROUP})\b\.?\s*\[\s*{re.escape(parsed_label)}(?:\s*,\s*\d+)*\s*\]",
        re.IGNORECASE,
    )
    return bool(type_before_bracket_pattern.search(raw_text))


def extract_locator_from_citation_group(group: dict[str, Any]) -> str | None:
    locator_text = group.get("locator_text")
    if not isinstance(locator_text, str) or not locator_text.strip():
        return None
    stripped = locator_text.strip()
    typed_match = TYPE_WITH_LABEL_RE.search(stripped)
    if typed_match:
        return normalize_reference_label_canonical(typed_match.group("label"))
    if LOCATOR_TOKEN_RE.fullmatch(stripped):
        return normalize_reference_label_canonical(stripped)
    return None
