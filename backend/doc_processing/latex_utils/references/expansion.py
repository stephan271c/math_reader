"""Expansion helpers for grouped textual references.

Expanded references preserve the original reference payload and mark derived
atomic members with ``grouped_atomic`` and ``derived_from_raw``. Expansion is
conservative: a single ambiguous unit is left unchanged, while multi-unit input
keeps independently derived unit refs for later validation.
"""

from __future__ import annotations

import re
from typing import Any

from ..statements.types import ABSOLUTE_TYPE_GROUP
from .normalization import (
    normalize_reference_label_canonical as normalize_reference_label,
    normalize_type,
)
from .parsing import parse_equation_labels

TYPE_TOKEN_RE = re.compile(
    rf"\b(?P<type>{ABSOLUTE_TYPE_GROUP})(?P<plural>s)?\b\.?",
    re.IGNORECASE,
)
LEADING_DELIMITER_RE = re.compile(r"^\s*(?:[,;:]|\band\b|\bor\b)+\s*", re.IGNORECASE)
TRAILING_DELIMITER_RE = re.compile(
    r"(?:\s*(?:[,;:]|\band\b|\bor\b))+?\s*$", re.IGNORECASE
)
UNIT_PREFIX_RE = re.compile(
    rf"^\s*(?:(?:[,;:]|\band\b|\bor\b)\s*)*(?P<type>{ABSOLUTE_TYPE_GROUP})(?P<plural>s)?\b\.?\s*",
    re.IGNORECASE,
)
UNIT_SPLIT_RE = re.compile(r"\s*(?:,\s*|\band\b\s*|\bor\b\s*|;\s*)+\s*", re.IGNORECASE)
LOCATOR_TOKEN_RE = re.compile(
    r"^[\(\[]?\s*"
    r"(?P<label>"
    r"[A-Za-z]?\d+(?:\.(?:\d+|[A-Za-z]|\([A-Za-z]\)))*(?:[A-Za-z])?"
    r"|[A-Za-z]\.\d+(?:\.(?:\d+|[A-Za-z]|\([A-Za-z]\)))*(?:[A-Za-z])?"
    r")"
    r"\s*[\)\]]?$",
    re.IGNORECASE,
)
LABEL_RANGE_RE = re.compile(
    r"^\s*"
    r"(?P<left>[A-Za-z]?\d+(?:\.\d+)*|[A-Za-z]\.\d+(?:\.\d+)*)"
    r"\s*-\s*"
    r"(?P<right>[A-Za-z]?\d+(?:\.\d+)*|[A-Za-z]\.\d+(?:\.\d+)*)"
    r"\s*$",
    re.IGNORECASE,
)
MAX_ENUMERATED_RANGE = 200


def _trim_unit_text(text: str) -> str:
    trimmed = LEADING_DELIMITER_RE.sub("", text).strip()
    trimmed = TRAILING_DELIMITER_RE.sub("", trimmed).strip()
    return trimmed


def split_grouped_reference_units(raw_text: Any) -> list[str]:
    """Split grouped prose at repeated statement-type tokens."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        return []

    matches = list(TYPE_TOKEN_RE.finditer(raw_text))
    if len(matches) <= 1:
        trimmed = raw_text.strip()
        return [trimmed] if trimmed else []

    units: list[str] = []
    for idx, match in enumerate(matches):
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw_text)
        unit = _trim_unit_text(raw_text[start:end])
        if unit:
            units.append(unit)
    return units or [raw_text.strip()]


def _expand_numeric_range(left: str, right: str) -> list[str] | None:
    """Expand same-prefix numeric label ranges without guessing new prefixes."""
    left_segments = [segment for segment in left.split(".") if segment]
    right_segments = [segment for segment in right.split(".") if segment]
    if not left_segments or left_segments[:-1] != right_segments[:-1]:
        return None

    left_tail = left_segments[-1]
    right_tail = right_segments[-1]
    if not (left_tail.isdigit() and right_tail.isdigit()):
        prefix_match_left = re.fullmatch(
            r"(?P<prefix>[A-Za-z]?)(?P<number>\d+)", left_tail
        )
        prefix_match_right = re.fullmatch(
            r"(?P<prefix>[A-Za-z]?)(?P<number>\d+)", right_tail
        )
        if not prefix_match_left or not prefix_match_right:
            return None
        if (
            prefix_match_left.group("prefix").lower()
            != prefix_match_right.group("prefix").lower()
        ):
            return None
        prefix = prefix_match_left.group("prefix").lower()
        start = int(prefix_match_left.group("number"))
        end = int(prefix_match_right.group("number"))
        if end < start or (end - start) > MAX_ENUMERATED_RANGE:
            return None
        base = ".".join(left_segments[:-1])
        return [
            ".".join(filter(None, [base, f"{prefix}{value}"]))
            for value in range(start, end + 1)
        ]

    start = int(left_tail)
    end = int(right_tail)
    if end < start or (end - start) > MAX_ENUMERATED_RANGE:
        return None

    base = ".".join(left_segments[:-1])
    return [
        ".".join(filter(None, [base, str(value)])) for value in range(start, end + 1)
    ]


def _parse_locator_token(token: str) -> str | None:
    match = LOCATOR_TOKEN_RE.match(token.strip())
    if not match:
        return None
    normalized = normalize_reference_label(match.group("label"))
    if normalized and normalized.isdigit():
        return normalized.lstrip("0") or "0"
    return normalized


def _parse_unit_locators(body: str) -> list[str] | None:
    stripped = body.strip().rstrip(".,;:")
    if not stripped:
        return None

    parts = [part.strip() for part in UNIT_SPLIT_RE.split(stripped) if part.strip()]
    if not parts:
        return None

    locators: list[str] = []
    seen: set[str] = set()
    for part in parts:
        range_match = LABEL_RANGE_RE.match(part)
        if range_match:
            left = normalize_reference_label(range_match.group("left"))
            right = normalize_reference_label(range_match.group("right"))
            if not left or not right:
                return None
            expanded = _expand_numeric_range(left, right)
            if expanded is None:
                return None
            for locator in expanded:
                if locator not in seen:
                    seen.add(locator)
                    locators.append(locator)
            continue

        locator = _parse_locator_token(part)
        if not locator:
            return None
        if locator not in seen:
            seen.add(locator)
            locators.append(locator)

    return locators or None


def _make_atomic_ref(
    base_ref: dict[str, Any], *, statement_type: str, locator: str, unit_raw: str
) -> dict[str, Any]:
    atomic = dict(base_ref)
    atomic["group_member_raw"] = unit_raw
    atomic["target"] = locator
    atomic["_parsed_type"] = statement_type
    atomic["_parsed_label"] = locator
    atomic["grouped_atomic"] = True
    atomic["derived_from_raw"] = True
    return atomic


def _make_unit_ref(base_ref: dict[str, Any], unit_raw: str) -> dict[str, Any]:
    unit_ref = dict(base_ref)
    unit_ref["group_member_raw"] = unit_raw
    unit_ref["grouped_atomic"] = True
    unit_ref["derived_from_raw"] = True
    return unit_ref


def _expand_unit(base_ref: dict[str, Any], unit_raw: str) -> list[dict[str, Any]]:
    match = UNIT_PREFIX_RE.match(unit_raw)
    if not match:
        return [_make_unit_ref(base_ref, unit_raw)]

    statement_type = normalize_type(match.group("type"))
    if not statement_type:
        return [_make_unit_ref(base_ref, unit_raw)]

    body = unit_raw[match.end() :]
    locators = _parse_unit_locators(body)
    if not locators:
        return [_make_unit_ref(base_ref, unit_raw)]

    label = statement_type.title()
    return [
        _make_atomic_ref(
            base_ref,
            statement_type=statement_type,
            locator=locator,
            unit_raw=f"{label} {locator}",
        )
        for locator in locators
    ]


def expand_grouped_reference(ref: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand one absolute reference into atomic references when parsing is safe."""
    if not isinstance(ref, dict):
        return []
    if ref.get("grouped_atomic"):
        return [dict(ref)]
    if str(ref.get("kind") or "").strip().lower() != "absolute":
        return [dict(ref)]

    raw_text = ref.get("raw")
    if not isinstance(raw_text, str) or not raw_text.strip():
        return [dict(ref)]

    equation_labels = parse_equation_labels(
        raw_text, normalize_reference_label_fn=normalize_reference_label
    )
    if len(equation_labels) > 1:
        expanded_equations: list[dict[str, Any]] = []
        seen_equations: set[str] = set()
        for label in equation_labels:
            if label in seen_equations:
                continue
            seen_equations.add(label)
            atomic = dict(ref)
            atomic["raw"] = raw_text
            atomic["group_member_raw"] = f"({label})"
            atomic["target"] = label
            atomic["grouped_atomic"] = True
            atomic["derived_from_raw"] = True
            expanded_equations.append(atomic)
        return expanded_equations or [dict(ref)]

    units = split_grouped_reference_units(raw_text)
    if not units:
        return [dict(ref)]
    if len(units) == 1:
        expanded_unit = _expand_unit(ref, units[0])
        if len(expanded_unit) <= 1:
            return [dict(ref)]
        return expanded_unit

    expanded: list[dict[str, Any]] = []
    for unit in units:
        expanded.extend(_expand_unit(ref, unit))

    return expanded or [dict(ref)]


__all__ = [
    "expand_grouped_reference",
    "split_grouped_reference_units",
]
