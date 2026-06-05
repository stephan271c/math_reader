"""Low-level LaTeX reference and citation parsing primitives."""

from __future__ import annotations

import re
from typing import Any, Callable

from doc_processing.references.contracts import ReferenceMention

from ..statements.types import ABSOLUTE_TYPE_GROUP
from .commands import CITE_COMMAND_RE, LABEL_RE, REF_COMMAND_RE
from .normalization import (
    normalize_reference_label_canonical,
    normalize_reference_label_verbatim,
    normalize_type,
)
from .policy import ReferencePolicy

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
NormalizeTypeFn = Callable[[Any], str | None]
NormalizeReferenceLabelFn = Callable[[Any], str | None]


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


def _find_grouped_textual_reference_mentions(
    text: str, *, mode: str
) -> list[ReferenceMention]:
    if mode == "off":
        return []

    scan_text = _mask_textual_commands(text) if mode == "guarded" else text
    refs: list[ReferenceMention] = []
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
            ReferenceMention(
                raw_text=raw,
                kind="absolute",
                ref_type=parsed_type,
                locator=parsed_label,
                confidence_tier=_textual_confidence_tier(raw, parsed_label),
                metadata={
                    "target": None,
                    "_textual_absolute": True,
                    "_textual_grouped": True,
                },
            )
        )
    return refs


def _drop_truncated_group_members(
    refs: list[ReferenceMention],
) -> list[ReferenceMention]:
    grouped_raws = [
        ref.raw_text
        for ref in refs
        if ref.metadata.get("_textual_grouped") and isinstance(ref.raw_text, str)
    ]
    if not grouped_raws:
        return refs

    kept: list[ReferenceMention] = []
    for ref in refs:
        if not ref.metadata.get("_textual_absolute") or ref.metadata.get(
            "_textual_grouped"
        ):
            kept.append(ref)
            continue

        raw = ref.raw_text.strip()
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
        group_source = CITE_COMMAND_RE.sub("", source)
        groups = parse_citation_groups(group_source)
        for group in groups:
            for raw_item in group.get("citation_items", []):
                _append_unique(items, seen, raw_item)
        if not groups:
            for raw_item in parse_pure_citation(group_source):
                _append_unique(items, seen, raw_item)
        for raw_item in parse_citation_command_items(source):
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


def _parse_semantic_citation_mention(
    text: str,
    *,
    citation: object = None,
) -> ReferenceMention | None:
    citation_items = extract_citation_items(text, citation)
    if not citation_items:
        return None

    citation_token = extract_citation_token(text, citation)
    citation_groups = parse_citation_groups(text)

    from .semantics import parse_citation_statement_details

    details = parse_citation_statement_details(
        text,
        citation_token,
        citation_groups,
    )
    ref_type = _string_detail(details, "citation_statement_type")
    locator = _string_detail(
        details,
        "citation_statement_number",
    ) or _string_detail(details, "citation_locator")

    return ReferenceMention(
        raw_text=text,
        kind="semantic",
        ref_type=ref_type,
        locator=locator,
        citation=citation_token,
        citation_items=tuple(citation_items),
        metadata={"target": None, **details},
    )


def _string_detail(details: dict[str, str], key: str) -> str | None:
    value = details.get(key)
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _semantic_citation_group_mentions_from_text(text: str) -> list[ReferenceMention]:
    mentions: list[ReferenceMention] = []
    for match in BRACKET_GROUP_RE.finditer(text):
        raw_group = match.group(0)
        groups = parse_citation_groups(raw_group)
        if not groups:
            continue
        group = groups[0]
        if not group.get("citation_items"):
            continue
        if not _citation_group_items_look_structured(group):
            continue

        raw_start = match.start()
        prefix = text[: match.start()].rstrip()
        prefix_match = None
        for candidate in ABSOLUTE_REFERENCE_RE.finditer(prefix):
            if candidate.end() == len(prefix):
                prefix_match = candidate
        if prefix_match is not None:
            raw_start = prefix_match.start()

        raw = text[raw_start : match.end()].strip()
        mention = _parse_semantic_citation_mention(raw)
        if mention is None:
            continue
        if not mention.ref_type or not mention.locator:
            continue
        mentions.append(mention)
    return mentions


def _citation_group_items_look_structured(group: dict[str, Any]) -> bool:
    citation_items = group.get("citation_items")
    if not isinstance(citation_items, list):
        return False
    if len(citation_items) == 1:
        return bool(str(citation_items[0]).strip())
    for item in citation_items:
        token = str(item).strip()
        if not token:
            return False
        if token.isdigit():
            continue
        if re.search(r"\d|[:-]", token):
            continue
        if token.isalpha() and token[0].isupper():
            continue
        return False
    return True


def _is_semantic_locator_duplicate(
    mention: ReferenceMention,
    semantic_mentions: list[ReferenceMention],
) -> bool:
    if mention.kind != "absolute" or not mention.metadata.get("_textual_absolute"):
        return False
    if not mention.ref_type or not mention.locator:
        return False

    mention_locator = normalize_reference_label_canonical(mention.locator)
    if not mention_locator:
        return False

    raw = mention.raw_text.strip()
    for semantic in semantic_mentions:
        if semantic.kind != "semantic":
            continue
        if semantic.ref_type != mention.ref_type:
            continue
        semantic_locator = normalize_reference_label_canonical(semantic.locator)
        if semantic_locator != mention_locator:
            continue
        if raw and raw in semantic.raw_text:
            return True
    return False


def parse_reference_mention(
    raw_text: object,
    *,
    citation: object = None,
    reference_policy: ReferencePolicy | None = None,
) -> ReferenceMention | None:
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None
    effective_policy = reference_policy or ReferencePolicy()
    text = raw_text.strip()

    ref_match = REF_COMMAND_RE.fullmatch(text)
    if ref_match:
        labels = _split_label_list(ref_match.group("labels"))
        if not labels:
            return None
        label = labels[0]
        raw_command = ref_match.group("cmd")
        command = raw_command.lower()
        return ReferenceMention(
            raw_text=f"\\{raw_command}{{{label}}}",
            kind="absolute",
            label=normalize_reference_label_canonical(label),
            command=command,
            metadata={"target": None},
        )

    cite_match = CITE_COMMAND_RE.fullmatch(text)
    if cite_match:
        keys = _split_label_list(cite_match.group("keys"))
        if not keys:
            return None
        key = keys[0]
        return ReferenceMention(
            raw_text=f"\\cite{{{key}}}",
            kind="semantic",
            citation=f"[{key}]",
            citation_items=(key,),
            metadata={"target": None},
        )

    semantic_mention = _parse_semantic_citation_mention(text, citation=citation)
    if semantic_mention is not None:
        return semantic_mention

    equation_labels = parse_equation_labels(
        text,
        normalize_reference_label_fn=normalize_reference_label_verbatim,
    )
    if equation_labels:
        return ReferenceMention(
            raw_text=text,
            kind="absolute",
            equation_labels=tuple(equation_labels),
            metadata={"target": None},
        )

    if effective_policy.textual_absolute_mode != "off":
        parsed_type, parsed_label = parse_absolute_reference(
            text,
            normalize_type_fn=normalize_type,
            normalize_reference_label_fn=normalize_reference_label_verbatim,
        )
        if parsed_type and parsed_label:
            return ReferenceMention(
                raw_text=text,
                kind="absolute",
                ref_type=parsed_type,
                locator=parsed_label,
                confidence_tier=_textual_confidence_tier(text, parsed_label),
                metadata={"target": parsed_label, "_textual_absolute": True},
            )

    return None


def extract_reference_mentions_from_text(
    text: str,
    *,
    reference_policy: ReferencePolicy,
) -> list[ReferenceMention]:
    mentions: list[ReferenceMention] = []
    semantic_group_mentions = _semantic_citation_group_mentions_from_text(text)
    mentions.extend(semantic_group_mentions)

    for match in REF_COMMAND_RE.finditer(text):
        cmd = match.group("cmd")
        for label in _split_label_list(match.group("labels")):
            mention = parse_reference_mention(
                f"\\{cmd}{{{label}}}",
                reference_policy=reference_policy,
            )
            if mention is not None:
                mentions.append(mention)

    mentions.extend(
        _find_grouped_textual_reference_mentions(
            text,
            mode=reference_policy.textual_absolute_mode,
        )
    )

    for parsed in find_absolute_references(
        text,
        mode=reference_policy.textual_absolute_mode,
        normalize_type_fn=normalize_type,
        normalize_reference_label_fn=normalize_reference_label_verbatim,
    ):
        confidence_tier = _textual_confidence_tier(
            parsed["raw"], parsed["parsed_label"]
        )
        mention = ReferenceMention(
            raw_text=parsed["raw"],
            kind="absolute",
            ref_type=parsed["parsed_type"],
            locator=parsed["parsed_label"],
            confidence_tier=confidence_tier,
            metadata={"target": parsed["parsed_label"], "_textual_absolute": True},
        )
        if _is_semantic_locator_duplicate(mention, semantic_group_mentions):
            continue
        mentions.append(mention)

    mentions = _drop_truncated_group_members(mentions)

    for match in EQUATION_MENTION_RE.finditer(text):
        raw = match.group(0).strip()
        labels = parse_equation_labels(
            raw,
            normalize_reference_label_fn=normalize_reference_label_verbatim,
        )
        if not labels:
            continue
        mentions.append(
            ReferenceMention(
                raw_text=raw,
                kind="absolute",
                equation_labels=tuple(labels),
                metadata={"target": None},
            )
        )

    for match in CITE_COMMAND_RE.finditer(text):
        for key in _split_label_list(match.group("keys")):
            mentions.append(
                ReferenceMention(
                    raw_text=f"\\cite{{{key}}}",
                    kind="semantic",
                    citation=f"[{key}]",
                    citation_items=(key,),
                    metadata={"target": None},
                )
            )

    if reference_policy.enable_bracket_citations:
        seen_items: set[str] = set()
        for group in parse_citation_groups(text):
            if group.get("locator_text"):
                continue
            for item in group.get("citation_items", []):
                normalized_item = str(item).strip()
                if not normalized_item or normalized_item in seen_items:
                    continue
                seen_items.add(normalized_item)
                mentions.append(
                    ReferenceMention(
                        raw_text=f"[{normalized_item}]",
                        kind="semantic",
                        citation=f"[{normalized_item}]",
                        citation_items=(normalized_item,),
                        metadata={"target": None},
                    )
                )

    deduped: list[ReferenceMention] = []
    seen: set[tuple[str, str, str | None]] = set()
    for mention in mentions:
        key = (mention.kind, mention.raw_text, mention.citation)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(mention)

    return deduped
