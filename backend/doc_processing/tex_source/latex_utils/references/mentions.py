"""Extract structured and textual reference mentions from TeX-derived text.

Mention extraction keeps command references, semantic citations, equation
mentions, and prose references separate until the final legacy payload step.
Textual absolute references are policy-gated because short numeric labels can
look like ordinary prose.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import replace
from typing import Any, Callable

from doc_processing.latex_utils.references.commands import (
    CITE_COMMAND_RE,
    LABEL_RE,
    ReferenceCommandSpan,
    scan_reference_commands,
)
from doc_processing.latex_utils.references.normalization import (
    normalize_reference_label_canonical,
    normalize_reference_label_verbatim,
    normalize_source_label_key,
    normalize_type,
)
from doc_processing.latex_utils.references.parsing import (
    ABSOLUTE_REFERENCE_RE,
    BRACKET_GROUP_RE,
    EQUATION_LABEL_GROUP,
    extract_citation_items,
    extract_citation_token,
    parse_absolute_reference,
    parse_citation_groups,
    parse_equation_labels,
)
from doc_processing.latex_utils.references.policy import ReferencePolicy
from doc_processing.latex_utils.references.semantics import (
    parse_citation_statement_details,
)
from doc_processing.latex_utils.statements.types import ABSOLUTE_TYPE_GROUP

from ...reference_linking.mention_contracts import ReferenceMention
from ..syntax.spans import merge_spans

NormalizeTypeFn = Callable[[Any], str | None]
NormalizeReferenceLabelFn = Callable[[Any], str | None]

TEXTUAL_LABEL_TOKEN = (
    r"(?:"
    r"[A-Za-z]?\d+(?:\.(?:\d+|[A-Za-z]|\([A-Za-z]\)))*(?:[A-Za-z])?"
    r"|[A-Za-z]\.\d+(?:\.(?:\d+|[A-Za-z]|\([A-Za-z]\)))*(?:[A-Za-z])?"
    r")"
)
EQUATION_MENTION_RE = re.compile(
    r"(?:\b(?:Eq(?:uation)?|System|Formula|Identity|Estimate)s?\.?\s*)?"
    rf"\(\s*{EQUATION_LABEL_GROUP}\s*\)"
    rf"(?:\s*\(\s*[a-zivxlcdm]+\s*\))?"
    rf"(?:\s*(?:,|and|or|-)\s*\(\s*{EQUATION_LABEL_GROUP}\s*\)\s*(?:\(\s*[a-zivxlcdm]+\s*\))?)*",
    re.IGNORECASE,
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


def _split_source_label_list(raw_labels: str) -> list[str]:
    """Split command syntax while preserving each authoritative key exactly."""
    return [token for token in raw_labels.split(",") if token]


def _is_dynamic_reference_argument(
    argument: str,
    *,
    command: ReferenceCommandSpan,
) -> bool:
    """Return whether a label requires expansion or has incomplete syntax."""

    return (
        not command.complete or "\\" in argument or "{" in argument or "}" in argument
    )


def _textual_confidence_tier(raw_match: str, parsed_label: str) -> str:
    """Classify prose references by locator shape rather than parser success."""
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


def _mask_textual_commands(
    text: str, commands: tuple[ReferenceCommandSpan, ...]
) -> str:
    chars = list(text)
    for command in commands:
        for idx in range(command.start, command.end):
            chars[idx] = " "
    for pattern in (CITE_COMMAND_RE,):
        for match in pattern.finditer(text):
            for idx in range(match.start(), match.end()):
                chars[idx] = " "
    return "".join(chars)


def _mask_structured_reference_commands(
    text: str, commands: tuple[ReferenceCommandSpan, ...]
) -> str:
    chars = list(text)
    for command in commands:
        for idx in range(command.start, command.end):
            chars[idx] = " "
    for pattern in (LABEL_RE, CITE_COMMAND_RE):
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


def _find_absolute_references(
    raw_text: Any,
    *,
    mode: str = "legacy",
    normalize_type_fn: NormalizeTypeFn,
    normalize_reference_label_fn: NormalizeReferenceLabelFn,
    commands: tuple[ReferenceCommandSpan, ...] = (),
) -> list[dict[str, str | int]]:
    """Find prose references under the configured textual-reference policy."""
    if not isinstance(raw_text, str):
        return []
    if mode not in {"legacy", "guarded", "off"}:
        raise ValueError(f"Unsupported absolute reference mode: {mode}")
    if mode == "off":
        return []

    scan_text = (
        raw_text
        if mode == "legacy"
        else _mask_structured_reference_commands(raw_text, commands)
    )
    matches: list[dict[str, str | int]] = []
    for match in ABSOLUTE_REFERENCE_RE.finditer(scan_text):
        parsed_type = normalize_type_fn(match.group("type"))
        parsed_label = normalize_reference_label_fn(match.group("label"))
        if not parsed_type or not parsed_label:
            continue

        matched_text = raw_text[match.start() : match.end()]
        leading = len(matched_text) - len(matched_text.lstrip())
        trailing = len(matched_text) - len(matched_text.rstrip())
        start = match.start() + leading
        end = match.end() - trailing
        raw_match = raw_text[start:end]
        if not raw_match:
            continue

        if mode == "guarded":
            # Guarded mode rejects weak prose matches that commonly arise from
            # bracket fragments or words adjacent to numbers in non-reference text.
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
                "char_start": start,
                "char_end": end,
            }
        )
    return matches


def _find_grouped_textual_reference_mentions(
    text: str,
    *,
    mode: str,
    commands: tuple[ReferenceCommandSpan, ...] = (),
) -> list[ReferenceMention]:
    if mode == "off":
        return []

    scan_text = _mask_textual_commands(text, commands) if mode == "guarded" else text
    refs: list[ReferenceMention] = []
    for match in GROUPED_TEXTUAL_REFERENCE_RE.finditer(scan_text):
        matched_text = text[match.start() : match.end()]
        leading = len(matched_text) - len(matched_text.lstrip())
        trailing = len(matched_text) - len(matched_text.rstrip())
        start = match.start() + leading
        end = match.end() - trailing
        raw = text[start:end]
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
                char_start=start,
                char_end=end,
                metadata={
                    "target": None,
                    "_textual_absolute": True,
                    "_textual_grouped": True,
                },
            )
        )
    return refs


def _find_source_typed_reference_mentions(
    text: str,
    *,
    mode: str,
    source_type_names: Mapping[str, str],
    commands: tuple[ReferenceCommandSpan, ...] = (),
) -> list[ReferenceMention]:
    """Find bounded typed prose for source-declared neutral statement types."""

    if mode == "off" or not source_type_names:
        return []
    alternatives = []
    key_by_surface: dict[str, str] = {}
    for surface, discriminator in source_type_names.items():
        cleaned = " ".join(surface.split())
        if not cleaned or not discriminator:
            continue
        key_by_surface[cleaned.casefold()] = discriminator
        alternatives.append(re.escape(cleaned).replace(r"\ ", r"\s+"))
    if not alternatives:
        return []
    pattern = re.compile(
        rf"\b(?P<type>{'|'.join(sorted(alternatives, key=len, reverse=True))})"
        rf"(?:s)?\b\.?\s*[:#]?\s*(?P<label>{TEXTUAL_LABEL_TOKEN})",
        re.IGNORECASE,
    )
    scan_text = _mask_textual_commands(text, commands) if mode == "guarded" else text
    mentions: list[ReferenceMention] = []
    for match in pattern.finditer(scan_text):
        raw_type = " ".join(match.group("type").split())
        discriminator = key_by_surface.get(raw_type.casefold())
        locator = normalize_reference_label_verbatim(match.group("label"))
        if discriminator is None or locator is None:
            continue
        raw = text[match.start() : match.end()]
        mentions.append(
            ReferenceMention(
                raw_text=raw,
                kind="absolute",
                ref_type=discriminator,
                locator=locator,
                confidence_tier=_textual_confidence_tier(raw, locator),
                char_start=match.start(),
                char_end=match.end(),
                metadata={
                    "target": locator,
                    "_textual_absolute": True,
                    "_source_type_discriminator": True,
                },
            )
        )
    return mentions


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
    """Extract references whose citation bracket carries statement semantics."""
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

        matched_text = text[raw_start : match.end()]
        leading = len(matched_text) - len(matched_text.lstrip())
        trailing = len(matched_text) - len(matched_text.rstrip())
        start = raw_start + leading
        end = match.end() - trailing
        raw = text[start:end]
        mention = _parse_semantic_citation_mention(raw)
        if mention is None:
            continue
        if not mention.ref_type or not mention.locator:
            continue
        mentions.append(
            ReferenceMention(
                raw_text=mention.raw_text,
                kind=mention.kind,
                ref_type=mention.ref_type,
                locator=mention.locator,
                label=mention.label,
                command=mention.command,
                citation=mention.citation,
                citation_items=mention.citation_items,
                equation_labels=mention.equation_labels,
                confidence_tier=mention.confidence_tier,
                char_start=start,
                char_end=end,
                metadata=mention.metadata,
            )
        )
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
    """Parse one already-isolated mention into the canonical mention contract."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None
    effective_policy = reference_policy or ReferencePolicy()
    text = raw_text.strip()

    scanned_commands = scan_reference_commands(text)
    scanned = scanned_commands[0] if len(scanned_commands) == 1 else None
    if (
        scanned is not None
        and scanned.start == 0
        and scanned.end == len(text)
        and scanned.kind == "label"
    ):
        raw_labels = scanned.arguments[0] if scanned.arguments else ""
        dynamic = _is_dynamic_reference_argument(raw_labels, command=scanned)
        labels = [raw_labels] if dynamic else _split_source_label_list(raw_labels)
        if not labels:
            return None
        label = labels[0]
        return ReferenceMention(
            raw_text=text,
            kind="absolute",
            label=normalize_source_label_key(label),
            command=scanned.command.lower(),
            char_start=0,
            char_end=len(text),
            metadata={
                "target": None,
                **({"unsupported_dynamic_label": True} if dynamic else {}),
            },
        )

    cite_match = CITE_COMMAND_RE.fullmatch(text)
    if cite_match:
        keys = _split_label_list(cite_match.group("keys"))
        if not keys:
            return None
        key = keys[0]
        return ReferenceMention(
            raw_text=text,
            kind="semantic",
            citation=f"[{key}]",
            citation_items=(key,),
            char_start=0,
            char_end=len(text),
            metadata={"target": None},
        )

    semantic_mention = _parse_semantic_citation_mention(text, citation=citation)
    if semantic_mention is not None:
        return ReferenceMention(
            raw_text=semantic_mention.raw_text,
            kind=semantic_mention.kind,
            ref_type=semantic_mention.ref_type,
            locator=semantic_mention.locator,
            label=semantic_mention.label,
            command=semantic_mention.command,
            citation=semantic_mention.citation,
            citation_items=semantic_mention.citation_items,
            equation_labels=semantic_mention.equation_labels,
            confidence_tier=semantic_mention.confidence_tier,
            char_start=0,
            char_end=len(text),
            metadata=semantic_mention.metadata,
        )

    equation_labels = parse_equation_labels(
        text,
        normalize_reference_label_fn=normalize_reference_label_verbatim,
    )
    if equation_labels:
        return ReferenceMention(
            raw_text=text,
            kind="absolute",
            equation_labels=tuple(equation_labels),
            char_start=0,
            char_end=len(text),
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
                char_start=0,
                char_end=len(text),
                metadata={"target": parsed_label, "_textual_absolute": True},
            )

    return None


def _mention_is_executed(
    mention: ReferenceMention,
    ignored_spans: tuple[tuple[int, int], ...],
) -> bool:
    if mention.char_start is None or mention.char_end is None:
        return True
    if mention.command is not None:
        return not any(
            start <= mention.char_start < end for start, end in ignored_spans
        )
    return not any(
        mention.char_start < end and start < mention.char_end
        for start, end in ignored_spans
    )


def extract_reference_mentions_from_text(
    text: str,
    *,
    reference_policy: ReferencePolicy,
    source_type_names: Mapping[str, str] | None = None,
    ignored_spans: Iterable[tuple[int, int]] = (),
) -> list[ReferenceMention]:
    """Extract mentions from free text and deduplicate by visible mention key."""
    ignored = tuple(
        merge_spans(
            (max(0, start), min(len(text), end))
            for start, end in ignored_spans
            if start < end and end > 0 and start < len(text)
        )
    )
    scanned_commands = scan_reference_commands(text, ignored_spans=ignored)
    mentions: list[ReferenceMention] = []
    semantic_group_mentions: list[ReferenceMention] = []
    for group_mention in _semantic_citation_group_mentions_from_text(text):
        for citation_item in group_mention.citation_items:
            semantic_group_mentions.append(
                replace(
                    group_mention,
                    citation_items=(citation_item,),
                    metadata={
                        key: value
                        for key, value in group_mention.metadata.items()
                        if key != "citation_items"
                    },
                )
            )
    semantic_group_mentions = [
        mention
        for mention in semantic_group_mentions
        if _mention_is_executed(mention, ignored)
    ]
    mentions.extend(semantic_group_mentions)

    for command in scanned_commands:
        raw_command = text[command.start : command.end]
        if command.kind == "wrapper":
            mentions.append(
                ReferenceMention(
                    raw_text=raw_command,
                    kind="unknown",
                    command=command.command.lower(),
                    char_start=command.start,
                    char_end=command.end,
                    metadata={"unsupported_reference_wrapper": True},
                )
            )
            continue

        arguments = (
            *command.arguments,
            *("",) * (command.arity - len(command.arguments)),
        )
        for argument_index, argument in enumerate(arguments):
            dynamic = _is_dynamic_reference_argument(argument, command=command)
            labels = [argument] if dynamic else _split_source_label_list(argument)
            if not labels and not command.complete:
                labels = [""]
            for label in labels:
                mentions.append(
                    ReferenceMention(
                        raw_text=raw_command,
                        kind="absolute",
                        label=normalize_source_label_key(label),
                        command=command.command.lower(),
                        char_start=command.start,
                        char_end=command.end,
                        metadata={
                            "target": None,
                            **(
                                {"range_endpoint": True}
                                if command.kind == "range"
                                else {}
                            ),
                            **(
                                {"range_endpoint_index": argument_index}
                                if command.kind == "range"
                                else {}
                            ),
                            **({"unsupported_dynamic_label": True} if dynamic else {}),
                            **(
                                {"reference_command_reason": command.reason}
                                if command.reason is not None
                                else {}
                            ),
                        },
                    )
                )

    mentions.extend(
        _find_grouped_textual_reference_mentions(
            text,
            mode=reference_policy.textual_absolute_mode,
            commands=scanned_commands,
        )
    )
    mentions.extend(
        _find_source_typed_reference_mentions(
            text,
            mode=reference_policy.textual_absolute_mode,
            source_type_names=source_type_names or {},
            commands=scanned_commands,
        )
    )

    for parsed in _find_absolute_references(
        text,
        mode=reference_policy.textual_absolute_mode,
        normalize_type_fn=normalize_type,
        normalize_reference_label_fn=normalize_reference_label_verbatim,
        commands=scanned_commands,
    ):
        confidence_tier = _textual_confidence_tier(
            str(parsed["raw"]), str(parsed["parsed_label"])
        )
        mention = ReferenceMention(
            raw_text=str(parsed["raw"]),
            kind="absolute",
            ref_type=str(parsed["parsed_type"]),
            locator=str(parsed["parsed_label"]),
            confidence_tier=confidence_tier,
            char_start=int(parsed["char_start"]),
            char_end=int(parsed["char_end"]),
            metadata={"target": parsed["parsed_label"], "_textual_absolute": True},
        )
        if _is_semantic_locator_duplicate(mention, semantic_group_mentions):
            continue
        mentions.append(mention)

    mentions = [
        mention for mention in mentions if _mention_is_executed(mention, ignored)
    ]
    mentions = _drop_truncated_group_members(mentions)

    for match in EQUATION_MENTION_RE.finditer(text):
        matched_text = match.group(0)
        leading = len(matched_text) - len(matched_text.lstrip())
        trailing = len(matched_text) - len(matched_text.rstrip())
        start = match.start() + leading
        end = match.end() - trailing
        raw = text[start:end]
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
                char_start=start,
                char_end=end,
                metadata={"target": None},
            )
        )

    for match in CITE_COMMAND_RE.finditer(text):
        raw_command = match.group(0)
        for key in _split_label_list(match.group("keys")):
            mentions.append(
                ReferenceMention(
                    raw_text=raw_command,
                    kind="semantic",
                    citation=f"[{key}]",
                    citation_items=(key,),
                    char_start=match.start(),
                    char_end=match.end(),
                    metadata={"target": None},
                )
            )

    if reference_policy.enable_bracket_citations:
        for bracket_match in BRACKET_GROUP_RE.finditer(text):
            parsed_groups = parse_citation_groups(bracket_match.group(0))
            if not parsed_groups:
                continue
            group = parsed_groups[0]
            if group.get("locator_text"):
                continue
            seen_items: set[str] = set()
            for item in group.get("citation_items", []):
                normalized_item = str(item).strip()
                if not normalized_item or normalized_item in seen_items:
                    continue
                seen_items.add(normalized_item)
                mentions.append(
                    ReferenceMention(
                        raw_text=bracket_match.group(0),
                        kind="semantic",
                        citation=f"[{normalized_item}]",
                        citation_items=(normalized_item,),
                        char_start=bracket_match.start(),
                        char_end=bracket_match.end(),
                        metadata={"target": None},
                    )
                )

    mentions = [
        mention for mention in mentions if _mention_is_executed(mention, ignored)
    ]

    deduped: list[ReferenceMention] = []
    seen: set[tuple[object, ...]] = set()
    for mention in mentions:
        key = (
            mention.kind,
            mention.char_start,
            mention.char_end,
            mention.label,
            mention.citation_items,
            mention.ref_type,
            mention.locator,
            mention.equation_labels,
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(mention)

    deduped.sort(
        key=lambda item: (
            item.char_start is None,
            item.char_start if item.char_start is not None else 0,
            item.char_end if item.char_end is not None else 0,
        )
    )
    return deduped
