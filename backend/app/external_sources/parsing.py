"""Faithful, dependency-free parsers for the nLab and Stacks source mirrors."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import PurePosixPath
import re
from urllib.parse import quote

from app.external_sources.contracts import (
    ParsedExternalSourceDocument,
    ExternalSourceSection,
)


_NLAB_HEADING_RE = re.compile(
    r"(?m)^(?P<marks>#{1,6})[ \t]+(?P<title>.*?)[ \t]*#*[ \t]*(?:\n|$)"
)
_FENCE_RE = re.compile(r"^[ \t]{0,3}(?P<fence>`{3,}|~{3,})")
_STACKS_HEADING_COMMANDS = {
    "chapter": 1,
    "section": 2,
    "subsection": 3,
    "subsubsection": 4,
    "paragraph": 5,
    "subparagraph": 6,
}
_STATEMENT_ENVIRONMENTS = frozenset(
    {
        "algorithm",
        "axiom",
        "claim",
        "conjecture",
        "construction",
        "definition",
        "discussion",
        "example",
        "exercise",
        "fact",
        "lemma",
        "proposition",
        "remark",
        "remarks",
        "situation",
        "theorem",
        "warning",
    }
)
_TAGGED_EQUATION_ENVIRONMENTS = frozenset({"equation", "eqnarray"})
_LIST_ENVIRONMENTS = frozenset({"description", "enumerate", "itemize"})
_ENV_TOKEN_RE = re.compile(r"\\(?P<action>begin|end)\s*\{(?P<name>[A-Za-z*@]+)\}")
_DIRECT_TAG_RE = re.compile(r"\\tag\s*\{([0-9A-Za-z]{4})\}")
_TITLE_RE = re.compile(r"\\title\s*\{")
_ITEM_TOKEN_RE = re.compile(
    r"\\(?:(?P<action>begin|end)\s*\{(?P<name>[A-Za-z*@]+)\}"
    r"|(?P<item>item)\b|label\s*\{(?P<label>[^{}]+)\})"
)
_LEADING_LABEL_RE = re.compile(
    r"(?:\s|%[^\n]*(?:\n|$))*\\label\s*\{(?P<label>[^{}]+)\}"
)


@dataclass(frozen=True, slots=True)
class _Heading:
    start: int
    marker_end: int
    level: int
    title: str
    tag: str | None = None


@dataclass(frozen=True, slots=True)
class _Environment:
    start: int
    marker_end: int
    end: int
    name: str
    optional_title: str | None


@dataclass(frozen=True, slots=True)
class _TaggedItem:
    start: int
    end: int
    label: str


def parse_external_source_file(
    source: str,
    source_key: str,
    raw_source: str,
    *,
    title: str | None = None,
    canonical_url: str | None = None,
    stacks_tags: Mapping[str, str] | None = None,
) -> ParsedExternalSourceDocument:
    """Dispatch one admitted source file to its corpus-specific parser."""

    normalized_source = source.strip().lower()
    if normalized_source == "nlab":
        return parse_nlab_document(
            source_key,
            raw_source,
            title=title,
            canonical_url=canonical_url,
        )
    if normalized_source == "stacks":
        return parse_stacks_document(
            source_key,
            raw_source,
            title=title,
            canonical_url=canonical_url,
            tags=stacks_tags,
        )
    raise ValueError(f"unsupported external source: {source!r}")


def parse_nlab_document(
    source_key: str,
    raw_source: str,
    *,
    title: str | None = None,
    canonical_url: str | None = None,
) -> ParsedExternalSourceDocument:
    """Parse Markdown+iTeX headings without rewriting any source content."""

    document_title = (title or _title_from_source_key(source_key)).strip()
    headings = _nlab_headings(raw_source)
    sections = _heading_sections(raw_source, headings, lead_title="Lead")
    return ParsedExternalSourceDocument(
        source="nlab",
        source_key=source_key,
        title=document_title,
        canonical_url=canonical_url or _nlab_url(document_title),
        raw_source=raw_source,
        # nLab's published representation is already Markdown+iTeX. Keeping the
        # projection byte-for-byte faithful also keeps unsupported extensions
        # visible rather than guessing at a lossy conversion.
        markdown=raw_source,
        sections=sections,
    )


def parse_stacks_document(
    source_key: str,
    raw_source: str,
    *,
    title: str | None = None,
    canonical_url: str | None = None,
    tags: Mapping[str, str] | None = None,
) -> ParsedExternalSourceDocument:
    """Parse Stacks headings, tagged statements, and linked proofs faithfully."""

    admitted_tags = tags or {}
    document_title = (
        title or _stacks_title(raw_source) or _title_from_source_key(source_key)
    ).strip()
    headings = _stacks_headings(raw_source, admitted_tags)
    heading_sections = list(_heading_sections(raw_source, headings, lead_title="Lead"))
    heading_sections[0] = _tag_stacks_lead(
        raw_source,
        heading_sections[0],
        admitted_tags,
    )
    environments = _stacks_environments(raw_source)
    structural_sections = _stacks_environment_sections(
        raw_source,
        heading_sections,
        environments,
        admitted_tags,
    )
    item_sections = _stacks_item_sections(
        raw_source,
        heading_sections,
        _stacks_tagged_items(raw_source),
        admitted_tags,
    )
    sections = tuple(
        sorted(
            [*heading_sections, *structural_sections, *item_sections],
            key=lambda section: (
                section.start_offset,
                section.end_offset,
                section.ordinal,
            ),
        )
    )
    # Re-number after interleaving headings and tagged blocks. Stable keys do
    # not depend on this presentation order.
    sections = tuple(
        replace(section, ordinal=index) for index, section in enumerate(sections)
    )
    return ParsedExternalSourceDocument(
        source="stacks",
        source_key=source_key,
        title=document_title,
        canonical_url=canonical_url or "https://stacks.math.columbia.edu/",
        raw_source=raw_source,
        # TeX remains directly readable Markdown-adjacent model text and, most
        # importantly, is not passed through a formula-destroying renderer.
        markdown=raw_source,
        sections=sections,
    )


def _nlab_headings(text: str) -> tuple[_Heading, ...]:
    headings: list[_Heading] = []
    fence: str | None = None
    offset = 0
    for line in text.splitlines(keepends=True):
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group("fence")
            if fence is None:
                fence = marker[0]
            elif marker[0] == fence:
                fence = None
            offset += len(line)
            continue
        if fence is None and (match := _NLAB_HEADING_RE.match(line)):
            headings.append(
                _Heading(
                    start=offset,
                    marker_end=offset + len(line),
                    level=len(match.group("marks")),
                    title=match.group("title").strip(),
                )
            )
        offset += len(line)
    return tuple(headings)


def _stacks_headings(text: str, tags: Mapping[str, str]) -> tuple[_Heading, ...]:
    headings: list[_Heading] = []
    command_re = re.compile(
        r"\\(?P<command>" + "|".join(_STACKS_HEADING_COMMANDS) + r")\*?\s*"
    )
    for match in command_re.finditer(text):
        if _is_commented(text, match.start()):
            continue
        position = match.end()
        if position < len(text) and text[position] == "[":
            _, position = _read_balanced(text, position, "[", "]")
            position = _skip_space(text, position)
        if position >= len(text) or text[position] != "{":
            continue
        heading_title, marker_end = _read_balanced(text, position, "{", "}")
        label = _leading_label(text, marker_end)
        headings.append(
            _Heading(
                start=match.start(),
                marker_end=marker_end,
                level=_STACKS_HEADING_COMMANDS[match.group("command")],
                title=heading_title.strip(),
                tag=_resolve_tag(label, "", tags),
            )
        )
    return tuple(headings)


def _heading_sections(
    text: str,
    headings: tuple[_Heading, ...],
    *,
    lead_title: str,
) -> tuple[ExternalSourceSection, ...]:
    sections: list[ExternalSourceSection] = []
    lead_end = headings[0].start if headings else len(text)
    sections.append(
        ExternalSourceSection(
            key="lead",
            kind="lead",
            title=lead_title,
            heading_path=(),
            parent_key=None,
            ordinal=0,
            start_offset=0,
            end_offset=lead_end,
            content=text[:lead_end],
        )
    )
    stack: list[tuple[int, str, str]] = []
    used_keys: dict[str, int] = {"lead": 1}
    for index, heading in enumerate(headings):
        while stack and stack[-1][0] >= heading.level:
            stack.pop()
        parent_key = stack[-1][1] if stack else None
        heading_path = tuple(item[2] for item in stack) + (heading.title,)
        base_key = "heading:" + "/".join(_slug(part) for part in heading_path)
        key = _unique_key(base_key, used_keys)
        end = headings[index + 1].start if index + 1 < len(headings) else len(text)
        sections.append(
            ExternalSourceSection(
                key=f"tag:{heading.tag}" if heading.tag else key,
                kind="section",
                title=heading.title,
                heading_path=heading_path,
                parent_key=parent_key,
                ordinal=len(sections),
                start_offset=heading.start,
                end_offset=end,
                content=text[heading.start : end],
                tag=heading.tag,
            )
        )
        stack.append(
            (
                heading.level,
                f"tag:{heading.tag}" if heading.tag else key,
                heading.title,
            )
        )
    return tuple(sections)


def _stacks_environments(text: str) -> tuple[_Environment, ...]:
    stack: list[tuple[str, int, int, str | None]] = []
    found: list[_Environment] = []
    for token in _ENV_TOKEN_RE.finditer(text):
        if _is_commented(text, token.start()):
            continue
        action = token.group("action")
        name = token.group("name").rstrip("*").lower()
        if action == "begin":
            optional_title = None
            position = _skip_space(text, token.end())
            if position < len(text) and text[position] == "[":
                optional_title, position = _read_balanced(text, position, "[", "]")
            stack.append((name, token.start(), position, optional_title))
            continue
        for index in range(len(stack) - 1, -1, -1):
            if stack[index][0] != name:
                continue
            _, start, marker_end, optional_title = stack.pop(index)
            if (
                name in _STATEMENT_ENVIRONMENTS
                or name in _TAGGED_EQUATION_ENVIRONMENTS
                or name == "proof"
            ):
                found.append(
                    _Environment(
                        start=start,
                        marker_end=marker_end,
                        end=token.end(),
                        name=name,
                        optional_title=optional_title,
                    )
                )
            break
    return tuple(sorted(found, key=lambda environment: environment.start))


def _stacks_environment_sections(
    text: str,
    headings: list[ExternalSourceSection],
    environments: tuple[_Environment, ...],
    tags: Mapping[str, str],
) -> tuple[ExternalSourceSection, ...]:
    sections: list[ExternalSourceSection] = []
    used_keys: dict[str, int] = {section.key: 1 for section in headings}
    latest_statement_by_parent: dict[str, str] = {}
    proof_owner: dict[str, str] = {}
    for environment in environments:
        parent = _containing_heading(headings, environment.start)
        parent_key = parent.key if parent is not None else "lead"
        heading_path = parent.heading_path if parent is not None else ()
        body = text[environment.start : environment.end]
        if environment.name == "proof":
            owner_key = latest_statement_by_parent.get(parent_key)
            base_key = f"{owner_key}:proof" if owner_key else f"{parent_key}:proof"
            key = _unique_key(base_key, used_keys)
            if owner_key:
                proof_owner[key] = owner_key
            sections.append(
                ExternalSourceSection(
                    key=key,
                    kind="proof",
                    title=environment.optional_title or "Proof",
                    heading_path=heading_path,
                    parent_key=parent_key,
                    ordinal=len(sections),
                    start_offset=environment.start,
                    end_offset=environment.end,
                    content=body,
                    linked_section_keys=(owner_key,) if owner_key else (),
                )
            )
            continue
        label = _leading_label(text, environment.marker_end)
        tag = _resolve_tag(
            label,
            body if environment.name in _TAGGED_EQUATION_ENVIRONMENTS else "",
            tags,
        )
        if environment.name in _TAGGED_EQUATION_ENVIRONMENTS:
            if tag is None:
                continue
            key = f"tag:{tag}"
            sections.append(
                ExternalSourceSection(
                    key=key,
                    kind="tagged_equation",
                    title="Equation",
                    heading_path=heading_path,
                    parent_key=parent_key,
                    ordinal=len(sections),
                    start_offset=environment.start,
                    end_offset=environment.end,
                    content=body,
                    tag=tag,
                )
            )
            continue
        identity = (
            f"tag:{tag}"
            if tag
            else f"{parent_key}:{environment.name}:{_slug(label or environment.optional_title or str(environment.start))}"
        )
        key = identity if tag else _unique_key(identity, used_keys)
        latest_statement_by_parent[parent_key] = key
        display_title = environment.name.replace("_", " ").title()
        if environment.optional_title:
            display_title = f"{display_title} ({environment.optional_title.strip()})"
        sections.append(
            ExternalSourceSection(
                key=key,
                kind="tagged_statement" if tag else "statement",
                title=display_title,
                heading_path=heading_path,
                parent_key=parent_key,
                ordinal=len(sections),
                start_offset=environment.start,
                end_offset=environment.end,
                content=body,
                tag=tag,
            )
        )

    # Link each statement back to its proofs after identities are known.
    proofs_by_owner: dict[str, list[str]] = {}
    for proof_key, owner_key in proof_owner.items():
        proofs_by_owner.setdefault(owner_key, []).append(proof_key)
    return tuple(
        replace(
            section,
            linked_section_keys=tuple(proofs_by_owner.get(section.key, ())),
        )
        if section.kind in {"statement", "tagged_statement"}
        else section
        for section in sections
    )


def _tag_stacks_lead(
    text: str,
    lead: ExternalSourceSection,
    tags: Mapping[str, str],
) -> ExternalSourceSection:
    """Attach the chapter's phantom public anchor to its lead projection."""

    phantom = re.search(r"\\phantomsection\b", lead.content)
    if phantom is None or _is_commented(text, lead.start_offset + phantom.start()):
        return lead
    label = _leading_label(lead.content, phantom.end())
    tag = _resolve_tag(label, "", tags)
    return replace(lead, key=f"tag:{tag}", tag=tag) if tag else lead


def _leading_label(text: str, position: int) -> str | None:
    match = _LEADING_LABEL_RE.match(text, position)
    return match.group("label").strip() if match else None


def _stacks_tagged_items(text: str) -> tuple[_TaggedItem, ...]:
    """Locate labelled list items without attempting to interpret general TeX."""

    lists: list[dict[str, object]] = []
    found: list[_TaggedItem] = []

    def close_current(owner: dict[str, object], end: int) -> None:
        start = owner.get("item_start")
        label = owner.get("item_label")
        if isinstance(start, int) and isinstance(label, str):
            found.append(_TaggedItem(start=start, end=end, label=label))
        owner["item_start"] = None
        owner["item_label"] = None

    for token in _ITEM_TOKEN_RE.finditer(text):
        if _is_commented(text, token.start()):
            continue
        action = token.group("action")
        name = (token.group("name") or "").rstrip("*").lower()
        if action == "begin" and name in _LIST_ENVIRONMENTS:
            lists.append({"name": name, "item_start": None, "item_label": None})
            continue
        if action == "end" and name in _LIST_ENVIRONMENTS:
            for index in range(len(lists) - 1, -1, -1):
                if lists[index]["name"] != name:
                    continue
                owner = lists[index]
                close_current(owner, token.start())
                del lists[index:]
                break
            continue
        if token.group("item") is not None:
            if lists:
                owner = lists[-1]
                close_current(owner, token.start())
                owner["item_start"] = token.start()
            continue
        label = token.group("label")
        if (
            label is not None
            and label.strip().startswith("item-")
            and lists
            and lists[-1].get("item_start") is not None
        ):
            # Labels belong to the innermost active item. Retaining the first
            # label avoids adopting a nested or later unrelated identity.
            if lists[-1].get("item_label") is None:
                lists[-1]["item_label"] = label.strip()
    return tuple(sorted(found, key=lambda item: (item.start, item.end)))


def _stacks_item_sections(
    text: str,
    headings: list[ExternalSourceSection],
    items: tuple[_TaggedItem, ...],
    tags: Mapping[str, str],
) -> tuple[ExternalSourceSection, ...]:
    sections: list[ExternalSourceSection] = []
    for item in items:
        tag = _resolve_tag(item.label, "", tags)
        if tag is None:
            continue
        parent = _containing_heading(headings, item.start)
        parent_key = parent.key if parent is not None else "lead"
        heading_path = parent.heading_path if parent is not None else ()
        sections.append(
            ExternalSourceSection(
                key=f"tag:{tag}",
                kind="tagged_item",
                title="List item",
                heading_path=heading_path,
                parent_key=parent_key,
                ordinal=len(sections),
                start_offset=item.start,
                end_offset=item.end,
                content=text[item.start : item.end],
                tag=tag,
            )
        )
    return tuple(sections)


def _resolve_tag(label: str | None, body: str, tags: Mapping[str, str]) -> str | None:
    if direct := _DIRECT_TAG_RE.search(body):
        return direct.group(1).upper()
    if label:
        value = tags.get(label)
        if value and re.fullmatch(r"[0-9A-Za-z]{4}", value):
            return value.upper()
        # Accept either orientation because the upstream tag manifest has had
        # multiple convenient in-memory representations in tooling.
        for possible_tag, possible_label in tags.items():
            if possible_label == label and re.fullmatch(
                r"[0-9A-Za-z]{4}", possible_tag
            ):
                return possible_tag.upper()
    return None


def _containing_heading(
    headings: list[ExternalSourceSection], position: int
) -> ExternalSourceSection | None:
    candidates = [
        section
        for section in headings
        if section.start_offset <= position < section.end_offset
    ]
    return candidates[-1] if candidates else None


def _stacks_title(text: str) -> str | None:
    match = _TITLE_RE.search(text)
    if not match or _is_commented(text, match.start()):
        return None
    value, _ = _read_balanced(text, match.end() - 1, "{", "}")
    return value.strip() or None


def _read_balanced(
    text: str, start: int, opening: str, closing: str
) -> tuple[str, int]:
    if start >= len(text) or text[start] != opening:
        return "", start
    depth = 0
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if char == opening:
            depth += 1
        elif char == closing:
            depth -= 1
            if depth == 0:
                return text[start + 1 : index], index + 1
    return text[start + 1 :], len(text)


def _is_commented(text: str, position: int) -> bool:
    line_start = text.rfind("\n", 0, position) + 1
    index = line_start
    while index < position:
        if text[index] == "%":
            backslashes = 0
            cursor = index - 1
            while cursor >= line_start and text[cursor] == "\\":
                backslashes += 1
                cursor -= 1
            if backslashes % 2 == 0:
                return True
        index += 1
    return False


def _skip_space(text: str, position: int) -> int:
    while position < len(text) and text[position].isspace():
        position += 1
    return position


def _unique_key(base: str, used: dict[str, int]) -> str:
    count = used.get(base, 0) + 1
    used[base] = count
    return base if count == 1 else f"{base}~{count}"


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")
    return slug or "untitled"


def _title_from_source_key(source_key: str) -> str:
    name = PurePosixPath(source_key).stem
    return re.sub(r"[_+]+", " ", name).strip() or source_key


def _nlab_url(title: str) -> str:
    return "https://ncatlab.org/nlab/show/" + quote(title.replace(" ", "+"), safe="+")


__all__ = [
    "parse_nlab_document",
    "parse_external_source_file",
    "parse_stacks_document",
]
