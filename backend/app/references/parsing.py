"""Faithful, dependency-free parsers for the nLab and Stacks source mirrors."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import PurePosixPath
import re
from urllib.parse import quote

from app.references.contracts import ParsedReferenceDocument, ReferenceSection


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
        "situation",
        "theorem",
        "warning",
    }
)
_ENV_TOKEN_RE = re.compile(r"\\(?P<action>begin|end)\s*\{(?P<name>[A-Za-z*@]+)\}")
_LABEL_RE = re.compile(r"\\label\s*\{([^{}]+)\}")
_DIRECT_TAG_RE = re.compile(r"\\tag\s*\{([0-9A-Za-z]{4})\}")
_TITLE_RE = re.compile(r"\\title\s*\{")


@dataclass(frozen=True, slots=True)
class _Heading:
    start: int
    marker_end: int
    level: int
    title: str


@dataclass(frozen=True, slots=True)
class _Environment:
    start: int
    end: int
    name: str
    optional_title: str | None


def parse_reference_file(
    source: str,
    source_key: str,
    raw_source: str,
    *,
    title: str | None = None,
    canonical_url: str | None = None,
    stacks_tags: Mapping[str, str] | None = None,
) -> ParsedReferenceDocument:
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
    raise ValueError(f"unsupported reference source: {source!r}")


def parse_nlab_document(
    source_key: str,
    raw_source: str,
    *,
    title: str | None = None,
    canonical_url: str | None = None,
) -> ParsedReferenceDocument:
    """Parse Markdown+iTeX headings without rewriting any source content."""

    document_title = (title or _title_from_source_key(source_key)).strip()
    headings = _nlab_headings(raw_source)
    sections = _heading_sections(raw_source, headings, lead_title="Lead")
    return ParsedReferenceDocument(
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
) -> ParsedReferenceDocument:
    """Parse Stacks headings, tagged statements, and linked proofs faithfully."""

    document_title = (
        title or _stacks_title(raw_source) or _title_from_source_key(source_key)
    ).strip()
    headings = _stacks_headings(raw_source)
    heading_sections = list(_heading_sections(raw_source, headings, lead_title="Lead"))
    environments = _stacks_environments(raw_source)
    structural_sections = _stacks_environment_sections(
        raw_source,
        heading_sections,
        environments,
        tags or {},
    )
    sections = tuple(
        sorted(
            [*heading_sections, *structural_sections],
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
    return ParsedReferenceDocument(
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


def _stacks_headings(text: str) -> tuple[_Heading, ...]:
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
        headings.append(
            _Heading(
                start=match.start(),
                marker_end=marker_end,
                level=_STACKS_HEADING_COMMANDS[match.group("command")],
                title=heading_title.strip(),
            )
        )
    return tuple(headings)


def _heading_sections(
    text: str,
    headings: tuple[_Heading, ...],
    *,
    lead_title: str,
) -> tuple[ReferenceSection, ...]:
    sections: list[ReferenceSection] = []
    lead_end = headings[0].start if headings else len(text)
    sections.append(
        ReferenceSection(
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
            ReferenceSection(
                key=key,
                kind="section",
                title=heading.title,
                heading_path=heading_path,
                parent_key=parent_key,
                ordinal=len(sections),
                start_offset=heading.start,
                end_offset=end,
                content=text[heading.start : end],
            )
        )
        stack.append((heading.level, key, heading.title))
    return tuple(sections)


def _stacks_environments(text: str) -> tuple[_Environment, ...]:
    stack: list[tuple[str, int, str | None]] = []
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
                optional_title, _ = _read_balanced(text, position, "[", "]")
            stack.append((name, token.start(), optional_title))
            continue
        for index in range(len(stack) - 1, -1, -1):
            if stack[index][0] != name:
                continue
            _, start, optional_title = stack.pop(index)
            if name in _STATEMENT_ENVIRONMENTS or name == "proof":
                found.append(
                    _Environment(
                        start=start,
                        end=token.end(),
                        name=name,
                        optional_title=optional_title,
                    )
                )
            break
    return tuple(sorted(found, key=lambda environment: environment.start))


def _stacks_environment_sections(
    text: str,
    headings: list[ReferenceSection],
    environments: tuple[_Environment, ...],
    tags: Mapping[str, str],
) -> tuple[ReferenceSection, ...]:
    sections: list[ReferenceSection] = []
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
                ReferenceSection(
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
        label_match = _LABEL_RE.search(body)
        label = label_match.group(1).strip() if label_match else None
        tag = _resolve_tag(label, body, tags)
        identity = (
            f"tag:{tag}"
            if tag
            else f"{parent_key}:{environment.name}:{_slug(label or environment.optional_title or str(environment.start))}"
        )
        key = _unique_key(identity, used_keys)
        latest_statement_by_parent[parent_key] = key
        display_title = environment.name.replace("_", " ").title()
        if environment.optional_title:
            display_title = f"{display_title} ({environment.optional_title.strip()})"
        sections.append(
            ReferenceSection(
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
    headings: list[ReferenceSection], position: int
) -> ReferenceSection | None:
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
    "parse_reference_file",
    "parse_stacks_document",
]
