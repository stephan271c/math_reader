"""Faithful, dependency-free parsers for the nLab and Stacks source mirrors.

These adapters parse two pinned upstream corpus grammars, not arbitrary Markdown or
TeX supplied by users.  nLab pages use Markdown headings plus bounded, nestable
``+-- {: ...}``/``=--`` directives.  Stacks chapters use a regular section hierarchy,
balanced TeX environments, and the repository's tag manifest as identity authority.
Unknown constructs should remain source-visible; they do not justify a general
Markdown/TeX recovery layer or guessed semantic identities.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import PurePosixPath
import re
from urllib.parse import quote_plus

from app.external_sources.contracts import (
    ExternalSourceIdentityProjection,
    ExternalSourceIdentitySection,
    ParsedExternalSourceDocument,
    ExternalSourceSection,
)
from app.external_sources.references import (
    extract_nlab_redirect_aliases,
    extract_nlab_link_occurrences,
    extract_stacks_link_occurrences,
)
from doc_processing.latex_utils.statements.types import ENV_TO_TYPE
from doc_processing.tex_source.latex_utils.syntax.environments import (
    LatexEnvironmentSpan,
    scan_latex_document,
)
from doc_processing.tex_source.latex_utils.syntax.labels import (
    leading_latex_label,
    scan_latex_labels,
)


_NLAB_HEADING_RE = re.compile(
    r"(?m)^ {0,3}(?P<marks>#{1,6})[ \t]+(?P<title>.*?)[ \t]*#*[ \t]*(?:\n|$)"
)
_NLAB_SEMANTIC_DIRECTIVE_RE = re.compile(
    r"^ {0,3}\+--[ \t]*\{:(?P<attributes>[^}\n]*)\}[ \t]*(?:\r?\n|$)"
)
_NLAB_NUMBERED_DIRECTIVE_CLASS_RE = re.compile(r"(?<!\S)\.num_[^\s}]+")
_NLAB_UNNUMBERED_DIRECTIVE_CLASS_RE = re.compile(r"(?<!\S)\.un_[^\s}]+")
_NLAB_PROOF_DIRECTIVE_CLASS_RE = re.compile(r"(?<!\S)\.proof(?![^\s}])")
_NLAB_DIRECTIVE_ID_RE = re.compile(r"(?<!\S)#(?P<label>[^\s#\"'=}]+)(?!\S)")
_NLAB_DIRECTIVE_END_RE = re.compile(r"^ {0,3}=--[ \t]*(?:\r?\n|$)")
_FENCE_RE = re.compile(r"^[ \t]{0,3}(?P<fence>`{3,}|~{3,})")
_STACKS_HEADING_COMMANDS = {
    "chapter": 1,
    "section": 2,
    "subsection": 3,
    "subsubsection": 4,
    "paragraph": 5,
    "subparagraph": 6,
}
_EXTERNAL_ENVIRONMENT_TYPES = {
    **ENV_TO_TYPE,
    "discussion": "discussion",
    "fact": "fact",
    "remarks": "remark",
    "rmk": "remark",
    "prpn": "proposition",
    "situation": "situation",
    "statement": "statement",
    "terminology": "definition",
    "assum": "assumption",
    "warning": "warning",
}
_PROOF_ENVIRONMENTS = frozenset(
    {"proof", "proofsketch", "proof_sketch", "proofvariant", "proofidea"}
)
_TAGGED_EQUATION_ENVIRONMENTS = frozenset({"equation", "eqnarray"})
_LIST_ENVIRONMENTS = frozenset({"description", "enumerate", "itemize"})
_SCANNED_ENVIRONMENTS = frozenset(
    {
        *_EXTERNAL_ENVIRONMENT_TYPES,
        *_PROOF_ENVIRONMENTS,
        *_TAGGED_EQUATION_ENVIRONMENTS,
        *_LIST_ENVIRONMENTS,
    }
)
_DIRECT_TAG_RE = re.compile(r"\\tag\s*\{([0-9A-Za-z]{4})\}")
_TITLE_RE = re.compile(r"\\title\s*\{")
_ITEM_RE = re.compile(r"\\item\b")
_LABEL_REFERENCE_RE = re.compile(
    r"\\(?:auto|c|C|eq|page|v)?ref\*?\s*\{(?P<label>[^{}]+)\}"
)
_LABEL_REFERENCE_COMMAND_RE = re.compile(r"\\(?:auto|c|C|eq|page|v)?ref\*?(?![A-Za-z])")
_NLAB_HEADING_KIND_RE = re.compile(
    r"^(?P<kind>construction\s+and\s+proof|proof(?:\s+(?:sketch|idea|variant))?|"
    r"axiom|claim|conjecture|construction|corollary|definition|equation|"
    r"example|fact|lemma|proposition|remark|statement|theorem|warning)\b",
    re.IGNORECASE,
)
_NLAB_HEADING_ENVIRONMENT_PREFIX_RE = re.compile(
    r"(?:[ \t]*\r?\n)*"
    r"(?: {0,3}\{#[^\s{}]+\}[ \t]*(?:\r?\n|$))?"
    r"(?:[ \t]*\r?\n)*[ \t]*\Z"
)


@dataclass(frozen=True, slots=True)
class _Heading:
    start: int
    marker_start: int
    marker_end: int
    level: int
    title: str
    tag: str | None = None
    label: str | None = None
    directive_end: int | None = None


@dataclass(frozen=True, slots=True)
class _TaggedItem:
    start: int
    end: int
    label: str


@dataclass(frozen=True, slots=True)
class _StructuralSection:
    """Parser-owned structure without retained source-content slices."""

    key: str
    kind: str
    title: str
    heading_path: tuple[str, ...]
    parent_key: str | None
    ordinal: int
    start_offset: int
    end_offset: int
    heading_start_offset: int | None = None
    tag: str | None = None
    label: str | None = None
    explicit_proof_owner_labels: tuple[str, ...] | None = None
    linked_section_keys: tuple[str, ...] = ()
    diagnostics: tuple[str, ...] = ()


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
    """Parse the bounded nLab Markdown+iTeX grammar without rewriting source."""

    # Corpus contract: synchronization supplies pages from the pinned nLab mirror.
    # Its semantic structure is expressed by ATX headings and line-oriented nLab
    # directives, which may nest.  Treat unsupported or malformed forms as ordinary
    # source text; do not grow this adapter into a CommonMark parser, directive AST,
    # or speculative recovery framework for arbitrary Markdown.
    document_title = (title or _title_from_source_key(source_key)).strip()
    structure = _nlab_structure(raw_source)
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
        sections=_materialize_sections(raw_source, structure),
        link_occurrences=extract_nlab_link_occurrences(raw_source),
    )


def parse_stacks_document(
    source_key: str,
    raw_source: str,
    *,
    title: str | None = None,
    canonical_url: str | None = None,
    tags: Mapping[str, str] | None = None,
) -> ParsedExternalSourceDocument:
    """Parse the bounded Stacks chapter grammar and manifest-owned identities."""

    # Corpus contract: these are official Stacks TeX chapters, not arbitrary TeX
    # uploads.  The mirror uses a shallow section/subsection hierarchy, balanced
    # environments, and an authoritative tag manifest.  Formatting environments
    # remain literal content when they are not semantic; do not invent tag recovery,
    # generic TeX repair, or alternate identity sources for hypothetical inputs.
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
    environments = _shared_environments(raw_source)
    structural_sections = _external_environment_sections(
        raw_source,
        heading_sections,
        environments,
        admitted_tags,
        source="stacks",
    )
    item_sections = _stacks_item_sections(
        raw_source,
        heading_sections,
        _stacks_tagged_items(raw_source, environments),
        admitted_tags,
    )
    structure = _link_statement_proofs(
        raw_source,
        sorted(
            [*heading_sections, *structural_sections, *item_sections],
            key=lambda section: (
                section.start_offset,
                section.end_offset,
                section.ordinal,
            ),
        ),
    )
    # Re-number after interleaving headings and tagged blocks. Stable keys do
    # not depend on this presentation order.
    structure = tuple(
        replace(section, ordinal=index) for index, section in enumerate(structure)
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
        sections=_materialize_sections(raw_source, structure),
        link_occurrences=extract_stacks_link_occurrences(raw_source),
        identity_projection=_stacks_manifest_identity_projection(
            source_key, admitted_tags
        ),
    )


def discover_external_source_identities(
    source: str,
    source_key: str,
    raw_source: str | None = None,
    *,
    title: str | None = None,
    stacks_tags: Mapping[str, str] | None = None,
) -> ExternalSourceIdentityProjection:
    """Discover only the typed facts needed to populate a reference catalog."""

    normalized_source = source.strip().lower()
    if normalized_source == "nlab":
        if raw_source is None:
            raise ValueError("nLab identity discovery requires source text")
        document_title = (title or _title_from_source_key(source_key)).strip()
        return _identity_projection(
            source="nlab",
            source_key=source_key,
            title=document_title,
            structure=_nlab_structure(raw_source),
            nlab_aliases=extract_nlab_redirect_aliases(raw_source),
        )
    if normalized_source == "stacks":
        return _stacks_manifest_identity_projection(source_key, stacks_tags or {})
    raise ValueError(f"unsupported external source: {source!r}")


def _nlab_structure(text: str) -> tuple[_StructuralSection, ...]:
    """Build shared nLab structure for full parsing and identity discovery."""

    headings = _nlab_headings(text, nlab_directive_spans(text))
    heading_sections = list(_heading_sections(text, headings, lead_title="Lead"))
    environments = _shared_environments(text, markdown_fences=True)
    structural_sections = list(
        _external_environment_sections(
            text,
            heading_sections,
            environments,
            tags={},
            source="nlab",
        )
    )
    heading_sections, structural_sections = _reconcile_nlab_semantic_sections(
        text,
        heading_sections,
        structural_sections,
    )
    gap_sections = _source_gap_sections(
        text,
        [*heading_sections, *structural_sections],
    )
    return _link_statement_proofs(
        text,
        [*heading_sections, *structural_sections, *gap_sections],
    )


def _identity_projection(
    *,
    source: str,
    source_key: str,
    title: str,
    structure: tuple[_StructuralSection, ...],
    nlab_aliases: tuple[str, ...] = (),
) -> ExternalSourceIdentityProjection:
    return ExternalSourceIdentityProjection(
        source=source,
        source_key=source_key,
        title=title,
        sections=tuple(
            ExternalSourceIdentitySection(
                key=section.key,
                title=section.title,
                tag=section.tag,
                label=section.label,
            )
            for section in structure
        ),
        nlab_aliases=nlab_aliases,
    )


def _stacks_manifest_identity_projection(
    source_key: str,
    tags: Mapping[str, str],
) -> ExternalSourceIdentityProjection:
    """Use authoritative manifest ownership without scanning chapter TeX."""

    stem = PurePosixPath(source_key).stem
    prefix = f"{stem}-"
    owned: dict[tuple[str, str], None] = {}
    for possible_label, possible_tag in tags.items():
        if re.fullmatch(r"[0-9A-Za-z]{4}", possible_tag):
            label, tag = possible_label, possible_tag.upper()
        elif re.fullmatch(r"[0-9A-Za-z]{4}", possible_label):
            label, tag = possible_tag, possible_label.upper()
        else:
            continue
        full_label = label if label.startswith(prefix) else f"{prefix}{label}"
        owned[(full_label, tag)] = None
    return ExternalSourceIdentityProjection(
        source="stacks",
        source_key=source_key,
        title=source_key,
        sections=tuple(
            ExternalSourceIdentitySection(
                key=f"tag:{tag}",
                tag=tag,
                label=full_label.removeprefix(prefix),
            )
            for full_label, tag in sorted(owned)
        ),
    )


def _materialize_sections(
    text: str,
    structure: tuple[_StructuralSection, ...],
) -> tuple[ExternalSourceSection, ...]:
    return tuple(
        ExternalSourceSection(
            key=section.key,
            kind=section.kind,
            title=section.title,
            heading_path=section.heading_path,
            parent_key=section.parent_key,
            ordinal=section.ordinal,
            start_offset=section.start_offset,
            end_offset=section.end_offset,
            content=text[section.start_offset : section.end_offset],
            heading_start_offset=section.heading_start_offset,
            tag=section.tag,
            label=section.label,
            explicit_proof_owner_labels=section.explicit_proof_owner_labels,
            linked_section_keys=section.linked_section_keys,
            diagnostics=section.diagnostics,
        )
        for section in structure
    )


def nlab_directive_spans(text: str) -> dict[int, int]:
    """Pair bounded directive lines outside fences, including nested pairs."""

    spans: dict[int, int] = {}
    openers: list[int] = []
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
        elif fence is None:
            if _NLAB_SEMANTIC_DIRECTIVE_RE.fullmatch(line):
                openers.append(offset)
            elif _NLAB_DIRECTIVE_END_RE.fullmatch(line) and openers:
                spans[openers.pop()] = offset + len(line)
        offset += len(line)
    return spans


def _nlab_headings(
    text: str, directive_spans: Mapping[int, int]
) -> tuple[_Heading, ...]:
    headings: list[_Heading] = []
    fence: str | None = None
    preceding_directive_start: int | None = None
    preceding_directive_end: int | None = None
    preceding_directive_label: str | None = None
    preceding_semantic_directive: str | None = None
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
            preceding_directive_start = None
            preceding_directive_end = None
            preceding_directive_label = None
            preceding_semantic_directive = None
            continue
        if fence is None and (match := _NLAB_HEADING_RE.match(line)):
            heading_kind = _NLAB_HEADING_KIND_RE.match(match.group("title").strip())
            directive_matches_heading = bool(
                preceding_semantic_directive
                and preceding_directive_end is not None
                and (
                    preceding_semantic_directive in {"numbered", "unnumbered"}
                    or preceding_semantic_directive == "proof"
                    and heading_kind is not None
                    and _is_proof_family(heading_kind.group("kind").casefold())
                )
            )
            headings.append(
                _Heading(
                    start=(
                        preceding_directive_start
                        if directive_matches_heading
                        and preceding_directive_start is not None
                        else offset
                    ),
                    marker_start=offset,
                    marker_end=offset + len(line),
                    level=len(match.group("marks")),
                    title=match.group("title").strip(),
                    label=(
                        preceding_directive_label if directive_matches_heading else None
                    ),
                    directive_end=(
                        preceding_directive_end if directive_matches_heading else None
                    ),
                )
            )
        directive = _NLAB_SEMANTIC_DIRECTIVE_RE.match(line) if fence is None else None
        attributes = directive.group("attributes") if directive is not None else ""
        numbered = _NLAB_NUMBERED_DIRECTIVE_CLASS_RE.search(attributes) is not None
        unnumbered = _NLAB_UNNUMBERED_DIRECTIVE_CLASS_RE.search(attributes) is not None
        proof = _NLAB_PROOF_DIRECTIVE_CLASS_RE.search(attributes) is not None
        directive_id = (
            _NLAB_DIRECTIVE_ID_RE.search(attributes) if numbered or unnumbered else None
        )
        preceding_directive_start = offset if numbered or unnumbered or proof else None
        preceding_directive_end = (
            directive_spans.get(offset) if numbered or unnumbered or proof else None
        )
        preceding_directive_label = (
            directive_id.group("label") if directive_id else None
        )
        preceding_semantic_directive = (
            "numbered"
            if numbered
            else "unnumbered"
            if unnumbered
            else "proof"
            if proof
            else None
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
                marker_start=match.start(),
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
) -> tuple[_StructuralSection, ...]:
    sections: list[_StructuralSection] = []
    lead_end = headings[0].start if headings else len(text)
    sections.append(
        _StructuralSection(
            key="lead",
            kind="lead",
            title=lead_title,
            heading_path=(),
            parent_key=None,
            ordinal=0,
            start_offset=0,
            end_offset=lead_end,
        )
    )
    stack: list[tuple[int, str, str]] = []
    directive_owners: list[tuple[int, str, tuple[str, ...]]] = []
    used_keys: dict[str, int] = {"lead": 1}
    for index, heading in enumerate(headings):
        while directive_owners and directive_owners[-1][0] <= heading.start:
            directive_owners.pop()
        while stack and stack[-1][0] >= heading.level:
            stack.pop()
        if directive_owners:
            _, parent_key, parent_path = directive_owners[-1]
            heading_path = (*parent_path, heading.title)
        else:
            parent_key = stack[-1][1] if stack else None
            heading_path = tuple(item[2] for item in stack) + (heading.title,)
        base_key = "heading:" + "/".join(_slug(part) for part in heading_path)
        key = _unique_key(base_key, used_keys)
        default_end = (
            headings[index + 1].start if index + 1 < len(headings) else len(text)
        )
        if directive_owners:
            default_end = min(default_end, directive_owners[-1][0])
        end = heading.directive_end or default_end
        sections.append(
            _StructuralSection(
                key=f"tag:{heading.tag}" if heading.tag else key,
                kind="section",
                title=heading.title,
                heading_path=heading_path,
                parent_key=parent_key,
                ordinal=len(sections),
                start_offset=heading.start,
                end_offset=end,
                heading_start_offset=heading.marker_start,
                tag=heading.tag,
                label=heading.label or _leading_label(text, heading.marker_end),
            )
        )
        stack.append(
            (
                heading.level,
                f"tag:{heading.tag}" if heading.tag else key,
                heading.title,
            )
        )
        if heading.directive_end is not None:
            directive_owners.append((heading.directive_end, key, heading_path))
    return tuple(sections)


def _source_gap_sections(
    text: str,
    sections: list[_StructuralSection],
) -> tuple[_StructuralSection, ...]:
    """Represent nonblank source outside every parser-owned section exactly once."""

    covered = sorted(
        (section.start_offset, section.end_offset)
        for section in sections
        if section.end_offset > section.start_offset
    )
    merged: list[tuple[int, int]] = []
    for start, end in covered:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))

    gaps: list[_StructuralSection] = []
    cursor = 0
    for start, end in (*merged, (len(text), len(text))):
        if cursor < start and text[cursor:start].strip():
            gaps.append(
                _StructuralSection(
                    key=f"passage:{len(gaps) + 1}",
                    kind="passage",
                    title="Passage",
                    heading_path=(),
                    parent_key=None,
                    ordinal=0,
                    start_offset=cursor,
                    end_offset=start,
                )
            )
        cursor = max(cursor, end)
    return tuple(gaps)


def _shared_environments(
    text: str,
    *,
    markdown_fences: bool = False,
) -> tuple[LatexEnvironmentSpan, ...]:
    """Return admitted balanced environments from the shared TeX scanner."""

    environments = scan_latex_document(
        text,
        environment_names=_SCANNED_ENVIRONMENTS,
    ).environments
    if not markdown_fences:
        return environments
    fences = _markdown_fence_spans(text)
    return tuple(
        environment
        for environment in environments
        if not any(start <= environment.start < end for start, end in fences)
    )


def _markdown_fence_spans(text: str) -> tuple[tuple[int, int], ...]:
    spans: list[tuple[int, int]] = []
    active_start: int | None = None
    active_marker: str | None = None
    offset = 0
    for line in text.splitlines(keepends=True):
        match = _FENCE_RE.match(line)
        if match is not None:
            marker = match.group("fence")
            if active_start is None:
                active_start = offset
                active_marker = marker[0]
            elif marker[0] == active_marker:
                spans.append((active_start, offset + len(line)))
                active_start = None
                active_marker = None
        offset += len(line)
    if active_start is not None:
        spans.append((active_start, len(text)))
    return tuple(spans)


def _external_environment_sections(
    text: str,
    headings: list[_StructuralSection],
    environments: tuple[LatexEnvironmentSpan, ...],
    tags: Mapping[str, str],
    *,
    source: str,
) -> tuple[_StructuralSection, ...]:
    sections: list[_StructuralSection] = []
    used_keys: dict[str, int] = {section.key: 1 for section in headings}
    for environment in environments:
        name = environment.base_name.casefold()
        if name in _LIST_ENVIRONMENTS:
            continue
        parent = _containing_heading(headings, environment.start)
        if parent is None and source == "nlab":
            parent = _nlab_parent_after_closed_directive(
                text, headings, environment.start
            )
        parent_key = parent.key if parent is not None else "lead"
        heading_path = parent.heading_path if parent is not None else ()
        body = (
            text[environment.start : environment.end]
            if name in _TAGGED_EQUATION_ENVIRONMENTS
            else ""
        )
        optional_title = (
            environment.optional_args[0] if environment.optional_args else None
        )
        if name in _PROOF_ENVIRONMENTS:
            base_key = f"{parent_key}:proof"
            key = _unique_key(base_key, used_keys)
            sections.append(
                _StructuralSection(
                    key=key,
                    kind="proof",
                    title=optional_title or _proof_title(name),
                    heading_path=heading_path,
                    parent_key=parent_key,
                    ordinal=len(sections),
                    start_offset=environment.start,
                    end_offset=environment.end,
                    label=_leading_label(text, environment.body_start),
                    explicit_proof_owner_labels=_proof_owner_labels(
                        optional_title or ""
                    ),
                )
            )
            continue
        label = _leading_label(text, environment.body_start)
        tag = _resolve_tag(
            label,
            body if name in _TAGGED_EQUATION_ENVIRONMENTS else "",
            tags,
        )
        if name in _TAGGED_EQUATION_ENVIRONMENTS:
            if source == "stacks" and tag is None:
                continue
            identity = (
                f"tag:{tag}"
                if tag
                else f"{parent_key}:equation:{_slug(label or str(environment.start))}"
            )
            key = identity if tag else _unique_key(identity, used_keys)
            sections.append(
                _StructuralSection(
                    key=key,
                    kind="tagged_equation" if tag else "equation",
                    title="Equation",
                    heading_path=heading_path,
                    parent_key=parent_key,
                    ordinal=len(sections),
                    start_offset=environment.start,
                    end_offset=environment.end,
                    tag=tag,
                    label=label,
                )
            )
            continue
        canonical_name = _EXTERNAL_ENVIRONMENT_TYPES[name]
        identity = (
            f"tag:{tag}"
            if tag
            else (
                f"{parent_key}:{canonical_name}:"
                f"{_slug(label or optional_title or str(environment.start))}"
            )
        )
        key = identity if tag else _unique_key(identity, used_keys)
        display_title = canonical_name.replace("_", " ").title()
        if optional_title:
            display_title = f"{display_title} ({optional_title.strip()})"
        sections.append(
            _StructuralSection(
                key=key,
                kind="tagged_statement" if tag else "statement",
                title=display_title,
                heading_path=heading_path,
                parent_key=parent_key,
                ordinal=len(sections),
                start_offset=environment.start,
                end_offset=environment.end,
                tag=tag,
                label=label,
            )
        )
    return tuple(sections)


def _proof_title(environment_name: str) -> str:
    return {
        "proofsketch": "Proof sketch",
        "proof_sketch": "Proof sketch",
        "proofidea": "Proof idea",
        "proofvariant": "Proof variant",
    }.get(environment_name, "Proof")


def _reconcile_nlab_semantic_sections(
    text: str,
    headings: list[_StructuralSection],
    environments: list[_StructuralSection],
) -> tuple[list[_StructuralSection], list[_StructuralSection]]:
    """Make a semantic Markdown heading the canonical wrapper for its environment."""

    classified: list[_StructuralSection] = []
    environment_keys_owned_by_headings: set[str] = set()
    for heading in headings:
        match = _NLAB_HEADING_KIND_RE.match(heading.title.strip())
        if match is None:
            classified.append(heading)
            continue
        raw_kind = match.group("kind").casefold()
        family = "proof" if _is_proof_family(raw_kind) else raw_kind
        kind = (
            "proof"
            if _is_proof_family(raw_kind)
            else "equation"
            if raw_kind == "equation"
            else "statement"
        )
        if heading.heading_start_offset is None:
            raise RuntimeError("semantic Markdown heading is missing its marker offset")
        heading_body_start = text.find(
            "\n", heading.heading_start_offset, heading.end_offset
        )
        heading_body_start = (
            heading.end_offset if heading_body_start < 0 else heading_body_start + 1
        )
        contained_environments = tuple(
            environment
            for environment in environments
            if environment.kind == kind
            and heading.start_offset < environment.start_offset
            and environment.end_offset <= heading.end_offset
        )
        if len(contained_environments) > 1:
            classified.append(heading)
            continue
        owned_environments = tuple(
            environment
            for environment in contained_environments
            if kind == "proof"
            or family == "statement"
            or _semantic_family(environment) == family
        )
        if owned_environments:
            prefix = text[heading_body_start : owned_environments[0].start_offset]
            if _NLAB_HEADING_ENVIRONMENT_PREFIX_RE.fullmatch(prefix) is None:
                classified.append(heading)
                continue
        environment_keys_owned_by_headings.update(
            environment.key for environment in owned_environments
        )
        label = heading.label
        if label is None and owned_environments:
            label = owned_environments[0].label
        explicit_proof_owner_labels = (
            _proof_owner_labels(heading.title) if kind == "proof" else None
        )
        if owned_environments:
            child_claim = owned_environments[0].explicit_proof_owner_labels
            if child_claim is not None:
                combined_claim = [*(explicit_proof_owner_labels or ()), *child_claim]
                explicit_proof_owner_labels = tuple(dict.fromkeys(combined_claim))
        classified.append(
            replace(
                heading,
                kind=kind,
                label=label,
                explicit_proof_owner_labels=explicit_proof_owner_labels,
            )
        )
    return classified, [
        environment
        for environment in environments
        if environment.key not in environment_keys_owned_by_headings
    ]


def _link_statement_proofs(
    text: str,
    sections: list[_StructuralSection],
) -> tuple[_StructuralSection, ...]:
    """Link explicit or structurally adjacent proofs without distant guessing."""

    ordered = sorted(
        sections,
        key=lambda section: (
            section.start_offset,
            section.end_offset,
            section.ordinal,
        ),
    )
    statements = [
        section
        for section in ordered
        if section.kind in {"statement", "tagged_statement"}
    ]
    statement_by_label: dict[str, list[_StructuralSection]] = {}
    sections_by_key = {section.key: section for section in ordered}
    for statement in statements:
        if statement.label:
            statement_by_label.setdefault(statement.label, []).append(statement)

    proof_owner: dict[str, str] = {}
    proof_diagnostics: dict[str, tuple[str, ...]] = {}
    for proof in (section for section in ordered if section.kind == "proof"):
        has_explicit_reference = proof.explicit_proof_owner_labels is not None
        if has_explicit_reference:
            owner = _explicit_proof_owner(
                proof,
                statement_by_label=statement_by_label,
                sections_by_key=sections_by_key,
            )
            if owner is not None and _has_intervening_semantic_statement(
                owner,
                proof,
                ordered,
            ):
                owner = None
                proof_diagnostics[proof.key] = ("noncontiguous_explicit_proof_owner",)
            elif owner is None:
                proof_diagnostics[proof.key] = ("unlinked_explicit_proof_owner",)
        else:
            owner = None
            candidates = [
                statement
                for statement in statements
                if statement.start_offset < proof.start_offset
                and (
                    proof.parent_key == statement.key
                    or _proof_link_parent(proof, sections_by_key)
                    == _proof_link_parent(statement, sections_by_key)
                )
            ]
            if candidates:
                candidate = max(
                    candidates,
                    key=lambda section: (section.start_offset, section.end_offset),
                )
                if not _has_intervening_heading_barrier(
                    candidate,
                    proof,
                    ordered,
                ):
                    owner = candidate
        if owner is not None:
            proof_owner[proof.key] = owner.key
        elif proof.key not in proof_diagnostics:
            proof_diagnostics[proof.key] = ("unlinked_proof_owner",)

    key_replacements: dict[str, str] = {}
    used_keys = {section.key: 1 for section in ordered if section.kind != "proof"}
    for proof in (section for section in ordered if section.kind == "proof"):
        owner_key = proof_owner.get(proof.key)
        if owner_key is None:
            used_keys[proof.key] = 1
            continue
        key_replacements[proof.key] = _unique_key(f"{owner_key}:proof", used_keys)
    proof_owner = {
        key_replacements.get(proof_key, proof_key): owner_key
        for proof_key, owner_key in proof_owner.items()
    }
    ordered = [
        replace(
            section,
            key=key_replacements.get(section.key, section.key),
            parent_key=(
                key_replacements.get(section.parent_key, section.parent_key)
                if section.parent_key is not None
                else None
            ),
            diagnostics=proof_diagnostics.get(section.key, section.diagnostics),
        )
        for section in ordered
    ]

    proofs_by_owner: dict[str, list[str]] = {}
    for proof_key, owner_key in proof_owner.items():
        proofs_by_owner.setdefault(owner_key, []).append(proof_key)
    linked = [
        replace(
            section,
            linked_section_keys=(proof_owner[section.key],),
        )
        if section.key in proof_owner
        else replace(
            section,
            linked_section_keys=tuple(proofs_by_owner.get(section.key, ())),
        )
        if section.kind in {"statement", "tagged_statement"}
        else section
        for section in ordered
    ]
    return tuple(
        replace(section, ordinal=index) for index, section in enumerate(linked)
    )


def _semantic_family(section: _StructuralSection) -> str:
    title = section.title.casefold().split(" (", 1)[0]
    return "proof" if title.startswith("proof") else title


def _is_proof_family(kind: str) -> bool:
    return kind.startswith("proof") or kind == "construction and proof"


def _explicit_proof_owner(
    proof: _StructuralSection,
    *,
    statement_by_label: Mapping[str, list[_StructuralSection]],
    sections_by_key: Mapping[str, _StructuralSection],
) -> _StructuralSection | None:
    referenced = proof.explicit_proof_owner_labels or ()
    candidates = {
        statement.key: statement
        for label in referenced
        for statement in statement_by_label.get(label, ())
        if statement.start_offset < proof.start_offset
        and (
            proof.parent_key == statement.key
            or _proof_link_parent(proof, sections_by_key)
            == _proof_link_parent(statement, sections_by_key)
        )
    }
    return next(iter(candidates.values())) if len(candidates) == 1 else None


def _proof_owner_labels(title: str) -> tuple[str, ...] | None:
    """Preserve an explicit proof claim even when its references are malformed."""

    if _LABEL_REFERENCE_COMMAND_RE.search(title) is None:
        return None
    return tuple(
        dict.fromkeys(
            match.group("label").strip()
            for match in _LABEL_REFERENCE_RE.finditer(title)
        )
    )


def _proof_link_parent(
    section: _StructuralSection,
    sections_by_key: Mapping[str, _StructuralSection],
) -> str | None:
    parent = sections_by_key.get(section.parent_key or "")
    if (
        parent is not None
        and _NLAB_HEADING_KIND_RE.match(parent.title.strip()) is not None
    ):
        return parent.parent_key
    return section.parent_key


def _has_intervening_heading_barrier(
    statement: _StructuralSection,
    proof: _StructuralSection,
    sections: list[_StructuralSection],
) -> bool:
    return any(
        section.kind != "proof"
        and section.start_offset >= statement.end_offset
        and section.start_offset < proof.start_offset
        and section.heading_start_offset is not None
        for section in sections
        if section.key not in {statement.key, proof.key}
    )


def _has_intervening_semantic_statement(
    statement: _StructuralSection,
    proof: _StructuralSection,
    sections: list[_StructuralSection],
) -> bool:
    return any(
        section.kind in {"statement", "tagged_statement"}
        and section.key != statement.key
        and statement.end_offset <= section.start_offset < proof.start_offset
        for section in sections
    )


def _tag_stacks_lead(
    text: str,
    lead: _StructuralSection,
    tags: Mapping[str, str],
) -> _StructuralSection:
    """Attach the chapter's phantom public anchor to its lead projection."""

    lead_text = text[lead.start_offset : lead.end_offset]
    phantom = re.search(r"\\phantomsection\b", lead_text)
    if phantom is None or _is_commented(text, lead.start_offset + phantom.start()):
        return lead
    label = _leading_label(text, lead.start_offset + phantom.end())
    tag = _resolve_tag(label, "", tags)
    return replace(lead, key=f"tag:{tag}", tag=tag, label=label) if tag else lead


def _leading_label(text: str, position: int) -> str | None:
    return leading_latex_label(text, position)


def _stacks_tagged_items(
    text: str,
    environments: tuple[LatexEnvironmentSpan, ...],
) -> tuple[_TaggedItem, ...]:
    """Locate labelled items inside shared-scanner list boundaries."""

    lists = tuple(
        environment
        for environment in environments
        if environment.base_name.casefold() in _LIST_ENVIRONMENTS
    )
    found: list[_TaggedItem] = []
    for owner in lists:
        nested = tuple(
            candidate
            for candidate in lists
            if owner.start < candidate.start and candidate.end < owner.end
        )
        item_starts = [
            match.start()
            for match in _ITEM_RE.finditer(text, owner.body_start, owner.body_end)
            if not _is_commented(text, match.start())
            and not any(
                environment.start <= match.start() < environment.end
                for environment in nested
            )
        ]
        for index, item_start in enumerate(item_starts):
            item_end = (
                item_starts[index + 1]
                if index + 1 < len(item_starts)
                else owner.body_end
            )
            label = next(
                (
                    candidate.value
                    for candidate in scan_latex_labels(
                        text,
                        start=item_start,
                        end=item_end,
                    )
                    if candidate.value.startswith("item-")
                    and not any(
                        environment.start <= candidate.start < environment.end
                        for environment in nested
                    )
                ),
                None,
            )
            if label is not None:
                found.append(_TaggedItem(start=item_start, end=item_end, label=label))
    return tuple(sorted(found, key=lambda item: (item.start, item.end)))


def _stacks_item_sections(
    text: str,
    headings: list[_StructuralSection],
    items: tuple[_TaggedItem, ...],
    tags: Mapping[str, str],
) -> tuple[_StructuralSection, ...]:
    sections: list[_StructuralSection] = []
    for item in items:
        tag = _resolve_tag(item.label, "", tags)
        if tag is None:
            continue
        parent = _containing_heading(headings, item.start)
        parent_key = parent.key if parent is not None else "lead"
        heading_path = parent.heading_path if parent is not None else ()
        sections.append(
            _StructuralSection(
                key=f"tag:{tag}",
                kind="tagged_item",
                title="List item",
                heading_path=heading_path,
                parent_key=parent_key,
                ordinal=len(sections),
                start_offset=item.start,
                end_offset=item.end,
                tag=tag,
                label=item.label,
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
    headings: list[_StructuralSection], position: int
) -> _StructuralSection | None:
    candidates = [
        section
        for section in headings
        if section.start_offset <= position < section.end_offset
    ]
    return candidates[-1] if candidates else None


def _nlab_parent_after_closed_directive(
    text: str,
    headings: list[_StructuralSection],
    position: int,
) -> _StructuralSection | None:
    previous = next(
        (
            section
            for section in reversed(headings)
            if section.end_offset <= position
            and text[section.start_offset : section.end_offset].rstrip().endswith("=--")
        ),
        None,
    )
    if previous is None or previous.parent_key is None:
        return None
    return next(
        (section for section in headings if section.key == previous.parent_key),
        None,
    )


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
    return "https://ncatlab.org/nlab/show/" + quote_plus(title)


__all__ = [
    "nlab_directive_spans",
    "discover_external_source_identities",
    "parse_nlab_document",
    "parse_external_source_file",
    "parse_stacks_document",
]
