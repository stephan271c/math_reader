"""Structure-aware lexical passage construction for local external-source corpora."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import re

from app.external_sources.contracts import (
    ParsedExternalSourceDocument,
    ExternalSourceChunkingConfig,
    ExternalSourceSearchChunk,
    ExternalSourceSection,
)
from doc_processing.retrieval.search_normalization import normalize_search_text


_INDEPENDENT_TITLE_RE = re.compile(
    r"^(?:axiom|claim|conjecture|construction|definition|equation|example|"
    r"exercise|fact|lemma|proposition|remark|theorem|warning)\b",
    re.IGNORECASE,
)
_BLANK_BOUNDARY_RE = re.compile(r"\n[ \t]*\n+")
_LIST_BOUNDARY_RE = re.compile(r"(?m)(?=^[ \t]*(?:[-+*][ \t]+|\d+[.)][ \t]+))")
_FENCED_BLOCK_RE = re.compile(
    r"(?ms)^[ \t]{0,3}(?P<fence>`{3,}|~{3,}).*?^[ \t]{0,3}(?P=fence)[ \t]*(?:\n|$)"
)
_DISPLAY_DOLLAR_RE = re.compile(r"(?s)\$\$.*?\$\$")
_DISPLAY_BRACKET_RE = re.compile(r"(?s)\\\[.*?\\\]")
_TEX_ENV_START_RE = re.compile(r"\\begin\s*\{(?P<name>[A-Za-z*@]+)\}")
_STORAGE_KEY_MAX_CHARS = 1024


@dataclass(frozen=True, slots=True)
class _Unit:
    represented_section_keys: tuple[str, ...]
    kind: str
    title: str
    heading_path: tuple[str, ...]
    parent_key: str | None
    start_offset: int
    end_offset: int
    text: str
    independent: bool = False
    diagnostics: tuple[str, ...] = ()


def build_external_source_chunks(
    document: ParsedExternalSourceDocument,
    *,
    config: ExternalSourceChunkingConfig = ExternalSourceChunkingConfig(),
) -> tuple[ExternalSourceSearchChunk, ...]:
    """Build bounded passages while leaving authoritative article text intact."""

    units = _document_units(document)
    split_units = tuple(
        split for unit in units for split in _split_unit(unit, config.soft_max_chars)
    )
    combined_units = _combine_short_units(split_units, config)
    chunks: list[ExternalSourceSearchChunk] = []
    key_counts: dict[str, int] = {}
    for unit in combined_units:
        context = "\n".join(
            part for part in (document.title, *unit.heading_path, unit.text) if part
        )
        search_text = normalize_search_text(context)
        if not search_text:
            # A punctuation/math-only article title is possible. The fallback
            # remains deterministic lexical metadata rather than changing the
            # canonical passage.
            search_text = normalize_search_text(document.source_key) or "reference"
        base_key = "+".join(unit.represented_section_keys)
        count = key_counts.get(base_key, 0) + 1
        key_counts[base_key] = count
        raw_chunk_key = base_key if count == 1 else f"{base_key}:part:{count}"
        chunk_key = (
            raw_chunk_key
            if len(raw_chunk_key) <= _STORAGE_KEY_MAX_CHARS
            else f"sections:sha256:{sha256(raw_chunk_key.encode()).hexdigest()}"
        )
        oversized = len(unit.text) > config.soft_max_chars
        chunks.append(
            ExternalSourceSearchChunk(
                chunk_key=chunk_key,
                represented_section_keys=unit.represented_section_keys,
                kind=unit.kind,
                heading_path=unit.heading_path,
                canonical_text=unit.text,
                search_text=search_text,
                is_oversized=oversized,
                diagnostics=unit.diagnostics,
            )
        )
    return tuple(chunks)


def _document_units(document: ParsedExternalSourceDocument) -> tuple[_Unit, ...]:
    if document.source != "stacks":
        return tuple(
            unit
            for section in document.sections
            if (unit := _section_unit(section)) is not None
        )

    headings = [
        section for section in document.sections if section.kind in {"lead", "section"}
    ]
    atoms = [
        section
        for section in document.sections
        if section.kind not in {"lead", "section"}
    ]
    units: list[_Unit] = []
    for heading in headings:
        children = tuple(
            atom
            for atom in atoms
            if heading.start_offset <= atom.start_offset
            and atom.end_offset <= heading.end_offset
        )
        units.extend(_partition_section(heading, children, document.markdown))
    return tuple(sorted(units, key=lambda unit: (unit.start_offset, unit.end_offset)))


def _partition_section(
    owner: ExternalSourceSection,
    descendants: tuple[ExternalSourceSection, ...],
    projection: str,
) -> tuple[_Unit, ...]:
    """Partition overlapping Stacks structure into one source-faithful stream."""

    ordered = sorted(
        descendants,
        key=lambda section: (
            section.start_offset,
            -section.end_offset,
            section.ordinal,
        ),
    )
    direct: list[ExternalSourceSection] = []
    for candidate in ordered:
        if any(
            parent.start_offset <= candidate.start_offset
            and candidate.end_offset <= parent.end_offset
            and (parent.start_offset, parent.end_offset)
            != (candidate.start_offset, candidate.end_offset)
            for parent in ordered
            if parent is not candidate
        ):
            continue
        direct.append(candidate)
    if not direct:
        unit = _section_unit(owner)
        return (unit,) if unit is not None else ()

    units: list[_Unit] = []
    cursor = owner.start_offset
    for child in direct:
        if child.start_offset > cursor:
            gap = _span_unit(
                owner,
                projection,
                cursor,
                child.start_offset,
                kind="passage",
            )
            if gap is not None:
                units.append(gap)
        nested = tuple(
            candidate
            for candidate in descendants
            if candidate is not child
            and child.start_offset <= candidate.start_offset
            and candidate.end_offset <= child.end_offset
        )
        units.extend(_partition_section(child, nested, projection))
        cursor = max(cursor, child.end_offset)
    if cursor < owner.end_offset:
        gap = _span_unit(
            owner,
            projection,
            cursor,
            owner.end_offset,
            kind="passage",
        )
        if gap is not None:
            units.append(gap)
    return tuple(units)


def _section_unit(section: ExternalSourceSection) -> _Unit | None:
    if not section.content.strip():
        return None
    independent = (
        bool(section.tag)
        or section.kind
        in {
            "tagged_statement",
            "statement",
            "proof",
        }
        or bool(_INDEPENDENT_TITLE_RE.match(section.title))
    )
    return _Unit(
        represented_section_keys=(section.key,),
        kind=section.kind,
        title=section.title,
        heading_path=section.heading_path,
        parent_key=section.parent_key,
        start_offset=section.start_offset,
        end_offset=section.end_offset,
        text=section.content,
        independent=independent,
    )


def _span_unit(
    section: ExternalSourceSection,
    projection: str,
    start: int,
    end: int,
    *,
    kind: str,
) -> _Unit | None:
    content = projection[start:end]
    if not content.strip():
        return None
    return _Unit(
        represented_section_keys=(section.key,),
        kind=kind,
        title=section.title,
        heading_path=section.heading_path,
        parent_key=section.parent_key,
        start_offset=start,
        end_offset=end,
        text=content,
    )


def _split_unit(unit: _Unit, soft_max_chars: int) -> tuple[_Unit, ...]:
    if len(unit.text) <= soft_max_chars:
        return (unit,)
    if unit.independent:
        return (
            replace(
                unit,
                diagnostics=(*unit.diagnostics, "oversized_atomic_section"),
            ),
        )

    boundaries = _safe_boundaries(unit.text)
    if not boundaries:
        return (
            replace(
                unit,
                diagnostics=(*unit.diagnostics, "oversized_no_safe_boundary"),
            ),
        )

    spans: list[tuple[int, int]] = []
    start = 0
    last_safe = 0
    for boundary in (*boundaries, len(unit.text)):
        if boundary <= start:
            continue
        if boundary - start <= soft_max_chars:
            last_safe = boundary
            continue
        if last_safe > start:
            spans.append((start, last_safe))
            start = last_safe
        # The next safe block itself exceeds the target. Retain it whole.
        if boundary - start > soft_max_chars:
            spans.append((start, boundary))
            start = boundary
        last_safe = boundary
    if start < len(unit.text):
        spans.append((start, len(unit.text)))
    if len(spans) <= 1:
        return (
            replace(
                unit,
                diagnostics=(*unit.diagnostics, "oversized_no_safe_boundary"),
            ),
        )
    return tuple(
        replace(
            unit,
            start_offset=unit.start_offset + start,
            end_offset=unit.start_offset + end,
            text=unit.text[start:end],
            diagnostics=(
                (*unit.diagnostics, "oversized_safe_block")
                if end - start > soft_max_chars
                else unit.diagnostics
            ),
        )
        for start, end in spans
        if unit.text[start:end].strip()
    )


def _safe_boundaries(text: str) -> tuple[int, ...]:
    protected = _protected_spans(text)
    boundaries: set[int] = set()
    for pattern in (_BLANK_BOUNDARY_RE, _LIST_BOUNDARY_RE):
        for match in pattern.finditer(text):
            boundary = match.end() if pattern is _BLANK_BOUNDARY_RE else match.start()
            if (
                boundary
                and boundary < len(text)
                and not _inside_spans(boundary, protected)
            ):
                boundaries.add(boundary)
    return tuple(sorted(boundaries))


def _protected_spans(text: str) -> tuple[tuple[int, int], ...]:
    spans = [
        (match.start(), match.end())
        for pattern in (_FENCED_BLOCK_RE, _DISPLAY_DOLLAR_RE, _DISPLAY_BRACKET_RE)
        for match in pattern.finditer(text)
    ]
    for match in _TEX_ENV_START_RE.finditer(text):
        name = match.group("name")
        end_match = re.search(rf"\\end\s*\{{{re.escape(name)}\}}", text[match.end() :])
        if end_match:
            spans.append((match.start(), match.end() + end_match.end()))
    return tuple(sorted(spans))


def _inside_spans(position: int, spans: tuple[tuple[int, int], ...]) -> bool:
    return any(start < position < end for start, end in spans)


def _combine_short_units(
    units: tuple[_Unit, ...], config: ExternalSourceChunkingConfig
) -> tuple[_Unit, ...]:
    combined: list[_Unit] = []
    index = 0
    while index < len(units):
        current = units[index]
        index += 1
        while (
            len(current.text) < config.soft_min_chars
            and index < len(units)
            and _can_combine(current, units[index], config.soft_max_chars)
        ):
            following = units[index]
            current = replace(
                current,
                represented_section_keys=tuple(
                    dict.fromkeys(
                        (
                            *current.represented_section_keys,
                            *following.represented_section_keys,
                        )
                    )
                ),
                kind="passage",
                end_offset=following.end_offset,
                text=current.text + following.text,
                diagnostics=(*current.diagnostics, *following.diagnostics),
            )
            index += 1
        combined.append(current)
    return tuple(combined)


def _can_combine(left: _Unit, right: _Unit, soft_max_chars: int) -> bool:
    if left.independent or right.independent:
        return False
    if left.end_offset != right.start_offset:
        return False
    if len(left.text) + len(right.text) > soft_max_chars:
        return False
    left_keys = set(left.represented_section_keys)
    right_keys = set(right.represented_section_keys)
    if left_keys != right_keys and any(
        key.startswith("tag:") for key in left_keys | right_keys
    ):
        # A chunk must have one unambiguous preferred Stacks identity. This is
        # especially important when a tagged statement is partitioned around
        # a nested tagged equation or item.
        return False
    introduction_with_first_child = right.parent_key in left_keys
    lead_with_first_heading = left.kind == "lead" and right.kind in {
        "section",
        "passage",
    }
    sibling_sections = (
        left.parent_key is not None and left.parent_key == right.parent_key
    )
    return introduction_with_first_child or lead_with_first_heading or sibling_sections


__all__ = ["build_external_source_chunks"]
