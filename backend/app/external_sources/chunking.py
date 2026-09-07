"""Structure-aware lexical passage construction for local external-source corpora."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import re

from app.external_sources.contracts import (
    ExternalSourceChunkingConfig,
    ExternalSourceLinkOccurrence,
    ExternalSourceSearchChunk,
    ExternalSourceSection,
    ParsedExternalSourceDocument,
)
from app.external_sources.display_markdown import (
    render_external_source_display_markdown,
)
from app.external_sources.references import (
    render_model_text,
)
from app.external_sources.parsing import nlab_directive_spans
from doc_processing.markdown.planning import ProtectedSpan, plan_chunk_spans
from doc_processing.retrieval.search_normalization import normalize_search_text
from doc_processing.tex_source.latex_utils.syntax.environments import (
    scan_latex_environment_spans,
    unmatched_latex_environment_starts,
)


_PROTECTED_TITLE_RE = re.compile(
    r"^(?:axiom|claim|conjecture|construction|definition|equation|example|"
    r"exercise|fact|lemma|proposition|remark|theorem|warning)\b",
    re.IGNORECASE,
)
_SEMANTIC_SECTION_TITLE_RE = re.compile(
    r"^(?:construction|definition|example|remark|warning)\b",
    re.IGNORECASE,
)
_BLANK_BOUNDARY_RE = re.compile(r"\n[ \t]*\n+")
_LIST_BOUNDARY_RE = re.compile(r"(?m)(?=^[ \t]*(?:[-+*][ \t]+|\d+[.)][ \t]+))")
_FENCED_BLOCK_RE = re.compile(
    r"(?ms)^[ \t]{0,3}(?P<fence>`{3,}|~{3,}).*?^[ \t]{0,3}(?P=fence)[ \t]*(?:\n|$)"
)
_DISPLAY_DOLLAR_RE = re.compile(r"(?s)\$\$.*?\$\$")
_DISPLAY_BRACKET_RE = re.compile(r"(?s)\\\[.*?\\\]")
_SVG_BLOCK_RE = re.compile(r"(?is)<svg\b[^>]*>.*?</svg\s*>")
_SVG_SELF_CLOSING_RE = re.compile(r"(?is)<svg\b[^>]*/\s*>")
_NLAB_CATEGORY_METADATA_RE = re.compile(
    r"(?im)^[ \t]*category[ \t]*:[^\r\n]*(?:\r?\n|$)"
)
_MARKDOWN_TABLE_DELIMITER_RE = re.compile(
    r"^[ \t]*\|?[ \t]*:?-+:?[ \t]*(?:\|[ \t]*:?-+:?[ \t]*)+\|?[ \t]*$"
)
_STORAGE_KEY_MAX_CHARS = 1024
NLAB_SEARCH_OMISSION_POLICY_VERSION = "nlab-empty-after-svg-category-v1"


@dataclass(frozen=True, slots=True)
class _Unit:
    represented_section_keys: tuple[str, ...]
    kind: str
    title: str
    heading_path: tuple[str, ...]
    start_offset: int
    end_offset: int
    text: str
    protected: bool = False
    statement_proof_atom: bool = False
    diagnostics: tuple[str, ...] = ()
    synthetic_prefix: str = ""
    repeated_source_spans: tuple[tuple[int, int], ...] = ()
    display_span_separator: str = ""


@dataclass(frozen=True, slots=True)
class _MarkdownTable:
    start: int
    end: int
    header: str
    rows: tuple[tuple[int, int, str], ...]


def build_external_source_chunks(
    document: ParsedExternalSourceDocument,
    *,
    config: ExternalSourceChunkingConfig = ExternalSourceChunkingConfig(),
) -> tuple[ExternalSourceSearchChunk, ...]:
    """Build bounded passages while leaving authoritative article text intact."""

    if external_source_search_omission_policy(document) is not None:
        return ()

    units = _document_units(document)
    table_units = tuple(
        page
        for unit in units
        for page in _paginate_oversized_markdown_tables(unit, config.soft_max_chars)
    )
    planned_units = _plan_units(document, table_units, config)
    chunks: list[ExternalSourceSearchChunk] = []
    key_counts: dict[str, int] = {}
    for unit in planned_units:
        source_spans = (
            *unit.repeated_source_spans,
            (unit.start_offset, unit.end_offset),
        )
        represented_sections = tuple(
            section
            for section in document.sections
            if any(
                section.start_offset < right
                and left < section.end_offset
                and document.markdown[
                    max(left, section.start_offset) : min(right, section.end_offset)
                ].strip()
                for left, right in source_spans
            )
        )
        unit = replace(
            unit,
            represented_section_keys=tuple(
                section.key for section in represented_sections
            ),
        )
        canonical_text = document.markdown[unit.start_offset : unit.end_offset]
        model_text, display_markdown, displayed_occurrences = _project_displayed_text(
            document,
            unit,
        )
        projected_model_text = model_text
        model_text = _SVG_BLOCK_RE.sub("\n\n", projected_model_text)
        model_text = _SVG_SELF_CLOSING_RE.sub("\n\n", model_text)
        if not model_text.strip():
            continue
        base_key = "+".join(unit.represented_section_keys)
        count = key_counts.get(base_key, 0) + 1
        key_counts[base_key] = count
        if not display_markdown.strip():
            # Display-only projection changes must not transfer this model-visible
            # unit's stable ordinal to a later chunk sharing the same base key.
            continue
        diagnostics = tuple(
            dict.fromkeys(
                (
                    *unit.diagnostics,
                    *(
                        diagnostic
                        for section in represented_sections
                        for diagnostic in section.diagnostics
                    ),
                )
            )
        )
        if model_text != projected_model_text:
            diagnostics = (*diagnostics, "svg_omitted")
        references = tuple(
            dict.fromkeys(
                occurrence.target
                for occurrence in displayed_occurrences
                if occurrence.target is not None
            )
        )
        context = "\n".join(
            part
            for part in (
                document.title,
                *dict.fromkeys(
                    heading
                    for section in represented_sections
                    for heading in section.heading_path
                ),
                model_text,
                *(reference.title for reference in references),
            )
            if part
        )
        search_text = normalize_search_text(context)
        if not search_text:
            # A punctuation/math-only article title is possible. The fallback
            # remains deterministic lexical metadata rather than changing the
            # canonical passage.
            search_text = normalize_search_text(document.source_key) or "reference"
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
                canonical_text=canonical_text,
                model_text=model_text,
                display_markdown=display_markdown,
                search_text=search_text,
                start_offset=unit.start_offset,
                end_offset=unit.end_offset,
                references=references,
                is_oversized=oversized,
                diagnostics=diagnostics,
            )
        )
    return tuple(chunks)


def external_source_search_omission_policy(
    document: ParsedExternalSourceDocument,
) -> str | None:
    """Identify nLab pages containing no searchable text after known metadata."""

    if document.source != "nlab":
        return None
    remaining = _SVG_BLOCK_RE.sub("", document.markdown)
    remaining = _SVG_SELF_CLOSING_RE.sub("", remaining)
    remaining = _NLAB_CATEGORY_METADATA_RE.sub("", remaining)
    return NLAB_SEARCH_OMISSION_POLICY_VERSION if not remaining.strip() else None


def _project_displayed_text(
    document: ParsedExternalSourceDocument,
    unit: _Unit,
) -> tuple[str, str, tuple[ExternalSourceLinkOccurrence, ...]]:
    """Render every source span displayed by a derived chunk in display order."""

    model_parts = [unit.synthetic_prefix]
    display_parts: list[str] = []
    displayed_occurrences: list[ExternalSourceLinkOccurrence] = []
    for start_offset, end_offset in (
        *unit.repeated_source_spans,
        (unit.start_offset, unit.end_offset),
    ):
        occurrences = tuple(
            occurrence
            for occurrence in document.link_occurrences
            if start_offset <= occurrence.start_offset
            and occurrence.end_offset <= end_offset
        )
        fragment = document.markdown[start_offset:end_offset]
        model_parts.append(
            render_model_text(
                fragment,
                occurrences,
                source_start_offset=start_offset,
            )
        )
        display_parts.append(
            render_external_source_display_markdown(
                document.source,
                fragment,
                start_offset,
                occurrences,
            )
        )
        displayed_occurrences.extend(occurrences)
    return (
        "".join(model_parts),
        unit.synthetic_prefix + unit.display_span_separator.join(display_parts),
        tuple(displayed_occurrences),
    )


def _document_units(document: ParsedExternalSourceDocument) -> tuple[_Unit, ...]:
    if document.source not in {"nlab", "stacks"}:
        return tuple(
            unit
            for section in document.sections
            if (unit := _section_unit(section)) is not None
        )

    all_sections = tuple(document.sections)
    roots = [
        section
        for section in all_sections
        if not any(
            owner.start_offset <= section.start_offset
            and section.end_offset <= owner.end_offset
            and (
                (owner.start_offset, owner.end_offset)
                != (section.start_offset, section.end_offset)
                or _coextensive_root_priority(owner)
                < _coextensive_root_priority(section)
            )
            for owner in all_sections
            if owner is not section
        )
    ]
    units: list[_Unit] = []
    consumed: set[str] = set()
    for owner in roots:
        if owner.key in consumed:
            continue
        if grouped := _statement_atom_unit(owner, all_sections, document.markdown):
            units.append(grouped)
            consumed.update(grouped.represented_section_keys)
            continue
        descendants = tuple(
            candidate
            for candidate in all_sections
            if candidate is not owner
            and owner.start_offset <= candidate.start_offset
            and candidate.end_offset <= owner.end_offset
            and (owner.start_offset, owner.end_offset)
            != (candidate.start_offset, candidate.end_offset)
        )
        if descendants:
            partitioned = _partition_section(
                owner,
                descendants,
                document.markdown,
                represented_sections=all_sections,
            )
            units.extend(partitioned)
            consumed.update(
                key for unit in partitioned for key in unit.represented_section_keys
            )
            continue
        unit = _section_unit(owner)
        if unit is not None:
            units.append(unit)
            consumed.add(owner.key)
    return tuple(sorted(units, key=lambda unit: (unit.start_offset, unit.end_offset)))


def _coextensive_root_priority(
    section: ExternalSourceSection,
) -> tuple[bool, int, str]:
    """Prefer one semantic fact when structural and semantic spans coincide."""

    return (
        section.kind in {"lead", "section", "passage"},
        section.ordinal,
        section.key,
    )


def _partition_section(
    owner: ExternalSourceSection,
    descendants: tuple[ExternalSourceSection, ...],
    projection: str,
    *,
    represented_sections: tuple[ExternalSourceSection, ...],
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
        if child.end_offset <= cursor:
            # A preceding linked statement-proof group already consumed this
            # structural child as part of its exact source span.
            continue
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
        if grouped := _statement_atom_unit(child, represented_sections, projection):
            units.append(grouped)
            cursor = max(cursor, grouped.end_offset)
            continue
        nested = tuple(
            candidate
            for candidate in descendants
            if candidate is not child
            and child.start_offset <= candidate.start_offset
            and candidate.end_offset <= child.end_offset
        )
        units.extend(
            _partition_section(
                child,
                nested,
                projection,
                represented_sections=represented_sections,
            )
        )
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


def _statement_atom_unit(
    section: ExternalSourceSection,
    descendants: tuple[ExternalSourceSection, ...],
    projection: str,
) -> _Unit | None:
    """Keep one parser-owned statement and all explicitly linked proofs atomic."""

    if section.kind not in {"statement", "tagged_statement"}:
        return None
    linked_keys = set(section.linked_section_keys)
    proofs = tuple(
        candidate
        for candidate in descendants
        if candidate.kind == "proof" and candidate.key in linked_keys
    )
    end_offset = max((section.end_offset, *(proof.end_offset for proof in proofs)))
    represented = tuple(
        candidate.key
        for candidate in sorted(
            descendants,
            key=lambda candidate: (
                candidate.start_offset,
                candidate.end_offset,
                candidate.ordinal,
            ),
        )
        if section.start_offset <= candidate.start_offset
        and candidate.end_offset <= end_offset
        and candidate.end_offset > candidate.start_offset
    )
    return _Unit(
        represented_section_keys=tuple(dict.fromkeys(represented)),
        kind=section.kind,
        title=section.title,
        heading_path=section.heading_path,
        start_offset=section.start_offset,
        end_offset=end_offset,
        text=projection[section.start_offset : end_offset],
        protected=True,
        statement_proof_atom=True,
        diagnostics=tuple(
            dict.fromkeys(
                diagnostic
                for candidate in (section, *proofs)
                for diagnostic in candidate.diagnostics
            )
        ),
    )


def _section_unit(section: ExternalSourceSection) -> _Unit | None:
    if not section.content.strip():
        return None
    protected = section.kind in {
        "tagged_statement",
        "statement",
        "proof",
        "tagged_equation",
        "tagged_item",
    } or bool(_PROTECTED_TITLE_RE.match(section.title))
    return _Unit(
        represented_section_keys=(section.key,),
        kind=section.kind,
        title=section.title,
        heading_path=section.heading_path,
        start_offset=section.start_offset,
        end_offset=section.end_offset,
        text=section.content,
        protected=protected,
        diagnostics=section.diagnostics,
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
        start_offset=start,
        end_offset=end,
        text=content,
    )


def _paginate_oversized_markdown_tables(
    unit: _Unit, soft_max_chars: int
) -> tuple[_Unit, ...]:
    """Page large Markdown tables by whole rows with repeated column headers."""

    if unit.protected:
        return (unit,)
    tables = tuple(
        table
        for table in _markdown_tables(unit.text)
        if table.end - table.start > soft_max_chars
    )
    if not tables:
        return (unit,)

    paginated: list[_Unit] = []
    cursor = 0
    for table in tables:
        if cursor < table.start and unit.text[cursor : table.start].strip():
            paginated.append(_slice_unit(unit, cursor, table.start))
        paginated.extend(_paginate_markdown_table(unit, table, soft_max_chars))
        cursor = table.end
    if cursor < len(unit.text) and unit.text[cursor:].strip():
        paginated.append(_slice_unit(unit, cursor, len(unit.text)))
    return tuple(paginated)


def _markdown_tables(text: str) -> tuple[_MarkdownTable, ...]:
    lines = text.splitlines(keepends=True)
    starts: list[int] = []
    offset = 0
    for line in lines:
        starts.append(offset)
        offset += len(line)

    tables: list[_MarkdownTable] = []
    index = 0
    while index + 2 < len(lines):
        header = lines[index]
        delimiter = lines[index + 1]
        delimiter_text = delimiter.rstrip("\r\n")
        minimum_pipes = delimiter_text.count("|")
        if (
            "|" not in header
            or minimum_pipes == 0
            or not _MARKDOWN_TABLE_DELIMITER_RE.fullmatch(delimiter_text)
        ):
            index += 1
            continue

        row_index = index + 2
        rows: list[tuple[int, int, str]] = []
        while row_index < len(lines):
            row = lines[row_index]
            if row.count("|") < minimum_pipes:
                break
            row_start = starts[row_index]
            rows.append((row_start, row_start + len(row), row))
            row_index += 1
        if not rows:
            index += 1
            continue

        table_start = starts[index]
        tables.append(
            _MarkdownTable(
                start=table_start,
                end=rows[-1][1],
                header=text[table_start : rows[0][0]],
                rows=tuple(rows),
            )
        )
        index = row_index
    return tuple(tables)


def _paginate_markdown_table(
    unit: _Unit, table: _MarkdownTable, soft_max_chars: int
) -> tuple[_Unit, ...]:
    total_rows = len(table.rows)
    pages: list[_Unit] = []
    first = 0
    while first < total_rows:
        last = first
        synthetic_prefix, page_text = _render_table_page(table, first, last + 1)
        while last + 1 < total_rows:
            candidate_prefix, candidate = _render_table_page(table, first, last + 2)
            if len(candidate) > soft_max_chars:
                break
            synthetic_prefix = candidate_prefix
            page_text = candidate
            last += 1

        row_start = table.rows[first][0]
        row_end = table.rows[last][1]
        diagnostics = (*unit.diagnostics, "table_paginated")
        if len(page_text) > soft_max_chars:
            diagnostics = (*diagnostics, "oversized_table_row")
        pages.append(
            replace(
                unit,
                kind="table",
                start_offset=unit.start_offset + row_start,
                end_offset=unit.start_offset + row_end,
                text=page_text,
                protected=True,
                diagnostics=diagnostics,
                synthetic_prefix=synthetic_prefix,
                repeated_source_spans=(
                    (
                        unit.start_offset + table.start,
                        unit.start_offset + table.rows[0][0],
                    ),
                ),
                display_span_separator="\n",
            )
        )
        first = last + 1
    return tuple(pages)


def _render_table_page(table: _MarkdownTable, first: int, end: int) -> tuple[str, str]:
    marker = f"Table rows {first + 1}-{end} of {len(table.rows)}.\n"
    return marker, marker + table.header + "".join(
        row[2] for row in table.rows[first:end]
    )


def _slice_unit(unit: _Unit, start: int, end: int) -> _Unit:
    return replace(
        unit,
        start_offset=unit.start_offset + start,
        end_offset=unit.start_offset + end,
        text=unit.text[start:end],
    )


def _protected_spans(text: str) -> tuple[tuple[int, int], ...]:
    spans = [
        (match.start(), match.end())
        for pattern in (
            _FENCED_BLOCK_RE,
            _DISPLAY_DOLLAR_RE,
            _DISPLAY_BRACKET_RE,
            _SVG_BLOCK_RE,
            _SVG_SELF_CLOSING_RE,
        )
        for match in pattern.finditer(text)
    ]
    spans.extend(
        (environment.start, environment.end)
        for environment in scan_latex_environment_spans(text)
        if environment.base_name != "document"
    )
    spans.extend(
        (start, len(text)) for start in unmatched_latex_environment_starts(text)
    )
    return tuple(sorted(spans))


def _oversized_unstructured_diagnostic(text: str) -> str:
    if unmatched_latex_environment_starts(text):
        return "oversized_unmatched_environment"
    if scan_latex_environment_spans(text):
        return "oversized_conservatively_protected_environment"
    if any(
        pattern.search(text) is not None
        for pattern in (_FENCED_BLOCK_RE, _DISPLAY_DOLLAR_RE, _DISPLAY_BRACKET_RE)
    ):
        return "oversized_conservatively_protected_environment"
    return "oversized_prose_no_admitted_boundary"


def _plan_units(
    document: ParsedExternalSourceDocument,
    units: tuple[_Unit, ...],
    config: ExternalSourceChunkingConfig,
) -> tuple[_Unit, ...]:
    """Plan canonical spans before projection; tables and omitted source fence runs."""

    planned: list[_Unit] = []
    run: list[_Unit] = []
    for unit in units:
        if run and (
            unit.kind == "table"
            or document.markdown[run[-1].end_offset : unit.start_offset].strip()
        ):
            planned.extend(_plan_run(document, run, config))
            run = []
        if unit.kind == "table":
            planned.append(unit)
        else:
            run.append(unit)
    if run:
        planned.extend(_plan_run(document, run, config))
    if planned:
        last = planned[-1]
        suffix = document.markdown[last.end_offset :]
        # Planning trims boundary whitespace for retrieval. The final passage
        # also owns the terminal bytes of the canonical source document.
        if suffix and not suffix.strip():
            planned[-1] = replace(
                last,
                end_offset=len(document.markdown),
                text=last.text + suffix,
            )
    return tuple(planned)


def _plan_run(
    document: ParsedExternalSourceDocument,
    units: list[_Unit],
    config: ExternalSourceChunkingConfig,
) -> list[_Unit]:
    start, end = units[0].start_offset, units[-1].end_offset
    text = document.markdown[start:end]
    protected = [
        ProtectedSpan(left, right, "source_syntax")
        for left, right in _protected_spans(text)
    ]
    if document.source == "nlab":
        protected.extend(
            ProtectedSpan(left, right, "nlab_wrapper")
            for left, right in nlab_directive_spans(text).items()
        )
    protected.extend(
        ProtectedSpan(unit.start_offset - start, unit.end_offset - start, "semantic")
        for unit in units
        if unit.protected
    )
    # Occurrences are projected only by their complete owning span.
    protected.extend(
        ProtectedSpan(link.start_offset - start, link.end_offset - start, "link")
        for link in document.link_occurrences
        if start <= link.start_offset and link.end_offset <= end
    )
    boundaries = {unit.start_offset - start for unit in units}
    boundaries.update(unit.end_offset - start for unit in units)
    for pattern in (_BLANK_BOUNDARY_RE, _LIST_BOUNDARY_RE):
        boundaries.update(
            match.end() if pattern is _BLANK_BOUNDARY_RE else match.start()
            for match in pattern.finditer(text)
        )
    headings = sorted(
        {
            section.start_offset - start
            for section in document.sections
            if start <= section.start_offset < end and section.kind == "section"
        }
    )
    spans = plan_chunk_spans(
        text,
        max_chars=config.soft_max_chars,
        min_chunk_chars=config.soft_min_chars,
        boundary_positions={"heading": headings, "paragraph": sorted(boundaries)},
        protected_spans=protected,
        boundary_priority=("heading", "paragraph"),
    )
    result: list[_Unit] = []
    for span in spans:
        left, right = start + span.start, start + span.end
        represented_units = [
            unit
            for unit in units
            if unit.start_offset < right
            and left < unit.end_offset
            and document.markdown[
                max(left, unit.start_offset) : min(right, unit.end_offset)
            ].strip()
        ]
        first = represented_units[0]
        heading_path = first.heading_path
        for unit in represented_units[1:]:
            common = 0
            for a, b in zip(heading_path, unit.heading_path):
                if a != b:
                    break
                common += 1
            heading_path = heading_path[:common]
        diagnostics = [d for unit in represented_units for d in unit.diagnostics]
        if right - left > config.soft_max_chars:
            for unit in represented_units:
                if unit.protected and len(unit.text.strip()) > config.soft_max_chars:
                    diagnostics.append(
                        "oversized_statement_proof_atom"
                        if unit.statement_proof_atom
                        and not _SEMANTIC_SECTION_TITLE_RE.match(unit.title)
                        else "oversized_semantic_section"
                    )
            if not any(d.startswith("oversized_") for d in diagnostics):
                diagnostics.append(
                    _oversized_unstructured_diagnostic(text[span.start : span.end])
                )
        result.append(
            replace(
                first,
                kind=first.kind if len(represented_units) == 1 else "passage",
                heading_path=heading_path,
                start_offset=left,
                end_offset=right,
                text=document.markdown[left:right],
                diagnostics=tuple(dict.fromkeys(diagnostics)),
            )
        )
    return result


__all__ = ["build_external_source_chunks"]
