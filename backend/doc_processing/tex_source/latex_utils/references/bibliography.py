r"""Build bibliography candidates from TeX, BBL, and BibTeX sources.

The mapping view retains first-source precedence for research callers while
``candidates_by_key`` preserves every concrete occurrence for typed resolution.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from doc_processing.latex_utils.references.commands import BIBITEM_RE
from ...latex_parser.reference_object_facts import ParsedReferenceObjectFact

BIB_ENTRY_HEADER_RE = re.compile(
    r"@(?P<entry_type>[A-Za-z][A-Za-z0-9_-]*)\s*(?P<opener>[{(])"
)
BIBLIOGRAPHY_CMD_RE = re.compile(r"\\bibliography\{([^}]*)\}", re.IGNORECASE)
ADDBIBRESOURCE_CMD_RE = re.compile(
    r"\\addbibresource(?:\[[^\]]*\])?\{([^}]*)\}", re.IGNORECASE
)
BBL_ENTRY_RE = re.compile(r"\\entry\{([^}]*)\}", re.IGNORECASE)

# A future hostile-source profile must confine bibliography resources strictly
# to the admitted source graph. The current broader fallback is only for trusted
# canonical arXiv trees and must not be presented as an isolation boundary.


@dataclass(frozen=True, slots=True)
class _BibliographyEntry:
    key: str
    raw_tex: str
    source_file_rel: str
    source_kind: Literal["inline", "bbl", "bib"]
    char_span: tuple[int, int] | None = None
    line_span: tuple[int, int] | None = None
    # Admitted TeX paths supply a bounded compilation/resource relation. An
    # inline entry belongs to its TeX unit, a same-stem BBL is compiled output
    # for that unit, and an explicitly named BIB is a resource of that unit.
    compilation_units: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class BibliographyRegistry(Mapping[str, ParsedReferenceObjectFact]):
    """Typed first-precedence view plus every concrete source occurrence."""

    first_by_key: Mapping[str, ParsedReferenceObjectFact]
    candidates_by_key: Mapping[str, tuple[ParsedReferenceObjectFact, ...]]
    source_texts: Mapping[str, str]

    def __getitem__(self, key: str) -> ParsedReferenceObjectFact:
        return self.first_by_key[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.first_by_key)

    def __len__(self) -> int:
        return len(self.first_by_key)

    def compatible_source_key(self, key: str) -> str | None:
        """Return the one source key compatible with existing citation policy."""
        if key in self.first_by_key:
            return key
        matches = [
            source_key
            for source_key in self.first_by_key
            if source_key.casefold() == key.casefold()
        ]
        return matches[0] if len(matches) == 1 else None


def _line_span(text: str, start: int, end: int) -> tuple[int, int]:
    return text.count("\n", 0, start) + 1, text.count("\n", 0, end) + 1


def _parse_bibitems_from_text(
    text: str,
    source_file_rel: str,
    *,
    source_kind: Literal["inline", "bbl"],
    compilation_units: frozenset[str] = frozenset(),
) -> list[_BibliographyEntry]:
    items: list[_BibliographyEntry] = []
    matches = list(BIBITEM_RE.finditer(text))
    for idx, match in enumerate(matches):
        key = match.group(1).strip()
        if not key:
            continue
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        raw_entry = text[start:end]
        leading = len(raw_entry) - len(raw_entry.lstrip())
        trailing = len(raw_entry) - len(raw_entry.rstrip())
        char_start = start + leading
        char_end = end - trailing
        entry_text = text[char_start:char_end]
        items.append(
            _BibliographyEntry(
                key=key,
                raw_tex=entry_text,
                source_file_rel=source_file_rel,
                source_kind=source_kind,
                char_span=(char_start, char_end),
                line_span=_line_span(text, char_start, char_end),
                compilation_units=compilation_units,
            )
        )
    return items


def _parse_biblatex_entries_from_text(
    text: str,
    source_file_rel: str,
    *,
    compilation_units: frozenset[str] = frozenset(),
) -> list[_BibliographyEntry]:
    items: list[_BibliographyEntry] = []
    for match in BBL_ENTRY_RE.finditer(text):
        key = match.group(1).strip()
        if not key:
            continue
        items.append(
            _BibliographyEntry(
                key=key,
                raw_tex=match.group(0),
                source_file_rel=source_file_rel,
                source_kind="bbl",
                char_span=(match.start(), match.end()),
                line_span=_line_span(text, match.start(), match.end()),
                compilation_units=compilation_units,
            )
        )
    return items


def _citation_marker_for_key(
    key: str, aux_bib_key_to_marker: dict[str, str]
) -> str | None:
    """Resolve AUX citation markers, allowing one unambiguous case-only match."""
    direct = aux_bib_key_to_marker.get(key)
    if direct:
        return direct

    needle = key.casefold()
    candidates = [
        marker
        for raw_key, marker in aux_bib_key_to_marker.items()
        if raw_key.casefold() == needle
    ]
    if len(candidates) == 1:
        return candidates[0]
    return None


def _entry_semantic_id(item: _BibliographyEntry) -> str:
    if item.char_span is None:
        raise ValueError("concrete bibliography entries require source coordinates")
    start, end = item.char_span
    return f"bibliography:{item.source_file_rel}:{item.key}:{start}:{end}"


def _build_registry_facts(
    entries: list[_BibliographyEntry],
    aux_bib_key_to_marker: dict[str, str],
) -> tuple[
    dict[str, ParsedReferenceObjectFact],
    dict[str, tuple[ParsedReferenceObjectFact, ...]],
]:
    """Group equal keys only across a bounded, explicit compatibility edge.

    A BBL must bridge compatibility: it may connect to its same-unit inline
    declaration and to BIB resources explicitly referenced by that unit. Thus
    an inline declaration and a referenced BIB alone never imply compatibility.
    """

    entries_by_key: dict[str, list[_BibliographyEntry]] = defaultdict(list)
    for item in entries:
        entries_by_key[item.key].append(item)

    first_by_key: dict[str, ParsedReferenceObjectFact] = {}
    candidates_by_key: dict[str, tuple[ParsedReferenceObjectFact, ...]] = {}
    for key, key_entries in entries_by_key.items():
        parents = list(range(len(key_entries)))

        def find(index: int) -> int:
            while parents[index] != index:
                parents[index] = parents[parents[index]]
                index = parents[index]
            return index

        def union(left: int, right: int) -> None:
            left_root = find(left)
            right_root = find(right)
            if left_root != right_root:
                parents[right_root] = left_root

        for left_index, left in enumerate(key_entries):
            for right_index in range(left_index + 1, len(key_entries)):
                right = key_entries[right_index]
                if left.source_kind == right.source_kind:
                    continue
                compilation_edge = "bbl" in {
                    left.source_kind,
                    right.source_kind,
                } and bool(left.compilation_units & right.compilation_units)
                if compilation_edge:
                    union(left_index, right_index)

        components: dict[int, list[int]] = defaultdict(list)
        for index in range(len(key_entries)):
            components[find(index)].append(index)
        resolution_ids: dict[int, str] = {}
        for component in components.values():
            if len(component) == 1:
                resolution_id = _entry_semantic_id(key_entries[component[0]])
            elif len(components) == 1:
                resolution_id = f"bibliography-key:{key}"
            else:
                anchor = min(
                    _entry_semantic_id(key_entries[index]) for index in component
                )
                resolution_id = f"bibliography-compatible:{key}:{anchor}"
            for index in component:
                resolution_ids[index] = resolution_id

        facts: list[ParsedReferenceObjectFact] = []
        for index, item in enumerate(key_entries):
            semantic_id = _entry_semantic_id(item)
            fact = ParsedReferenceObjectFact(
                target_kind="bibliography",
                semantic_id=semantic_id,
                source_file_rel=item.source_file_rel,
                raw_tex=item.raw_tex,
                char_span=item.char_span,
                line_span=item.line_span,
                bibliography_key=item.key,
                citation_marker=_citation_marker_for_key(
                    item.key, aux_bib_key_to_marker
                ),
                bibliography_resolution_id=resolution_ids[index],
            )
            facts.append(fact)
        candidates_by_key[key] = tuple(facts)
        first_by_key[key] = facts[0]
    return first_by_key, candidates_by_key


def _extract_referenced_bib_paths(
    source_dir: Path, tex_contents: dict[str, str]
) -> tuple[list[Path], dict[Path, frozenset[str]]]:
    candidates: list[Path] = []
    seen: set[Path] = set()
    source_files_by_path: dict[Path, set[str]] = defaultdict(set)

    def add_candidate(raw_path: str, *, source_file_rel: str) -> None:
        token = raw_path.strip().strip("{}").strip()
        if not token or "\\" in token:
            return

        source_parent = source_dir / Path(source_file_rel).parent
        normalized = token
        if not normalized.lower().endswith(".bib"):
            normalized = f"{normalized}.bib"

        lookup_candidates = [source_parent / normalized]
        if source_parent != source_dir:
            lookup_candidates.append(source_dir / normalized)

        for path in lookup_candidates:
            if path.exists() and path.is_file():
                resolved = path.resolve()
                source_files_by_path[resolved].add(source_file_rel)
                if resolved not in seen:
                    seen.add(resolved)
                    candidates.append(path)
                break

    for source_file_rel, content in tex_contents.items():
        command_matches = [
            *(
                (match.start(), "bibliography", match)
                for match in BIBLIOGRAPHY_CMD_RE.finditer(content)
            ),
            *(
                (match.start(), "addbibresource", match)
                for match in ADDBIBRESOURCE_CMD_RE.finditer(content)
            ),
        ]
        for _, command, match in sorted(command_matches, key=lambda item: item[0]):
            tokens = (
                match.group(1).split(",")
                if command == "bibliography"
                else (match.group(1),)
            )
            for token in tokens:
                add_candidate(token, source_file_rel=source_file_rel)

    return candidates, {
        path: frozenset(source_files)
        for path, source_files in source_files_by_path.items()
    }


def _iter_fallback_bib_files(
    source_dir: Path, tex_contents: dict[str, str]
) -> list[tuple[Path, frozenset[str]]]:
    """Prefer explicitly referenced ``.bib`` files, then scan extras."""
    explicit, source_files_by_path = _extract_referenced_bib_paths(
        source_dir, tex_contents
    )
    all_bib = sorted(
        source_dir.rglob("*.bib"),
        key=lambda path: path.relative_to(source_dir).as_posix(),
    )
    if not explicit:
        return [(path, frozenset()) for path in all_bib]

    seen = {path.resolve() for path in explicit}
    extras = [path for path in all_bib if path.resolve() not in seen]
    return [
        *(
            (path, source_files_by_path.get(path.resolve(), frozenset()))
            for path in explicit
        ),
        *((path, frozenset()) for path in extras),
    ]


def _parse_bib_entries_from_text(
    text: str,
    source_file_rel: str,
    *,
    compilation_units: frozenset[str] = frozenset(),
) -> list[_BibliographyEntry]:
    """Scan complete BibTeX entries without interpreting their field values."""

    entries: list[_BibliographyEntry] = []
    cursor = 0
    ignored_entry_types = {"comment", "preamble", "string"}
    while (header := BIB_ENTRY_HEADER_RE.search(text, cursor)) is not None:
        opener = header.group("opener")
        stack = [opener]
        quoted = False
        escaped = False
        key_end: int | None = None
        entry_end: int | None = None

        position = header.end()
        while position < len(text):
            char = text[position]
            if escaped:
                escaped = False
                position += 1
                continue
            if char == "\\":
                escaped = True
                position += 1
                continue
            if char == '"' and len(stack) == 1:
                quoted = not quoted
                position += 1
                continue
            if quoted:
                position += 1
                continue
            if len(stack) == 1 and char == "," and key_end is None:
                key_end = position
                position += 1
                continue
            if char == "{":
                stack.append(char)
            elif char == "(" and opener == "(" and stack[-1] != "{":
                stack.append(char)
            elif char in "})":
                expected = "}" if stack[-1] == "{" else ")"
                if char == expected:
                    stack.pop()
                    if not stack:
                        entry_end = position + 1
                        break
            position += 1

        # Once an entry opener is seen, a missing matching delimiter makes the
        # remainder structurally uncertain. Abstain instead of splitting at a
        # later @ which could be field content.
        if entry_end is None:
            break

        entry_type = header.group("entry_type").casefold()
        if key_end is not None and entry_type not in ignored_entry_types:
            key = text[header.end() : key_end].strip()
            if key and not any(char.isspace() for char in key):
                entries.append(
                    _BibliographyEntry(
                        key=key,
                        raw_tex=text[header.start() : entry_end],
                        source_file_rel=source_file_rel,
                        source_kind="bib",
                        char_span=(header.start(), entry_end),
                        line_span=_line_span(text, header.start(), entry_end),
                        compilation_units=compilation_units,
                    )
                )
        cursor = entry_end
    return entries


def extract_bibliography_registry(
    source_dir: Path,
    tex_contents: dict[str, str],
    aux_bib_key_to_marker: dict[str, str],
) -> BibliographyRegistry:
    """Return first-precedence records plus all concrete key occurrences."""
    entries: list[_BibliographyEntry] = []
    bibliography_source_texts: dict[str, str] = {}

    for source_file_rel, content in tex_contents.items():
        for item in _parse_bibitems_from_text(
            content,
            source_file_rel,
            source_kind="inline",
            compilation_units=frozenset({source_file_rel}),
        ):
            entries.append(item)

    bbl_files = sorted(
        source_dir.rglob("*.bbl"),
        key=lambda path: path.relative_to(source_dir).as_posix(),
    )
    for bbl_file in bbl_files:
        try:
            text = bbl_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        try:
            source_file_rel = bbl_file.relative_to(source_dir).as_posix()
        except ValueError:
            source_file_rel = bbl_file.name
        bibliography_source_texts[source_file_rel] = text
        matching_tex = str(Path(source_file_rel).with_suffix(".tex").as_posix())
        compilation_units = (
            frozenset({matching_tex}) if matching_tex in tex_contents else frozenset()
        )

        for item in _parse_bibitems_from_text(
            text,
            source_file_rel,
            source_kind="bbl",
            compilation_units=compilation_units,
        ):
            entries.append(item)
        for item in _parse_biblatex_entries_from_text(
            text, source_file_rel, compilation_units=compilation_units
        ):
            entries.append(item)

    for bib_file, referring_tex_files in _iter_fallback_bib_files(
        source_dir, tex_contents
    ):
        try:
            text = bib_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        try:
            source_file_rel = bib_file.relative_to(source_dir).as_posix()
        except ValueError:
            source_file_rel = bib_file.name
        bibliography_source_texts[source_file_rel] = text
        entries.extend(
            _parse_bib_entries_from_text(
                text,
                source_file_rel,
                compilation_units=referring_tex_files,
            )
        )

    first_by_key, candidates_by_key = _build_registry_facts(
        entries, aux_bib_key_to_marker
    )

    return BibliographyRegistry(
        first_by_key=first_by_key,
        candidates_by_key=candidates_by_key,
        source_texts=bibliography_source_texts,
    )
