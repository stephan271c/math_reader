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
from doc_processing.latex_utils.syntax.text import mask_latex_comments
from ...contracts import SourceGraph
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
    # This is present only when the selected root graph proves that the
    # occurrence belongs to its compilation. Concrete source identity remains
    # coordinate-derived regardless of this compatibility evidence.
    compilation_id: str | None = None


@dataclass(frozen=True, slots=True)
class _CanonicalBibliographyPath:
    """One contained source-tree identity and its resolved filesystem path."""

    source_file_rel: str
    filesystem_path: Path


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
    compilation_id: str | None = None,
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
                compilation_id=compilation_id,
            )
        )
    return items


def _parse_biblatex_entries_from_text(
    text: str,
    source_file_rel: str,
    *,
    compilation_id: str | None = None,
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
                compilation_id=compilation_id,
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
    """Group only unique, graph-proven representations of one compiled key."""

    entries_by_key: dict[str, list[_BibliographyEntry]] = defaultdict(list)
    for item in entries:
        entries_by_key[item.key].append(item)

    first_by_key: dict[str, ParsedReferenceObjectFact] = {}
    candidates_by_key: dict[str, tuple[ParsedReferenceObjectFact, ...]] = {}
    for key, key_entries in entries_by_key.items():
        resolution_ids = {
            index: _entry_semantic_id(item) for index, item in enumerate(key_entries)
        }
        compiled_by_id: dict[str, list[int]] = defaultdict(list)
        for index, item in enumerate(key_entries):
            if item.compilation_id is not None:
                compiled_by_id[item.compilation_id].append(index)

        for compilation_indices in compiled_by_id.values():
            indices_by_kind: dict[str, list[int]] = defaultdict(list)
            for index in compilation_indices:
                indices_by_kind[key_entries[index].source_kind].append(index)

            # A compiled occurrence is the bounded bridge between source
            # representations. Any duplicate participating layer makes the
            # correspondence uncertain, so every occurrence stays distinct.
            if len(indices_by_kind.get("bbl", [])) != 1 or any(
                len(indices) > 1 for indices in indices_by_kind.values()
            ):
                continue
            compatible = [
                index
                for kind in ("inline", "bbl", "bib")
                for index in indices_by_kind.get(kind, [])
            ]
            if len(compatible) < 2:
                continue
            if len(compatible) == len(key_entries):
                resolution_id = f"bibliography-key:{key}"
            else:
                anchor = min(
                    _entry_semantic_id(key_entries[index]) for index in compatible
                )
                resolution_id = f"bibliography-compatible:{key}:{anchor}"
            for index in compatible:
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


def _canonical_bibliography_path(
    source_root: Path,
    candidate: Path,
) -> _CanonicalBibliographyPath | None:
    resolved_root = source_root.resolve()
    try:
        resolved = candidate.resolve()
    except OSError:
        return None
    if not resolved.is_relative_to(resolved_root) or not resolved.is_file():
        return None
    return _CanonicalBibliographyPath(
        source_file_rel=resolved.relative_to(resolved_root).as_posix(),
        filesystem_path=resolved,
    )


def _extract_referenced_bib_paths(
    source_dir: Path,
    tex_contents: dict[str, str],
    *,
    source_graph: SourceGraph | None,
) -> tuple[list[_CanonicalBibliographyPath], set[Path]]:
    candidates: list[_CanonicalBibliographyPath] = []
    seen: set[Path] = set()
    compilation_resources: set[Path] = set()
    reachable = set(source_graph.reachable_files) if source_graph is not None else set()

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
            canonical = _canonical_bibliography_path(source_dir, path)
            if canonical is None:
                continue
            resolved = canonical.filesystem_path
            if source_graph is not None and source_file_rel in reachable:
                compilation_resources.add(resolved)
            if resolved not in seen:
                seen.add(resolved)
                candidates.append(canonical)
            break

    admitted_tex_contents = (
        (
            (source_file_rel, tex_contents[source_file_rel])
            for source_file_rel in source_graph.reachable_files
            if source_file_rel in tex_contents
        )
        if source_graph is not None
        else tex_contents.items()
    )
    for source_file_rel, content in admitted_tex_contents:
        active_content = mask_latex_comments(content)
        command_matches = [
            *(
                (match.start(), "bibliography", match)
                for match in BIBLIOGRAPHY_CMD_RE.finditer(active_content)
            ),
            *(
                (match.start(), "addbibresource", match)
                for match in ADDBIBRESOURCE_CMD_RE.finditer(active_content)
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

    return candidates, compilation_resources


def _iter_fallback_bib_files(
    source_dir: Path,
    tex_contents: dict[str, str],
    *,
    source_graph: SourceGraph | None,
) -> list[tuple[_CanonicalBibliographyPath, bool]]:
    """Prefer explicitly referenced ``.bib`` files, then scan extras."""
    explicit, compilation_resources = _extract_referenced_bib_paths(
        source_dir, tex_contents, source_graph=source_graph
    )
    all_bib_by_identity: dict[str, _CanonicalBibliographyPath] = {}
    for path in source_dir.rglob("*.bib"):
        canonical = _canonical_bibliography_path(source_dir, path)
        if canonical is not None:
            all_bib_by_identity.setdefault(canonical.source_file_rel, canonical)
    all_bib = [
        all_bib_by_identity[relative] for relative in sorted(all_bib_by_identity)
    ]
    if not explicit:
        return [(path, False) for path in all_bib]

    seen = {path.filesystem_path for path in explicit}
    extras = [path for path in all_bib if path.filesystem_path not in seen]
    return [
        *((path, path.filesystem_path in compilation_resources) for path in explicit),
        *((path, False) for path in extras),
    ]


def _parse_bib_entries_from_text(
    text: str,
    source_file_rel: str,
    *,
    compilation_id: str | None = None,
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
                        compilation_id=compilation_id,
                    )
                )
        cursor = entry_end
    return entries


def extract_bibliography_registry(
    source_dir: Path,
    tex_contents: dict[str, str],
    aux_bib_key_to_marker: dict[str, str],
    *,
    source_graph: SourceGraph | None = None,
) -> BibliographyRegistry:
    """Return first-precedence records plus all concrete key occurrences."""
    entries: list[_BibliographyEntry] = []
    bibliography_source_texts: dict[str, str] = {}

    reachable = set(source_graph.reachable_files) if source_graph is not None else set()
    compilation_id = (
        f"tex-compilation:{source_graph.source_tree_hash}:{source_graph.selected_root}"
        if source_graph is not None
        else None
    )

    for source_file_rel, content in tex_contents.items():
        for item in _parse_bibitems_from_text(
            content,
            source_file_rel,
            source_kind="inline",
            compilation_id=(compilation_id if source_file_rel in reachable else None),
        ):
            entries.append(item)

    selected_bbl = (
        Path(source_graph.selected_root).with_suffix(".bbl").as_posix()
        if source_graph is not None
        else None
    )
    bbl_files_by_identity: dict[str, tuple[_CanonicalBibliographyPath, bool]] = {}
    for path in source_dir.rglob("*.bbl"):
        canonical = _canonical_bibliography_path(source_dir, path)
        if canonical is None:
            continue
        try:
            lexical_relative = path.relative_to(source_dir).as_posix()
        except ValueError:
            lexical_relative = None
        selected_compilation_alias = lexical_relative == selected_bbl
        existing = bbl_files_by_identity.get(canonical.source_file_rel)
        bbl_files_by_identity[canonical.source_file_rel] = (
            canonical,
            selected_compilation_alias or (existing is not None and existing[1]),
        )
    bbl_files = [
        bbl_files_by_identity[relative] for relative in sorted(bbl_files_by_identity)
    ]
    for bbl_file, belongs_to_selected_compilation in bbl_files:
        try:
            text = bbl_file.filesystem_path.read_text(
                encoding="utf-8", errors="replace"
            )
        except OSError:
            continue

        source_file_rel = bbl_file.source_file_rel
        bibliography_source_texts[source_file_rel] = text
        bbl_compilation_id = compilation_id if belongs_to_selected_compilation else None

        for item in _parse_bibitems_from_text(
            text,
            source_file_rel,
            source_kind="bbl",
            compilation_id=bbl_compilation_id,
        ):
            entries.append(item)
        for item in _parse_biblatex_entries_from_text(
            text, source_file_rel, compilation_id=bbl_compilation_id
        ):
            entries.append(item)

    for bib_file, belongs_to_compilation in _iter_fallback_bib_files(
        source_dir, tex_contents, source_graph=source_graph
    ):
        try:
            text = bib_file.filesystem_path.read_text(
                encoding="utf-8", errors="replace"
            )
        except OSError:
            continue

        source_file_rel = bib_file.source_file_rel
        bibliography_source_texts[source_file_rel] = text
        entries.extend(
            _parse_bib_entries_from_text(
                text,
                source_file_rel,
                compilation_id=(compilation_id if belongs_to_compilation else None),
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
