r"""Build bibliography candidates from TeX, BBL, and BibTeX sources.

The mapping view retains first-source precedence for research callers while
``candidates_by_key`` preserves every concrete occurrence for typed resolution.
"""

from __future__ import annotations

from bisect import bisect_right
import re
import stat
from collections import defaultdict, deque
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from enum import Enum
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


class _BibliographyPathRejection(str, Enum):
    MISSING = "missing"
    UNSAFE = "unsafe"


type _BibliographyPathAdmission = (
    _CanonicalBibliographyPath | _BibliographyPathRejection
)


def _explicit_path_leaves_source_root(source_root: Path, candidate: Path) -> bool:
    """Reject an explicit lookup as soon as any resolved component escapes."""

    resolved_root = source_root.resolve()
    lexical_root = (
        source_root if source_root.is_absolute() else Path.cwd() / source_root
    )
    lexical_candidate = candidate if candidate.is_absolute() else Path.cwd() / candidate
    try:
        relative = lexical_candidate.relative_to(lexical_root)
    except ValueError:
        try:
            relative = lexical_candidate.relative_to(resolved_root)
        except ValueError:
            return True

    current = resolved_root
    pending = deque(relative.parts)
    expanded_symlinks: set[Path] = set()
    while pending:
        part = pending.popleft()
        if part == "..":
            current = current.parent
        else:
            next_path = current / part
            try:
                path_stat = next_path.lstat()
            except FileNotFoundError:
                # The ordinary classifier decides whether the unresolved
                # candidate is missing or otherwise unsafe.
                return False
            except OSError:
                return True

            if stat.S_ISLNK(path_stat.st_mode):
                if next_path in expanded_symlinks:
                    return True
                expanded_symlinks.add(next_path)
                try:
                    target = next_path.readlink()
                except OSError:
                    return True
                if target.is_absolute():
                    try:
                        target = target.relative_to(resolved_root)
                    except ValueError:
                        return True
                    current = resolved_root
                pending.extendleft(reversed(target.parts))
            else:
                current = next_path

        if not current.is_relative_to(resolved_root):
            return True
    return False


@dataclass(frozen=True, slots=True)
class BibliographyRegistry(Mapping[str, ParsedReferenceObjectFact]):
    """Typed first-precedence view plus every concrete source occurrence."""

    first_by_key: Mapping[str, ParsedReferenceObjectFact]
    candidates_by_key: Mapping[str, tuple[ParsedReferenceObjectFact, ...]]
    source_texts: Mapping[str, str]
    source_line_starts: Mapping[str, tuple[int, ...]]
    source_key_by_casefold: Mapping[str, str | None]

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
        return self.source_key_by_casefold.get(key.casefold())


def _unambiguous_casefold_lookup(
    values: Mapping[str, str],
) -> dict[str, str | None]:
    result: dict[str, str | None] = {}
    for raw_key, value in values.items():
        folded = raw_key.casefold()
        if folded in result:
            result[folded] = None
        else:
            result[folded] = value
    return result


def _line_starts(text: str) -> tuple[int, ...]:
    return (
        0,
        *(index + 1 for index, character in enumerate(text) if character == "\n"),
    )


def _line_span(line_starts: tuple[int, ...], start: int, end: int) -> tuple[int, int]:
    return bisect_right(line_starts, start), bisect_right(line_starts, end)


def _parse_bibitems_from_text(
    text: str,
    source_file_rel: str,
    *,
    source_kind: Literal["inline", "bbl"],
    compilation_id: str | None = None,
    line_starts: tuple[int, ...] | None = None,
) -> list[_BibliographyEntry]:
    effective_line_starts = line_starts or _line_starts(text)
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
                line_span=_line_span(effective_line_starts, char_start, char_end),
                compilation_id=compilation_id,
            )
        )
    return items


def _parse_biblatex_entries_from_text(
    text: str,
    source_file_rel: str,
    *,
    compilation_id: str | None = None,
    line_starts: tuple[int, ...] | None = None,
) -> list[_BibliographyEntry]:
    effective_line_starts = line_starts or _line_starts(text)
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
                line_span=_line_span(effective_line_starts, match.start(), match.end()),
                compilation_id=compilation_id,
            )
        )
    return items


def _citation_marker_for_key(
    key: str,
    aux_bib_key_to_marker: Mapping[str, str],
    aux_marker_by_casefold: Mapping[str, str | None],
) -> str | None:
    """Resolve AUX citation markers, allowing one unambiguous case-only match."""
    direct = aux_bib_key_to_marker.get(key)
    if direct:
        return direct

    return aux_marker_by_casefold.get(key.casefold())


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

    aux_marker_by_casefold = _unambiguous_casefold_lookup(aux_bib_key_to_marker)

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
                    item.key,
                    aux_bib_key_to_marker,
                    aux_marker_by_casefold,
                ),
                bibliography_resolution_id=resolution_ids[index],
            )
            facts.append(fact)
        candidates_by_key[key] = tuple(facts)
        first_by_key[key] = facts[0]
    return first_by_key, candidates_by_key


def _classify_bibliography_path(
    source_root: Path,
    candidate: Path,
) -> _BibliographyPathAdmission:
    resolved_root = source_root.resolve()
    try:
        candidate.lstat()
    except FileNotFoundError:
        # ``lstat`` also reports a missing leaf when an earlier component is a
        # broken symlink. Find that lexical component before treating the
        # candidate as an ordinary miss.
        ancestor = candidate.parent
        while ancestor != ancestor.parent:
            try:
                ancestor.lstat()
            except FileNotFoundError:
                ancestor = ancestor.parent
                continue
            except OSError:
                return _BibliographyPathRejection.UNSAFE
            if ancestor.is_symlink():
                try:
                    ancestor.resolve(strict=True)
                except OSError:
                    return _BibliographyPathRejection.UNSAFE
            break

        # A missing leaf may use the established root-level fallback. Resolve
        # non-strictly first so a missing path reached through an escaping
        # parent symlink or lexical ``..`` remains unsafe instead.
        try:
            unresolved = candidate.resolve(strict=False)
        except OSError:
            return _BibliographyPathRejection.UNSAFE
        return (
            _BibliographyPathRejection.MISSING
            if unresolved.is_relative_to(resolved_root)
            else _BibliographyPathRejection.UNSAFE
        )
    except OSError:
        return _BibliographyPathRejection.UNSAFE

    try:
        resolved = candidate.resolve(strict=True)
    except OSError:
        # In particular, a broken symlink has a lexical directory entry but
        # no admissible target. It must not be reinterpreted as a missing file.
        return _BibliographyPathRejection.UNSAFE
    if not resolved.is_relative_to(resolved_root) or not resolved.is_file():
        return _BibliographyPathRejection.UNSAFE
    return _CanonicalBibliographyPath(
        source_file_rel=resolved.relative_to(resolved_root).as_posix(),
        filesystem_path=resolved,
    )


def _extract_referenced_bib_paths(
    source_dir: Path,
    tex_contents: dict[str, str],
    *,
    source_graph: SourceGraph | None,
    source_comment_masks: Mapping[str, str] | None,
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
            admission = (
                _BibliographyPathRejection.UNSAFE
                if _explicit_path_leaves_source_root(source_dir, path)
                else _classify_bibliography_path(source_dir, path)
            )
            if admission is _BibliographyPathRejection.MISSING:
                continue
            if admission is _BibliographyPathRejection.UNSAFE:
                break
            resolved = admission.filesystem_path
            if source_graph is not None and source_file_rel in reachable:
                compilation_resources.add(resolved)
            if resolved not in seen:
                seen.add(resolved)
                candidates.append(admission)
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
        active_content = (
            source_comment_masks.get(source_file_rel)
            if source_comment_masks is not None
            else None
        )
        if active_content is None:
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
    source_comment_masks: Mapping[str, str] | None,
) -> list[tuple[_CanonicalBibliographyPath, bool]]:
    """Prefer explicitly referenced ``.bib`` files, then scan extras."""
    explicit, compilation_resources = _extract_referenced_bib_paths(
        source_dir,
        tex_contents,
        source_graph=source_graph,
        source_comment_masks=source_comment_masks,
    )
    all_bib_by_identity: dict[str, _CanonicalBibliographyPath] = {}
    for path in source_dir.rglob("*.bib"):
        admission = _classify_bibliography_path(source_dir, path)
        if isinstance(admission, _CanonicalBibliographyPath):
            all_bib_by_identity.setdefault(admission.source_file_rel, admission)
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
    line_starts: tuple[int, ...] | None = None,
) -> list[_BibliographyEntry]:
    """Scan complete BibTeX entries without interpreting their field values."""

    effective_line_starts = line_starts or _line_starts(text)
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
                        line_span=_line_span(
                            effective_line_starts, header.start(), entry_end
                        ),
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
    source_comment_masks: Mapping[str, str] | None = None,
    source_line_starts: Mapping[str, tuple[int, ...]] | None = None,
) -> BibliographyRegistry:
    """Return first-precedence records plus all concrete key occurrences."""
    entries: list[_BibliographyEntry] = []
    bibliography_source_texts: dict[str, str] = {}
    bibliography_source_line_starts: dict[str, tuple[int, ...]] = {}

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
            line_starts=(source_line_starts or {}).get(source_file_rel),
        ):
            entries.append(item)

    selected_bbl = (
        Path(source_graph.selected_root).with_suffix(".bbl").as_posix()
        if source_graph is not None
        else None
    )
    bbl_files_by_identity: dict[str, tuple[_CanonicalBibliographyPath, bool]] = {}
    for path in source_dir.rglob("*.bbl"):
        admission = _classify_bibliography_path(source_dir, path)
        if not isinstance(admission, _CanonicalBibliographyPath):
            continue
        try:
            lexical_relative = path.relative_to(source_dir).as_posix()
        except ValueError:
            lexical_relative = None
        selected_compilation_alias = lexical_relative == selected_bbl
        existing = bbl_files_by_identity.get(admission.source_file_rel)
        bbl_files_by_identity[admission.source_file_rel] = (
            admission,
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
        line_starts = _line_starts(text)
        bibliography_source_texts[source_file_rel] = text
        bibliography_source_line_starts[source_file_rel] = line_starts
        bbl_compilation_id = compilation_id if belongs_to_selected_compilation else None

        for item in _parse_bibitems_from_text(
            text,
            source_file_rel,
            source_kind="bbl",
            compilation_id=bbl_compilation_id,
            line_starts=line_starts,
        ):
            entries.append(item)
        for item in _parse_biblatex_entries_from_text(
            text,
            source_file_rel,
            compilation_id=bbl_compilation_id,
            line_starts=line_starts,
        ):
            entries.append(item)

    for bib_file, belongs_to_compilation in _iter_fallback_bib_files(
        source_dir,
        tex_contents,
        source_graph=source_graph,
        source_comment_masks=source_comment_masks,
    ):
        try:
            text = bib_file.filesystem_path.read_text(
                encoding="utf-8", errors="replace"
            )
        except OSError:
            continue

        source_file_rel = bib_file.source_file_rel
        line_starts = _line_starts(text)
        bibliography_source_texts[source_file_rel] = text
        bibliography_source_line_starts[source_file_rel] = line_starts
        entries.extend(
            _parse_bib_entries_from_text(
                text,
                source_file_rel,
                compilation_id=(compilation_id if belongs_to_compilation else None),
                line_starts=line_starts,
            )
        )

    first_by_key, candidates_by_key = _build_registry_facts(
        entries, aux_bib_key_to_marker
    )

    return BibliographyRegistry(
        first_by_key=first_by_key,
        candidates_by_key=candidates_by_key,
        source_texts=bibliography_source_texts,
        source_line_starts=bibliography_source_line_starts,
        source_key_by_casefold=_unambiguous_casefold_lookup(
            {key: key for key in first_by_key}
        ),
    )
