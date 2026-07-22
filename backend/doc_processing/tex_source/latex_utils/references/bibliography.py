r"""Build bibliography candidates from TeX, BBL, and BibTeX sources.

The mapping view retains first-source precedence for research callers while
``candidates_by_key`` preserves every concrete occurrence for typed resolution.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from doc_processing.latex_utils.references.commands import BIBITEM_RE

BIB_ENTRY_RE = re.compile(r"@\w+\s*\{\s*([^,\s]+)\s*,", re.IGNORECASE)
BIBLIOGRAPHY_CMD_RE = re.compile(r"\\bibliography\{([^}]*)\}", re.IGNORECASE)
ADDBIBRESOURCE_CMD_RE = re.compile(
    r"\\addbibresource(?:\[[^\]]*\])?\{([^}]*)\}", re.IGNORECASE
)
BBL_ENTRY_RE = re.compile(r"\\entry\{([^}]*)\}", re.IGNORECASE)

# A future hostile-source profile must confine bibliography resources strictly
# to the admitted source graph. The current broader fallback is only for trusted
# canonical arXiv trees and must not be presented as an isolation boundary.


class BibliographyRegistry(dict[str, dict[str, Any]]):
    """First-precedence view plus every concrete source occurrence."""

    def __init__(self) -> None:
        super().__init__()
        self.candidates_by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)


def _parse_bibitems_from_text(
    text: str, source_file: str, source_file_rel: str
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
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
            {
                "bib_key": key,
                "entry_text": entry_text,
                "source_file": source_file,
                "source_file_rel": source_file_rel,
                "char_start": char_start,
                "char_end": char_end,
            }
        )
    return items


def _parse_biblatex_entries_from_text(
    text: str, source_file: str, source_file_rel: str
) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    for match in BBL_ENTRY_RE.finditer(text):
        key = match.group(1).strip()
        if not key:
            continue
        items.append(
            {
                "bib_key": key,
                "entry_text": f"\\entry{{{key}}}",
                "source_file": source_file,
                "source_file_rel": source_file_rel,
            }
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


def _register_entry(
    registry: BibliographyRegistry,
    item: dict[str, Any],
    aux_bib_key_to_marker: dict[str, str],
) -> None:
    key = item["bib_key"]
    entry = dict(item)
    marker = _citation_marker_for_key(key, aux_bib_key_to_marker)
    if marker:
        entry["citation_marker"] = marker
    registry.candidates_by_key[key].append(entry)
    registry.setdefault(key, entry)


def _extract_referenced_bib_paths(
    source_dir: Path, tex_contents: dict[str, str]
) -> list[Path]:
    candidates: list[Path] = []
    seen: set[Path] = set()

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
                if resolved not in seen:
                    seen.add(resolved)
                    candidates.append(path)
                break

    for source_file_rel, content in tex_contents.items():
        for match in BIBLIOGRAPHY_CMD_RE.finditer(content):
            payload = match.group(1)
            for token in payload.split(","):
                add_candidate(token, source_file_rel=source_file_rel)
        for match in ADDBIBRESOURCE_CMD_RE.finditer(content):
            add_candidate(match.group(1), source_file_rel=source_file_rel)

    return candidates


def _iter_fallback_bib_files(
    source_dir: Path, tex_contents: dict[str, str]
) -> list[Path]:
    """Prefer explicitly referenced ``.bib`` files, then scan extras."""
    explicit = _extract_referenced_bib_paths(source_dir, tex_contents)
    all_bib = sorted(source_dir.rglob("*.bib"))
    if not explicit:
        return all_bib

    seen = {path.resolve() for path in explicit}
    extras = [path for path in all_bib if path.resolve() not in seen]
    return explicit + extras


def _parse_bib_keys_from_text(text: str) -> list[str]:
    keys: list[str] = []
    seen: set[str] = set()
    for match in BIB_ENTRY_RE.finditer(text):
        key = match.group(1).strip()
        if not key or key in seen:
            continue
        seen.add(key)
        keys.append(key)
    return keys


def extract_bibliography_registry(
    source_dir: Path,
    tex_contents: dict[str, str],
    aux_bib_key_to_marker: dict[str, str],
) -> BibliographyRegistry:
    """Return first-precedence records plus all concrete key occurrences."""
    registry = BibliographyRegistry()

    for source_file_rel, content in tex_contents.items():
        source_file = Path(source_file_rel).name
        for item in _parse_bibitems_from_text(content, source_file, source_file_rel):
            _register_entry(registry, item, aux_bib_key_to_marker)

    for bbl_file in source_dir.rglob("*.bbl"):
        try:
            text = bbl_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        try:
            source_file_rel = bbl_file.relative_to(source_dir).as_posix()
        except ValueError:
            source_file_rel = bbl_file.name

        for item in _parse_bibitems_from_text(text, bbl_file.name, source_file_rel):
            _register_entry(registry, item, aux_bib_key_to_marker)
        for item in _parse_biblatex_entries_from_text(
            text, bbl_file.name, source_file_rel
        ):
            _register_entry(registry, item, aux_bib_key_to_marker)

    for bib_file in _iter_fallback_bib_files(source_dir, tex_contents):
        try:
            text = bib_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        try:
            source_file_rel = bib_file.relative_to(source_dir).as_posix()
        except ValueError:
            source_file_rel = bib_file.name
        source_file = bib_file.name

        for key in _parse_bib_keys_from_text(text):
            _register_entry(
                registry,
                {
                    "bib_key": key,
                    "entry_text": f"@entry{{{key}}}",
                    "source_file": source_file,
                    "source_file_rel": source_file_rel,
                },
                aux_bib_key_to_marker,
            )

    return registry
