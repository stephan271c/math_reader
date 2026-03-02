"""Bibliography registry helpers for reference linking."""

from __future__ import annotations

from pathlib import Path

from .constants import BIBITEM_RE


def _parse_bibitems_from_text(text: str, source_file: str) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    matches = list(BIBITEM_RE.finditer(text))
    for idx, match in enumerate(matches):
        key = match.group(1).strip()
        if not key:
            continue
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        entry_text = text[start:end].strip()
        items.append(
            {
                "bib_key": key,
                "entry_text": entry_text,
                "source_file": source_file,
            }
        )
    return items


def extract_bibliography_registry(
    source_dir: Path,
    tex_contents: dict[str, str],
    aux_bib_key_to_marker: dict[str, str],
) -> dict[str, dict[str, str]]:
    registry: dict[str, dict[str, str]] = {}

    for source_file, content in tex_contents.items():
        for item in _parse_bibitems_from_text(content, source_file):
            key = item["bib_key"]
            if key not in registry:
                entry = dict(item)
                marker = aux_bib_key_to_marker.get(key)
                if marker:
                    entry["citation_marker"] = marker
                registry[key] = entry

    for bbl_file in source_dir.rglob("*.bbl"):
        try:
            text = bbl_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for item in _parse_bibitems_from_text(text, bbl_file.name):
            key = item["bib_key"]
            if key not in registry:
                entry = dict(item)
                marker = aux_bib_key_to_marker.get(key)
                if marker:
                    entry["citation_marker"] = marker
                registry[key] = entry

    return registry
