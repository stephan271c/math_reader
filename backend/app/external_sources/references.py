"""Exact link parsing, local resolution, and readable external-source rendering."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import re
from typing import Literal
from urllib.parse import unquote, urlparse

from app.external_sources.contracts import (
    ExternalSourceLinkOccurrence,
    ExternalSourceReference,
    ParsedExternalSourceDocument,
)
from doc_processing.latex_utils.references.commands import scan_reference_commands
from doc_processing.tex_source.latex_utils.syntax.environments import (
    scan_latex_document,
)


_WIKILINK_RE = re.compile(r"\[\[(?P<target>[^\]|\n]+)(?:\|(?P<label>[^\]\n]+))?\]\]")
_MARKDOWN_LINK_START_RE = re.compile(r"\[(?P<label>[^\]\n]+)\]\(")
_HTML_LINK_RE = re.compile(
    r"(?is)<a\b[^>]*\bhref\s*=\s*(?P<quote>['\"])(?P<target>.*?)"
    r"(?P=quote)[^>]*>(?P<label>.*?)</a\s*>"
)
_HTML_TAG_RE = re.compile(r"(?s)<[^>]+>")
_LATEX_HREF_RE = re.compile(
    r"(?s)\\href\s*\{(?P<target>[^{}]*)\}\s*\{(?P<label>[^{}]*)\}"
)
_LATEX_URL_RE = re.compile(r"(?s)\\url\s*\{(?P<target>[^{}]*)\}")
_INLINE_CODE_RE = re.compile(r"(?s)(?P<ticks>`+).*?(?P=ticks)")
_HTML_CODE_RE = re.compile(r"(?is)<(?:code|pre)\b[^>]*>.*?</(?:code|pre)\s*>")


@dataclass(frozen=True, slots=True)
class _CatalogTarget:
    reference: ExternalSourceReference
    source_key: str


class ExternalSourceReferenceCatalog:
    """Exact-first catalog of identities already admitted to local storage."""

    def __init__(self) -> None:
        self._exact: dict[tuple[str, str], list[_CatalogTarget]] = defaultdict(list)
        self._normalized: dict[tuple[str, str], list[_CatalogTarget]] = defaultdict(
            list
        )
        self._scoped_exact: dict[tuple[str, str, str], list[_CatalogTarget]] = (
            defaultdict(list)
        )
        self._scoped_normalized: dict[tuple[str, str, str], list[_CatalogTarget]] = (
            defaultdict(list)
        )

    def add(
        self,
        *,
        source: Literal["nlab", "stacks", "wikipedia"],
        lookup: str,
        title: str,
        source_key: str,
        section_key: str | None = None,
        scope_source_key: str | None = None,
    ) -> None:
        reference = ExternalSourceReference(
            source=source,
            title=title,
            section_key=section_key,
        )
        target = _CatalogTarget(reference=reference, source_key=source_key)
        if scope_source_key is None:
            exact_targets = self._exact[(source, _exact_identity(lookup))]
            normalized_targets = self._normalized[
                (source, _normalized_identity(lookup))
            ]
        else:
            exact_targets = self._scoped_exact[
                (source, scope_source_key, _exact_identity(lookup))
            ]
            normalized_targets = self._scoped_normalized[
                (source, scope_source_key, _normalized_identity(lookup))
            ]
        if target not in exact_targets:
            exact_targets.append(target)
        if target not in normalized_targets:
            normalized_targets.append(target)

    def resolve(
        self,
        source: str,
        lookup: str,
        *,
        source_key: str | None = None,
    ) -> tuple[str, _CatalogTarget | None]:
        if source_key is not None:
            scoped_exact = self._scoped_exact.get(
                (source, source_key, _exact_identity(lookup)), ()
            )
            if len(scoped_exact) == 1:
                return "resolved", scoped_exact[0]
            if len(scoped_exact) > 1:
                return "ambiguous", None
        exact = self._exact.get((source, _exact_identity(lookup)), ())
        if len(exact) == 1:
            return "resolved", exact[0]
        if len(exact) > 1:
            return "ambiguous", None
        if source_key is not None:
            scoped_normalized = self._scoped_normalized.get(
                (source, source_key, _normalized_identity(lookup)), ()
            )
            if len(scoped_normalized) == 1:
                return "resolved", scoped_normalized[0]
            if len(scoped_normalized) > 1:
                return "ambiguous", None
        normalized = self._normalized.get((source, _normalized_identity(lookup)), ())
        if len(normalized) == 1:
            return "resolved", normalized[0]
        return ("ambiguous", None) if normalized else ("unresolved", None)

    def fingerprint(self) -> str:
        """Hash all admitted identities so graph changes invalidate derived rows."""

        def entries(
            values: dict[tuple[str, ...], list[_CatalogTarget]],
        ) -> list[tuple[tuple[str, ...], tuple[tuple[str, str, str | None], ...]]]:
            return [
                (
                    key,
                    tuple(
                        sorted(
                            (
                                target.source_key,
                                target.reference.title,
                                target.reference.section_key or "",
                            )
                            for target in targets
                        )
                    ),
                )
                for key, targets in sorted(values.items())
            ]

        payload = {
            "exact": entries(self._exact),
            "normalized": entries(self._normalized),
            "scoped_exact": entries(self._scoped_exact),
            "scoped_normalized": entries(self._scoped_normalized),
        }
        return sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()


def extract_nlab_link_occurrences(
    text: str,
) -> tuple[ExternalSourceLinkOccurrence, ...]:
    return _extract_markdown_occurrences(text, default_source="nlab", include_wiki=True)


def extract_wikipedia_link_occurrences(
    text: str,
) -> tuple[ExternalSourceLinkOccurrence, ...]:
    return _extract_markdown_occurrences(
        text,
        default_source="wikipedia",
        include_wiki=False,
    )


def extract_stacks_link_occurrences(
    text: str,
) -> tuple[ExternalSourceLinkOccurrence, ...]:
    candidates: list[tuple[int, int, str, str, str, str]] = []
    ignored_spans = scan_latex_document(text).blocked_spans
    for command in scan_reference_commands(text, ignored_spans=ignored_spans):
        if command.kind == "label" and command.complete and command.arguments:
            target = command.arguments[0].strip()
            display = target
        elif command.kind == "wrapper" and len(command.arguments) == 2:
            target = command.arguments[0].strip()
            display = command.arguments[1].strip() or target
        else:
            continue
        if not target:
            continue
        candidates.append(
            (command.start, command.end, "stacks_ref", "reference", target, display)
        )
    for match in _LATEX_HREF_RE.finditer(text):
        if _position_in_spans(match.start(), ignored_spans):
            continue
        relation = _url_relation(match.group("target"), "stacks")
        candidates.append(
            (
                match.start(),
                match.end(),
                "latex_href",
                relation,
                match.group("target"),
                match.group("label"),
            )
        )
    for match in _LATEX_URL_RE.finditer(text):
        if _position_in_spans(match.start(), ignored_spans):
            continue
        candidates.append(
            (
                match.start(),
                match.end(),
                "latex_url",
                _url_relation(match.group("target"), "stacks"),
                match.group("target"),
                match.group("target"),
            )
        )
    occurrences: list[ExternalSourceLinkOccurrence] = []
    last_end = -1
    for start, end, syntax, relation, target, display in sorted(candidates):
        if start < last_end or not target.strip():
            continue
        occurrences.append(
            ExternalSourceLinkOccurrence(
                ordinal=len(occurrences),
                start_offset=start,
                end_offset=end,
                syntax=syntax,
                relation=relation,  # type: ignore[arg-type]
                raw_target=target.strip(),
                display_text=display.strip() or target.strip(),
                resolution_status="external"
                if relation == "external"
                else "unresolved",
            )
        )
        last_end = end
    return tuple(occurrences)


def resolve_document_links(
    document: ParsedExternalSourceDocument,
    catalog: ExternalSourceReferenceCatalog,
) -> ParsedExternalSourceDocument:
    resolved: list[ExternalSourceLinkOccurrence] = []
    for occurrence in document.link_occurrences:
        if occurrence.relation == "external":
            resolved.append(replace(occurrence, resolution_status="external"))
            continue
        if occurrence.relation != "reference":
            resolved.append(occurrence)
            continue
        target_source, lookup = _resolution_identity(document.source, occurrence)
        status: str
        target: _CatalogTarget | None
        if occurrence.fragment:
            status, target = catalog.resolve(
                target_source,
                f"{lookup}#{occurrence.fragment}",
                source_key=document.source_key,
            )
        else:
            status, target = "unresolved", None
        if status == "unresolved":
            status, target = catalog.resolve(
                target_source,
                lookup,
                source_key=document.source_key,
            )
        resolved.append(
            replace(
                occurrence,
                resolution_status=status,  # type: ignore[arg-type]
                target=target.reference if target is not None else None,
                target_source_key=target.source_key if target is not None else None,
            )
        )
    return replace(document, link_occurrences=tuple(resolved))


def render_model_text(
    canonical_text: str,
    occurrences: tuple[ExternalSourceLinkOccurrence, ...],
    *,
    source_start_offset: int,
) -> str:
    """Render readable link text while leaving canonical evidence untouched."""

    parts: list[str] = []
    cursor = 0
    for occurrence in occurrences:
        start = occurrence.start_offset - source_start_offset
        end = occurrence.end_offset - source_start_offset
        if start < cursor or start < 0 or end > len(canonical_text):
            continue
        parts.append(canonical_text[cursor:start])
        parts.append(_render_occurrence(occurrence))
        cursor = end
    parts.append(canonical_text[cursor:])
    return "".join(parts)


def occurrence_reference_dict(reference: ExternalSourceReference) -> dict[str, str]:
    value = {"source": reference.source, "title": reference.title}
    if reference.section_key is not None:
        value["section_key"] = reference.section_key
    return value


def _extract_markdown_occurrences(
    text: str,
    *,
    default_source: str,
    include_wiki: bool,
) -> tuple[ExternalSourceLinkOccurrence, ...]:
    candidates: list[tuple[int, int, str, str, str, str | None]] = []
    ignored_spans = _ignored_markdown_spans(text)
    if include_wiki:
        for match in _WIKILINK_RE.finditer(text):
            if _position_in_spans(match.start(), ignored_spans):
                continue
            raw_target = match.group("target").strip()
            directive, separator, directive_target = raw_target.partition(" ")
            target = (
                directive_target.strip()
                if directive.casefold() in {"!redirects", "!include"} and separator
                else raw_target
            )
            line_start = text.rfind("\n", 0, match.start()) + 1
            prefix = text[line_start : match.start()].strip().casefold()
            relation = (
                "redirect_alias"
                if directive.casefold() == "!redirects"
                or prefix.startswith("!redirect")
                else "include"
                if directive.casefold() == "!include" or prefix.startswith("!include")
                else "reference"
            )
            candidates.append(
                (
                    match.start(),
                    match.end(),
                    "nlab_wikilink",
                    relation,
                    target,
                    match.group("label") or target,
                )
            )
    for start, end, label, target in _markdown_links(text):
        if _position_in_spans(start, ignored_spans):
            continue
        candidates.append(
            (
                start,
                end,
                "markdown_link",
                _url_relation(target, default_source),
                target,
                label,
            )
        )
    for match in _HTML_LINK_RE.finditer(text):
        if _position_in_spans(match.start(), ignored_spans):
            continue
        candidates.append(
            (
                match.start(),
                match.end(),
                "html_anchor",
                _url_relation(match.group("target"), default_source),
                match.group("target"),
                _HTML_TAG_RE.sub("", match.group("label")).strip(),
            )
        )
    occurrences: list[ExternalSourceLinkOccurrence] = []
    last_end = -1
    for start, end, syntax, relation, raw_target, display in sorted(candidates):
        if start < last_end or not raw_target.strip():
            continue
        target, fragment = _split_fragment(raw_target.strip())
        occurrences.append(
            ExternalSourceLinkOccurrence(
                ordinal=len(occurrences),
                start_offset=start,
                end_offset=end,
                syntax=syntax,
                relation=relation,  # type: ignore[arg-type]
                raw_target=target,
                display_text=(display or target).strip(),
                fragment=fragment,
                resolution_status="external"
                if relation == "external"
                else "unresolved",
            )
        )
        last_end = end
    return tuple(occurrences)


def _render_occurrence(occurrence: ExternalSourceLinkOccurrence) -> str:
    display = occurrence.display_text or occurrence.raw_target
    if occurrence.relation == "external":
        return display
    if occurrence.target is None:
        return display
    target = occurrence.target.title
    if display.casefold() == target.casefold():
        return display
    return f"{display} (reference: {target})"


def _resolution_identity(
    document_source: str,
    occurrence: ExternalSourceLinkOccurrence,
) -> tuple[str, str]:
    if occurrence.syntax == "stacks_ref":
        return "stacks", occurrence.raw_target
    parsed = urlparse(occurrence.raw_target)
    path = unquote(parsed.path)
    if "ncatlab.org" in parsed.netloc or "/nlab/show/" in path:
        return "nlab", path.rsplit("/nlab/show/", 1)[-1].replace("+", " ")
    if "wikipedia.org" in parsed.netloc or path.startswith("/wiki/"):
        return "wikipedia", path.removeprefix("/wiki/")
    if "stacks.math" in parsed.netloc or path.startswith("/tag/"):
        return "stacks", path.removeprefix("/tag/").strip("/")
    return document_source, occurrence.raw_target


def _url_relation(target: str, default_source: str) -> str:
    parsed = urlparse(target)
    if not parsed.scheme and not parsed.netloc:
        if parsed.path.startswith("/wiki/"):
            return "reference"
        if default_source == "nlab" and "/nlab/show/" in parsed.path:
            return "reference"
        if default_source == "stacks" and parsed.path.startswith("/tag/"):
            return "reference"
        return "external"
    host = parsed.netloc.casefold()
    if "ncatlab.org" in host or "wikipedia.org" in host or "stacks.math" in host:
        return "reference"
    return "external"


def _split_fragment(value: str) -> tuple[str, str | None]:
    target, separator, fragment = value.partition("#")
    return target.strip(), fragment.strip() if separator and fragment.strip() else None


def _markdown_links(text: str) -> tuple[tuple[int, int, str, str], ...]:
    links: list[tuple[int, int, str, str]] = []
    for match in _MARKDOWN_LINK_START_RE.finditer(text):
        cursor = match.end()
        depth = 1
        while cursor < len(text) and depth:
            if text[cursor] == "\\":
                cursor += 2
                continue
            if text[cursor] == "(":
                depth += 1
            elif text[cursor] == ")":
                depth -= 1
            cursor += 1
        if depth:
            continue
        target = text[match.end() : cursor - 1].strip()
        if target and not any(character.isspace() for character in target):
            links.append((match.start(), cursor, match.group("label"), target))
    return tuple(links)


def _ignored_markdown_spans(text: str) -> tuple[tuple[int, int], ...]:
    spans = [(match.start(), match.end()) for match in _INLINE_CODE_RE.finditer(text)]
    spans.extend((match.start(), match.end()) for match in _HTML_CODE_RE.finditer(text))
    lines = text.splitlines(keepends=True)
    offset = 0
    fence_start: int | None = None
    fence_marker: str | None = None
    for line in lines:
        stripped = line.lstrip()
        marker_match = re.match(r"(`{3,}|~{3,})", stripped)
        if marker_match is not None:
            marker = marker_match.group(1)
            if fence_start is None:
                fence_start = offset
                fence_marker = marker[0]
            elif marker[0] == fence_marker:
                spans.append((fence_start, offset + len(line)))
                fence_start = None
                fence_marker = None
        offset += len(line)
    if fence_start is not None:
        spans.append((fence_start, len(text)))
    return tuple(sorted(spans))


def _position_in_spans(position: int, spans: tuple[tuple[int, int], ...]) -> bool:
    return any(start <= position < end for start, end in spans)


def _exact_identity(value: str) -> str:
    return unquote(value).replace("+", " ").replace("_", " ").strip()


def _normalized_identity(value: str) -> str:
    return " ".join(_exact_identity(value).casefold().split())


__all__ = [
    "ExternalSourceReferenceCatalog",
    "extract_nlab_link_occurrences",
    "extract_stacks_link_occurrences",
    "extract_wikipedia_link_occurrences",
    "occurrence_reference_dict",
    "render_model_text",
    "resolve_document_links",
]
