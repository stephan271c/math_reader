"""Exact link parsing, local resolution, and readable external-source rendering."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
import json
import re
from typing import Literal
from urllib.parse import unquote, urlparse

from app.external_sources.contracts import (
    ExternalSourceCatalogIdentity,
    ExternalSourceCatalogLookup,
    ExternalSourceLinkOccurrence,
    ExternalSourceReference,
    ParsedExternalSourceDocument,
)
from app.external_sources.wikipedia import required_wikipedia_article_path
from doc_processing.latex_utils.references.commands import scan_reference_commands
from doc_processing.tex_source.latex_utils.syntax.environments import (
    scan_latex_document,
)


_WIKILINK_RE = re.compile(r"\[\[(?P<target>[^\]|\n]+)(?:\|(?P<label>[^\]\n]+))?\]\]")
_MARKDOWN_LINK_START_RE = re.compile(r"\[(?P<label>[^\]\n]+)\]\(")
_HTML_ANCHOR_OPEN_RE = re.compile(
    r"(?is)<a\b(?P<attributes>(?:(?>[^>'\"]+)|(?>'[^']*')|(?>\"[^\"]*\"))*)>"
)
_HTML_ANCHOR_END_RE = re.compile(r"(?is)</a\s*>")
_HTML_ATTRIBUTE_RE = re.compile(
    r"(?ix)[ \t\r\n]+(?P<name>[^\s\"'<>/=]+)"
    r"(?:[ \t\r\n]*=[ \t\r\n]*(?:"
    r'"(?P<double_value>[^\"]*)"|'
    r"'(?P<single_value>[^']*)'|"
    r"(?P<unquoted_value>[^\s'\"=<>`]+)"
    r"))?"
)
_HTML_TAG_RE = re.compile(r"(?s)<[^>]+>")
_LATEX_HREF_RE = re.compile(
    r"(?s)\\href\s*\{(?P<target>[^{}]*)\}\s*\{(?P<label>[^{}]*)\}"
)
_LATEX_URL_RE = re.compile(r"(?s)\\url\s*\{(?P<target>[^{}]*)\}")
_INLINE_CODE_RE = re.compile(r"(?s)(?P<ticks>`+).*?(?P=ticks)")
_HTML_CODE_RE = re.compile(r"(?is)<(?:code|pre)\b[^>]*>.*?</(?:code|pre)\s*>")


class ExternalSourceReferenceCatalog:
    """Exact-first catalog of identities already admitted to local storage."""

    def __init__(self) -> None:
        self._exact: dict[tuple[str, str], list[ExternalSourceReference]] = defaultdict(
            list
        )
        self._normalized: dict[tuple[str, str], list[ExternalSourceReference]] = (
            defaultdict(list)
        )
        self._scoped_exact: dict[
            tuple[str, str, str], list[ExternalSourceReference]
        ] = defaultdict(list)
        self._scoped_normalized: dict[
            tuple[str, str, str], list[ExternalSourceReference]
        ] = defaultdict(list)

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
            article=source_key,
            title=title,
            section_key=section_key,
        )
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
        if reference not in exact_targets:
            exact_targets.append(reference)
        if reference not in normalized_targets:
            normalized_targets.append(reference)

    def identities(self) -> tuple[ExternalSourceCatalogIdentity, ...]:
        """Return the deterministic catalog projection contributed so far."""

        rows: list[ExternalSourceCatalogIdentity] = []
        for lookup_kind, values in (
            ("exact", self._exact),
            ("normalized", self._normalized),
        ):
            for (source, identity), targets in values.items():
                rows.extend(
                    _catalog_identity(source, lookup_kind, identity, None, target)
                    for target in targets
                )
        for lookup_kind, values in (
            ("exact", self._scoped_exact),
            ("normalized", self._scoped_normalized),
        ):
            for (source, scope, identity), targets in values.items():
                rows.extend(
                    _catalog_identity(source, lookup_kind, identity, scope, target)
                    for target in targets
                )
        return tuple(sorted(set(rows), key=_identity_sort_key))

    def add_identity(self, identity: ExternalSourceCatalogIdentity) -> None:
        """Hydrate one persisted identity without re-normalizing its lookup key."""

        target = ExternalSourceReference(
            source=identity.lookup.target_source,
            article=identity.target_source_key,
            title=identity.target_title,
            section_key=identity.target_section_key,
        )
        key = identity.lookup
        if key.scope_source_key is None:
            values = self._exact if key.lookup_kind == "exact" else self._normalized
            targets = values[(key.target_source, key.lookup_identity)]
        else:
            values = (
                self._scoped_exact
                if key.lookup_kind == "exact"
                else self._scoped_normalized
            )
            targets = values[
                (key.target_source, key.scope_source_key, key.lookup_identity)
            ]
        if target not in targets:
            targets.append(target)

    def resolve(
        self,
        source: str,
        lookup: str,
        *,
        source_key: str | None = None,
        scoped_only: bool = False,
        dependencies: set[ExternalSourceCatalogLookup] | None = None,
    ) -> tuple[str, ExternalSourceReference | None]:
        if scoped_only and source_key is None:
            raise ValueError("scoped-only reference resolution requires a source key")
        if source_key is not None:
            _record_dependency(dependencies, source, "exact", lookup, source_key)
            scoped_exact = self._scoped_exact.get(
                (source, source_key, _exact_identity(lookup)), ()
            )
            if len(scoped_exact) == 1:
                return "resolved", scoped_exact[0]
            if len(scoped_exact) > 1:
                return "ambiguous", None
            if scoped_only:
                _record_dependency(
                    dependencies, source, "normalized", lookup, source_key
                )
                scoped_normalized = self._scoped_normalized.get(
                    (source, source_key, _normalized_identity(lookup)), ()
                )
                if len(scoped_normalized) == 1:
                    return "resolved", scoped_normalized[0]
                return (
                    ("ambiguous", None) if scoped_normalized else ("unresolved", None)
                )
        _record_dependency(dependencies, source, "exact", lookup, None)
        exact = self._exact.get((source, _exact_identity(lookup)), ())
        if len(exact) == 1:
            return "resolved", exact[0]
        if len(exact) > 1:
            return "ambiguous", None
        if source_key is not None:
            _record_dependency(dependencies, source, "normalized", lookup, source_key)
            scoped_normalized = self._scoped_normalized.get(
                (source, source_key, _normalized_identity(lookup)), ()
            )
            if len(scoped_normalized) == 1:
                return "resolved", scoped_normalized[0]
            if len(scoped_normalized) > 1:
                return "ambiguous", None
        _record_dependency(dependencies, source, "normalized", lookup, None)
        normalized = self._normalized.get((source, _normalized_identity(lookup)), ())
        if len(normalized) == 1:
            return "resolved", normalized[0]
        return ("ambiguous", None) if normalized else ("unresolved", None)


def extract_nlab_link_occurrences(
    text: str,
) -> tuple[ExternalSourceLinkOccurrence, ...]:
    return _extract_markdown_occurrences(text, default_source="nlab", include_wiki=True)


def extract_nlab_redirect_aliases(text: str) -> tuple[str, ...]:
    """Discover redirect identities through the authoritative link grammar."""

    return tuple(
        target
        for (
            _start,
            _end,
            _syntax,
            relation,
            target,
            _display,
            _fragment,
            _self_document,
        ) in _admitted_markdown_occurrence_candidates(
            text, default_source="nlab", include_wiki=True
        )
        if relation == "redirect_alias"
    )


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
        raw_target = target.strip()
        if start < last_end or not raw_target:
            continue
        fragment = None
        self_document = False
        if syntax in {"latex_href", "latex_url"}:
            target_without_fragment, fragment = _split_fragment(raw_target)
            self_document = (
                relation == "reference"
                and not target_without_fragment
                and fragment is not None
            )
            if not target_without_fragment and not self_document:
                continue
            raw_target = raw_target if self_document else target_without_fragment
        occurrences.append(
            ExternalSourceLinkOccurrence(
                ordinal=len(occurrences),
                start_offset=start,
                end_offset=end,
                syntax=syntax,
                relation=relation,  # type: ignore[arg-type]
                raw_target=raw_target,
                display_text=display.strip() or raw_target,
                fragment=fragment,
                self_document=self_document,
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
    dependencies: set[ExternalSourceCatalogLookup] = set()
    for occurrence in document.link_occurrences:
        if occurrence.relation == "external":
            resolved.append(replace(occurrence, resolution_status="external"))
            continue
        if occurrence.relation not in {"reference", "include"}:
            resolved.append(occurrence)
            continue
        target_source, lookup = _resolution_identity(document, occurrence)
        status: str
        target: ExternalSourceReference | None
        if occurrence.fragment:
            status, target = catalog.resolve(
                target_source,
                f"{lookup}#{occurrence.fragment}",
                source_key=document.source_key,
                scoped_only=occurrence.self_document and target_source == "nlab",
                dependencies=dependencies,
            )
        else:
            status, target = "unresolved", None
        if status == "unresolved" and not occurrence.self_document:
            status, target = catalog.resolve(
                target_source,
                lookup,
                source_key=document.source_key,
                dependencies=dependencies,
            )
        resolved.append(
            replace(
                occurrence,
                resolution_status=status,  # type: ignore[arg-type]
                target=target,
                target_source_key=target.article if target is not None else None,
            )
        )
    return replace(
        document,
        link_occurrences=tuple(resolved),
        resolution_dependencies=tuple(sorted(dependencies, key=_lookup_sort_key)),
    )


def exact_catalog_identity(value: str) -> str:
    return _exact_identity(value)


def normalized_catalog_identity(value: str) -> str:
    return _normalized_identity(value)


def _record_dependency(
    dependencies: set[ExternalSourceCatalogLookup] | None,
    source: str,
    lookup_kind: str,
    lookup: str,
    scope_source_key: str | None,
) -> None:
    if dependencies is None:
        return
    identity = (
        _exact_identity(lookup)
        if lookup_kind == "exact"
        else _normalized_identity(lookup)
    )
    dependencies.add(
        ExternalSourceCatalogLookup(
            target_source=source,  # type: ignore[arg-type]
            lookup_kind=lookup_kind,  # type: ignore[arg-type]
            lookup_identity=identity,
            scope_source_key=scope_source_key,
        )
    )


def _catalog_identity(
    source: str,
    lookup_kind: str,
    lookup_identity: str,
    scope_source_key: str | None,
    target: ExternalSourceReference,
) -> ExternalSourceCatalogIdentity:
    return ExternalSourceCatalogIdentity(
        lookup=ExternalSourceCatalogLookup(
            target_source=source,  # type: ignore[arg-type]
            lookup_kind=lookup_kind,  # type: ignore[arg-type]
            lookup_identity=lookup_identity,
            scope_source_key=scope_source_key,
        ),
        target_source_key=target.article,
        target_title=target.title,
        target_section_key=target.section_key,
    )


def _lookup_sort_key(value: ExternalSourceCatalogLookup) -> tuple[str, ...]:
    return (
        value.target_source,
        value.lookup_kind,
        value.scope_source_key or "",
        value.lookup_identity,
    )


def _identity_sort_key(value: ExternalSourceCatalogIdentity) -> tuple[str, ...]:
    return (
        *_lookup_sort_key(value.lookup),
        value.target_source_key,
        value.target_title,
        value.target_section_key or "",
    )


def resolved_projection_fingerprint(document: ParsedExternalSourceDocument) -> str:
    """Hash only resolution facts capable of changing this document's output."""

    projection = [
        (
            occurrence.ordinal,
            occurrence.relation,
            occurrence.resolution_status,
            occurrence.target.source if occurrence.target is not None else None,
            occurrence.target.article if occurrence.target is not None else None,
            occurrence.target.title if occurrence.target is not None else None,
            occurrence.target.section_key if occurrence.target is not None else None,
        )
        for occurrence in document.link_occurrences
    ]
    return sha256(
        json.dumps(
            projection,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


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
    value = {
        "source": reference.source,
        "article": reference.article,
        "title": reference.title,
    }
    if reference.section_key is not None:
        value["section_key"] = reference.section_key
    return value


def hydrate_reference_rows(value: object) -> tuple[ExternalSourceReference, ...]:
    """Validate trusted persisted reference JSON without partial-row salvage."""

    if type(value) is not list:
        raise ValueError("persisted external-source references must be a list")
    references: list[ExternalSourceReference] = []
    required = {"source", "article", "title"}
    allowed = required | {"section_key"}
    for index, item in enumerate(value):
        if type(item) is not dict or set(item) not in (required, allowed):
            raise ValueError(
                f"persisted external-source reference {index} has invalid fields"
            )
        source = item["source"]
        article = item["article"]
        title = item["title"]
        section_key = item.get("section_key")
        if (
            type(source) is not str
            or source not in {"nlab", "stacks", "wikipedia"}
            or type(article) is not str
            or type(title) is not str
            or ("section_key" in item and type(section_key) is not str)
        ):
            raise ValueError(
                f"persisted external-source reference {index} has invalid values"
            )
        references.append(
            ExternalSourceReference(
                source=source,  # type: ignore[arg-type]
                article=article,
                title=title,
                section_key=section_key,
            )
        )
    return tuple(references)


def _extract_markdown_occurrences(
    text: str,
    *,
    default_source: str,
    include_wiki: bool,
) -> tuple[ExternalSourceLinkOccurrence, ...]:
    candidates = _admitted_markdown_occurrence_candidates(
        text,
        default_source=default_source,
        include_wiki=include_wiki,
    )
    return tuple(
        ExternalSourceLinkOccurrence(
            ordinal=ordinal,
            start_offset=start,
            end_offset=end,
            syntax=syntax,
            relation=relation,  # type: ignore[arg-type]
            raw_target=raw_target,
            display_text=display,
            fragment=fragment,
            self_document=self_document,
            resolution_status="external" if relation == "external" else "unresolved",
        )
        for ordinal, (
            start,
            end,
            syntax,
            relation,
            raw_target,
            display,
            fragment,
            self_document,
        ) in enumerate(candidates)
    )


def _admitted_markdown_occurrence_candidates(
    text: str,
    *,
    default_source: str,
    include_wiki: bool,
) -> tuple[tuple[int, int, str, str, str, str, str | None, bool], ...]:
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
    for start, end, label, target in _html_links(text):
        if _position_in_spans(start, ignored_spans):
            continue
        candidates.append(
            (
                start,
                end,
                "html_anchor",
                _url_relation(target, default_source),
                target,
                _HTML_TAG_RE.sub("", label).strip(),
            )
        )
    admitted: list[tuple[int, int, str, str, str, str, str | None, bool]] = []
    last_end = -1
    for start, end, syntax, relation, raw_target, display in sorted(candidates):
        if start < last_end or not raw_target.strip():
            continue
        raw_target = raw_target.strip()
        target, fragment = _split_fragment(raw_target)
        self_document = relation == "reference" and not target and fragment is not None
        if not target and not self_document:
            continue
        admitted.append(
            (
                start,
                end,
                syntax,
                relation,
                raw_target if self_document else target,
                (display or target).strip(),
                fragment,
                self_document,
            )
        )
        last_end = end
    return tuple(admitted)


def _html_links(text: str) -> tuple[tuple[int, int, str, str], ...]:
    """Return anchors with one exact, unambiguous href attribute."""

    links: list[tuple[int, int, str, str]] = []
    position = 0
    while (anchor := _HTML_ANCHOR_OPEN_RE.search(text, position)) is not None:
        closing = _HTML_ANCHOR_END_RE.search(text, anchor.end())
        if closing is None:
            break
        position = closing.end()
        attributes = anchor.group("attributes")
        attribute_position = 0
        href: str | None = None
        malformed = False
        while attribute_position < len(attributes):
            attribute = _HTML_ATTRIBUTE_RE.match(attributes, attribute_position)
            if attribute is None:
                malformed = True
                break
            attribute_position = attribute.end()
            if attribute.group("name").casefold() != "href":
                continue
            value = next(
                (
                    candidate
                    for name in ("double_value", "single_value", "unquoted_value")
                    if (candidate := attribute.group(name)) is not None
                ),
                None,
            )
            if value is None or href is not None:
                malformed = True
                break
            href = value
        if not malformed and href is not None:
            links.append(
                (
                    anchor.start(),
                    closing.end(),
                    text[anchor.end() : closing.start()],
                    href,
                )
            )
    return tuple(links)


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
    document: ParsedExternalSourceDocument,
    occurrence: ExternalSourceLinkOccurrence,
) -> tuple[str, str]:
    if occurrence.syntax == "stacks_ref":
        return "stacks", occurrence.raw_target
    if occurrence.self_document:
        return document.source, document.title
    identity = _local_target_identity(occurrence.raw_target, document.source)
    return identity or (document.source, occurrence.raw_target)


def _url_relation(target: str, default_source: str) -> str:
    return (
        "reference"
        if _local_target_identity(target, default_source) is not None
        else "external"
    )


def _local_target_identity(target: str, default_source: str) -> tuple[str, str] | None:
    """Return an admitted local identity, or reject the URL as external."""

    if target.startswith("#") and "#" not in target[1:]:
        return default_source, target
    try:
        parsed = urlparse(target)
        hostname = parsed.hostname.casefold() if parsed.hostname is not None else None
        _ = parsed.port
    except ValueError:
        return None
    if parsed.scheme and parsed.scheme.casefold() not in {"http", "https"}:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None

    source: str | None = None
    if parsed.netloc:
        if hostname is None:
            return None
        if _host_is(hostname, "ncatlab.org"):
            source = "nlab"
        elif _host_is(hostname, "wikipedia.org"):
            source = "wikipedia"
        elif _host_is(hostname, "stacks.math.columbia.edu"):
            source = "stacks"
    elif not parsed.scheme:
        source = default_source
    if source is None:
        return None

    path = unquote(parsed.path)
    if source == "nlab" and path.startswith("/nlab/show/"):
        return source, path.removeprefix("/nlab/show/").replace("+", " ")
    if source == "wikipedia" and path.startswith("/wiki/"):
        return source, path.removeprefix("/wiki/")
    if source == "wikipedia" and not parsed.scheme and hostname is None:
        # Parsoid and Kiwix both emit article-relative links such as ./Group.
        try:
            return source, required_wikipedia_article_path(path.removeprefix("./"))
        except ValueError:
            return None
    if source == "stacks" and path.startswith("/tag/"):
        return source, path.removeprefix("/tag/").strip("/")
    return None


def _host_is(hostname: str, domain: str) -> bool:
    return hostname == domain or hostname.endswith(f".{domain}")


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
        target = _markdown_destination(text[match.end() : cursor - 1])
        if target is not None:
            links.append((match.start(), cursor, match.group("label"), target))
    return tuple(links)


def _markdown_destination(value: str) -> str | None:
    value = value.strip()
    if not value:
        return None
    depth = 0
    escaped = False
    for index, character in enumerate(value):
        if escaped:
            escaped = False
            continue
        if character == "\\":
            escaped = True
            continue
        if character == "(":
            depth += 1
            continue
        if character == ")":
            if depth == 0:
                return None
            depth -= 1
            continue
        if character.isspace() and depth == 0:
            destination = value[:index]
            title = value[index:].strip()
            if destination and _is_quoted_markdown_title(title):
                return destination
            return None
    return value if depth == 0 and not any(c.isspace() for c in value) else None


def _is_quoted_markdown_title(value: str) -> bool:
    if len(value) < 2 or value[0] not in {'"', "'"}:
        return False
    quote = value[0]
    escaped = False
    for index, character in enumerate(value[1:], start=1):
        if escaped:
            escaped = False
            continue
        if character == "\\":
            escaped = True
            continue
        if character == quote:
            return index == len(value) - 1
    return False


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
    "extract_nlab_redirect_aliases",
    "extract_stacks_link_occurrences",
    "extract_wikipedia_link_occurrences",
    "hydrate_reference_rows",
    "occurrence_reference_dict",
    "render_model_text",
    "resolved_projection_fingerprint",
    "resolve_document_links",
    "exact_catalog_identity",
    "normalized_catalog_identity",
]
