"""Network-neutral contracts for arXiv paper discovery and HTML reading.

This module deliberately accepts no URLs at its public read boundary.  It owns
the small, exact-version identity admitted by the research tools, Atom parsing,
and the deterministic HTML-to-Markdown projection.  Network policy belongs to
``app.arxiv.research``.
"""

from __future__ import annotations

from base64 import urlsafe_b64decode, urlsafe_b64encode
from dataclasses import dataclass
from datetime import UTC, date, datetime
from enum import StrEnum
from html import escape, unescape
from html.parser import HTMLParser
import json
import re
from typing import Final
from urllib.parse import urlsplit
import xml.etree.ElementTree as ET

from .acquisition import parse_atom_entry_identifier, parse_atom_xml
from .contracts import ArxivTransportError
from .identifier import InvalidArxivIdentifierError, normalize_arxiv_identifier


ARXIV_SEARCH_MAX_RESULTS: Final = 20
ARXIV_QUERY_MAX_CHARS: Final = 512
ARXIV_FILTER_MAX_COUNT: Final = 8
ARXIV_READ_MAX_CHARS: Final = 20_000

_ATOM = "http://www.w3.org/2005/Atom"
_ARXIV = "http://arxiv.org/schemas/atom"
_CATEGORY_RE = re.compile(r"[A-Za-z][A-Za-z0-9.-]{0,31}")
_SECTION_ID_RE = re.compile(r"(?:lead|section-[1-9]\d{0,3})")
_XML_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*(?::[A-Za-z_][A-Za-z0-9_.-]*)?")
_TEX_ENCODINGS = frozenset(
    {"application/tex", "application/x-tex", "application/x-latex", "text/x-tex"}
)


class ArxivResearchContractError(ValueError):
    """A caller supplied data outside the arXiv research contract."""


class ArxivAtomParseError(ArxivResearchContractError):
    """The upstream Atom payload cannot form trustworthy search results."""


class ArxivHtmlConversionError(ArxivResearchContractError):
    """The selected renderer payload cannot form readable Markdown."""


class ArxivRenderer(StrEnum):
    official = "official"
    ar5iv = "ar5iv"


class HtmlAvailability(StrEnum):
    """Metadata search cannot infer renderer availability without extra fetches."""

    unknown = "unknown"
    available = "available"
    unavailable = "unavailable"


@dataclass(frozen=True, slots=True)
class ArxivSearchQuery:
    """A bounded search whose values are escaped into arXiv query fields."""

    query: str
    authors: tuple[str, ...] = ()
    categories: tuple[str, ...] = ()
    submitted_from: date | None = None
    submitted_until: date | None = None
    limit: int = 5

    def __post_init__(self) -> None:
        query = _one_line(self.query)
        if not query or len(query) > ARXIV_QUERY_MAX_CHARS:
            raise ArxivResearchContractError(
                f"query must contain 1 to {ARXIV_QUERY_MAX_CHARS} characters"
            )
        if (
            type(self.limit) is not int
            or not 1 <= self.limit <= ARXIV_SEARCH_MAX_RESULTS
        ):
            raise ArxivResearchContractError(
                f"limit must be between 1 and {ARXIV_SEARCH_MAX_RESULTS}"
            )
        if len(self.authors) > ARXIV_FILTER_MAX_COUNT:
            raise ArxivResearchContractError("too many author filters")
        if len(self.categories) > ARXIV_FILTER_MAX_COUNT:
            raise ArxivResearchContractError("too many category filters")
        authors = tuple(_one_line(value) for value in self.authors)
        if any(not value or len(value) > 160 for value in authors):
            raise ArxivResearchContractError(
                "author filters must be non-empty and bounded"
            )
        categories = tuple(value.strip() for value in self.categories)
        if any(_CATEGORY_RE.fullmatch(value) is None for value in categories):
            raise ArxivResearchContractError("invalid arXiv category filter")
        if (
            self.submitted_from is not None
            and self.submitted_until is not None
            and self.submitted_from > self.submitted_until
        ):
            raise ArxivResearchContractError("submitted date range is reversed")
        object.__setattr__(self, "query", query)
        object.__setattr__(self, "authors", authors)
        object.__setattr__(self, "categories", categories)

    def api_params(self) -> tuple[tuple[str, str], ...]:
        """Return deterministic official API parameters in relevance order."""

        clauses = [f'all:"{_escape_query_phrase(self.query)}"']
        clauses.extend(
            f'au:"{_escape_query_phrase(author)}"' for author in self.authors
        )
        clauses.extend(f"cat:{category}" for category in self.categories)
        if self.submitted_from is not None or self.submitted_until is not None:
            lower = (
                _date_bound(self.submitted_from, end=False)
                if self.submitted_from
                else "000000000000"
            )
            upper = (
                _date_bound(self.submitted_until, end=True)
                if self.submitted_until
                else "999999999999"
            )
            clauses.append(f"submittedDate:[{lower} TO {upper}]")
        return (
            ("search_query", " AND ".join(clauses)),
            ("start", "0"),
            ("max_results", str(self.limit)),
            ("sortBy", "relevance"),
            ("sortOrder", "descending"),
        )


@dataclass(frozen=True, slots=True)
class ArxivMetadataResult:
    versioned_arxiv_id: str
    title: str
    authors: tuple[str, ...]
    abstract: str
    categories: tuple[str, ...]
    published: datetime
    updated: datetime
    canonical_abstract_url: str
    html_availability: HtmlAvailability = HtmlAvailability.unknown

    def __post_init__(self) -> None:
        exact = admit_versioned_arxiv_id(self.versioned_arxiv_id)
        if exact != self.versioned_arxiv_id:
            raise ArxivResearchContractError("arXiv result identity is not canonical")
        expected_url = f"https://arxiv.org/abs/{exact}"
        if self.canonical_abstract_url != expected_url:
            raise ArxivResearchContractError("arXiv result URL disagrees with identity")
        if not self.title or not self.authors or not self.abstract:
            raise ArxivResearchContractError("arXiv result lacks required metadata")
        if self.published.tzinfo is None or self.updated.tzinfo is None:
            raise ArxivResearchContractError("arXiv dates must be timezone-aware")


@dataclass(frozen=True, slots=True)
class ArxivSection:
    section_id: str
    title: str
    markdown: str

    def __post_init__(self) -> None:
        if _SECTION_ID_RE.fullmatch(self.section_id) is None:
            raise ArxivHtmlConversionError("invalid generated section identity")
        if not self.title or not self.markdown:
            raise ArxivHtmlConversionError("generated section is empty")


@dataclass(frozen=True, slots=True)
class ConvertedArxivDocument:
    versioned_arxiv_id: str
    renderer: ArxivRenderer
    title: str
    sections: tuple[ArxivSection, ...]

    def __post_init__(self) -> None:
        admit_versioned_arxiv_id(self.versioned_arxiv_id)
        if not self.title or not self.sections:
            raise ArxivHtmlConversionError("converted arXiv document is empty")


@dataclass(frozen=True, slots=True)
class ArxivReadWindow:
    versioned_arxiv_id: str
    title: str
    canonical_abstract_url: str
    renderer: ArxivRenderer
    section_id: str
    section_title: str
    content: str
    next_cursor: str | None
    sections: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class ArxivReadCursor:
    """Admitted continuation facts, never an upstream fetch target."""

    versioned_arxiv_id: str
    renderer: ArxivRenderer
    section_id: str
    offset: int


def admit_versioned_arxiv_id(value: str) -> str:
    """Admit only a canonical bare arXiv ID carrying an explicit version."""

    if not isinstance(value, str) or value != value.strip():
        raise ArxivResearchContractError("arXiv ID must be a canonical bare ID")
    if "://" in value or value.lower().startswith("arxiv:"):
        raise ArxivResearchContractError("arXiv read does not accept URLs or prefixes")
    try:
        identifier = normalize_arxiv_identifier(value)
    except (InvalidArxivIdentifierError, ValueError) as exc:
        raise ArxivResearchContractError("invalid arXiv ID") from exc
    if identifier.requested_version is None:
        raise ArxivResearchContractError("arXiv read requires an explicit version")
    if identifier.requested_id != value:
        raise ArxivResearchContractError("arXiv ID is not canonical")
    return identifier.requested_id


def admit_arxiv_read_cursor(cursor: str, *, versioned_arxiv_id: str) -> ArxivReadCursor:
    """Decode one structurally bounded cursor for an already selected paper."""

    exact_id = admit_versioned_arxiv_id(versioned_arxiv_id)
    if not isinstance(cursor, str) or not cursor or len(cursor) > 512:
        raise ArxivResearchContractError("invalid arXiv cursor")
    try:
        padding = "=" * (-len(cursor) % 4)
        decoded = urlsafe_b64decode(cursor + padding)
        if urlsafe_b64encode(decoded).decode().rstrip("=") != cursor:
            raise ValueError("non-canonical cursor encoding")
        value = json.loads(decoded)
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ArxivResearchContractError("invalid arXiv cursor") from exc
    if (
        not isinstance(value, list)
        or len(value) != 5
        or type(value[0]) is not int
        or value[0] != 1
        or not isinstance(value[1], str)
        or not isinstance(value[2], str)
        or not isinstance(value[3], str)
        or _SECTION_ID_RE.fullmatch(value[3]) is None
        or type(value[4]) is not int
        or value[4] < 0
    ):
        raise ArxivResearchContractError("invalid arXiv cursor")
    try:
        cursor_id = admit_versioned_arxiv_id(value[1])
        renderer = ArxivRenderer(value[2])
    except (ArxivResearchContractError, ValueError) as exc:
        raise ArxivResearchContractError("invalid arXiv cursor") from exc
    if cursor_id != exact_id:
        raise ArxivResearchContractError("arXiv cursor belongs to another paper")
    return ArxivReadCursor(
        versioned_arxiv_id=cursor_id,
        renderer=renderer,
        section_id=value[3],
        offset=value[4],
    )


def parse_arxiv_atom(payload: bytes, *, limit: int) -> tuple[ArxivMetadataResult, ...]:
    """Parse a bounded official Atom response without trusting link identities."""

    if type(limit) is not int or not 1 <= limit <= ARXIV_SEARCH_MAX_RESULTS:
        raise ArxivResearchContractError("invalid Atom result limit")
    try:
        root = parse_atom_xml(payload)
    except ArxivTransportError as exc:
        raise ArxivAtomParseError("malformed arXiv Atom feed") from exc
    if root.tag != f"{{{_ATOM}}}feed":
        raise ArxivAtomParseError("unexpected arXiv Atom root")
    results: list[ArxivMetadataResult] = []
    seen: set[str] = set()
    for entry in root.findall(f"{{{_ATOM}}}entry"):
        if len(results) >= limit:
            break
        result = _parse_atom_entry(entry)
        if result.versioned_arxiv_id in seen:
            continue
        seen.add(result.versioned_arxiv_id)
        results.append(result)
    return tuple(results)


def convert_arxiv_html(
    payload: bytes,
    *,
    versioned_arxiv_id: str,
    renderer: ArxivRenderer,
) -> ConvertedArxivDocument:
    """Convert renderer HTML while preferring exact TeX over generic DOM text."""

    exact_id = admit_versioned_arxiv_id(versioned_arxiv_id)
    try:
        document = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ArxivHtmlConversionError("arXiv HTML is not UTF-8") from exc
    parser = _ArxivMarkdownParser()
    try:
        parser.feed(document)
        parser.close()
        title, markdown = parser.result()
    except (AssertionError, ValueError) as exc:
        raise ArxivHtmlConversionError("arXiv HTML conversion failed") from exc
    sections = _markdown_sections(markdown, title=title)
    return ConvertedArxivDocument(
        versioned_arxiv_id=exact_id,
        renderer=renderer,
        title=title,
        sections=sections,
    )


def read_arxiv_window(
    document: ConvertedArxivDocument,
    *,
    section_id: str | None = None,
    cursor: str | None = None,
    max_chars: int = 8_000,
) -> ArxivReadWindow:
    """Read one identity-bound section window with an opaque continuation."""

    if type(max_chars) is not int or not 1 <= max_chars <= ARXIV_READ_MAX_CHARS:
        raise ArxivResearchContractError(
            f"max_chars must be between 1 and {ARXIV_READ_MAX_CHARS}"
        )
    if section_id is not None and cursor is not None:
        raise ArxivResearchContractError("section_id and cursor are mutually exclusive")
    offset = 0
    if cursor is not None:
        continuation = admit_arxiv_read_cursor(
            cursor,
            versioned_arxiv_id=document.versioned_arxiv_id,
        )
        if continuation.renderer is not document.renderer:
            raise ArxivResearchContractError("arXiv cursor belongs to another renderer")
        selected_id, offset = continuation.section_id, continuation.offset
    else:
        selected_id = section_id or document.sections[0].section_id
    section = next(
        (item for item in document.sections if item.section_id == selected_id),
        None,
    )
    if section is None:
        raise ArxivResearchContractError("unknown arXiv section")
    if offset < 0 or offset >= len(section.markdown):
        raise ArxivResearchContractError("arXiv cursor is outside its section")
    end = _window_end(section.markdown, offset=offset, max_chars=max_chars)
    content = section.markdown[offset:end]
    next_cursor = (
        _encode_cursor(document=document, section_id=selected_id, offset=end)
        if end < len(section.markdown)
        else None
    )
    return ArxivReadWindow(
        versioned_arxiv_id=document.versioned_arxiv_id,
        title=document.title,
        canonical_abstract_url=(f"https://arxiv.org/abs/{document.versioned_arxiv_id}"),
        renderer=document.renderer,
        section_id=section.section_id,
        section_title=section.title,
        content=content,
        next_cursor=next_cursor,
        sections=tuple((item.section_id, item.title) for item in document.sections),
    )


def renderer_url(renderer: ArxivRenderer, versioned_arxiv_id: str) -> str:
    """Construct the only renderer URLs the application may request."""

    exact_id = admit_versioned_arxiv_id(versioned_arxiv_id)
    if renderer is ArxivRenderer.official:
        return f"https://arxiv.org/html/{exact_id}"
    return f"https://ar5iv.labs.arxiv.org/html/{exact_id}"


def _parse_atom_entry(entry: ET.Element) -> ArxivMetadataResult:
    identity_text = _required_text(entry, "id")
    try:
        parsed = urlsplit(identity_text)
    except ValueError as exc:
        raise ArxivAtomParseError("malformed Atom entry identity") from exc
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.hostname
        not in {
            "arxiv.org",
            "www.arxiv.org",
            "export.arxiv.org",
        }
        or not parsed.path.startswith("/abs/")
        or parsed.query
        or parsed.fragment
    ):
        raise ArxivAtomParseError("untrusted Atom entry identity")
    try:
        identifier = parse_atom_entry_identifier(entry)
        exact_id = admit_versioned_arxiv_id(identifier.requested_id)
    except (ArxivResearchContractError, ArxivTransportError) as exc:
        raise ArxivAtomParseError("Atom entry is not exact-versioned") from exc
    authors = tuple(
        value
        for author in entry.findall(f"{{{_ATOM}}}author")
        if (value := _optional_text(author, "name"))
    )
    categories = tuple(
        dict.fromkeys(
            term
            for category in entry.findall(f"{{{_ATOM}}}category")
            if (term := _one_line(category.get("term") or ""))
        )
    )
    try:
        published = _parse_datetime(_required_text(entry, "published"))
        updated = _parse_datetime(_required_text(entry, "updated"))
        return ArxivMetadataResult(
            versioned_arxiv_id=exact_id,
            title=_required_text(entry, "title"),
            authors=authors,
            abstract=_required_text(entry, "summary"),
            categories=categories,
            published=published,
            updated=updated,
            canonical_abstract_url=f"https://arxiv.org/abs/{exact_id}",
        )
    except ArxivResearchContractError:
        raise
    except ValueError as exc:
        raise ArxivAtomParseError("malformed Atom entry metadata") from exc


def _required_text(parent: ET.Element, local_name: str) -> str:
    value = _optional_text(parent, local_name)
    if value is None:
        raise ArxivAtomParseError(f"Atom entry lacks {local_name}")
    return value


def _optional_text(parent: ET.Element, local_name: str) -> str | None:
    value = _one_line(parent.findtext(f"{{{_ATOM}}}{local_name}") or "")
    return value or None


def _parse_datetime(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ArxivAtomParseError("invalid Atom datetime") from exc
    if parsed.tzinfo is None:
        raise ArxivAtomParseError("Atom datetime lacks timezone")
    return parsed.astimezone(UTC)


def _one_line(value: str) -> str:
    return " ".join(value.split())


def _escape_query_phrase(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _date_bound(value: date, *, end: bool) -> str:
    return value.strftime("%Y%m%d") + ("2359" if end else "0000")


@dataclass(slots=True)
class _MathCapture:
    depth: int
    display: bool
    raw: list[str]
    annotation_depth: int | None = None
    annotation: list[str] | None = None
    has_presentation_content: bool = False


class _ArxivMarkdownParser(HTMLParser):
    """Small structural converter specialized for arXiv/LaTeXML HTML."""

    _SKIPPED = frozenset({"script", "style", "noscript", "svg", "nav", "footer"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.parts: list[str] = []
        self.title_parts: list[str] = []
        self.in_head = False
        self.in_title = False
        self.skip_depth = 0
        self.math: _MathCapture | None = None
        self.link_stack: list[str | None] = []
        self.has_substantive_content = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attributes = {name.lower(): value for name, value in attrs}
        if self.math is not None:
            self.math.depth += 1
            self.math.raw.append(_serialize_xml_start_tag(tag, attrs))
            if tag == "annotation" and (
                (attributes.get("encoding") or "").lower() in _TEX_ENCODINGS
            ):
                self.math.annotation_depth = self.math.depth
                self.math.annotation = []
            return
        if self.skip_depth:
            self.skip_depth += 1
            return
        if tag == "title":
            self.in_title = True
            return
        if tag == "head":
            self.in_head = True
            return
        if self.in_head:
            return
        if tag in self._SKIPPED or (
            tag == "header" and "ltx_page_header" in (attributes.get("class") or "")
        ):
            self.skip_depth = 1
            return
        if tag == "math":
            self.math = _MathCapture(
                depth=1,
                display=(attributes.get("display") == "block"),
                raw=[_serialize_xml_start_tag(tag, attrs)],
            )
            return
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self._break(2)
            self.parts.append("#" * int(tag[1]) + " ")
        elif tag in {"p", "div", "section", "article", "main", "blockquote", "pre"}:
            self._break(2)
            if tag == "blockquote":
                self.parts.append("> ")
            elif tag == "pre":
                self.parts.append("```\n")
        elif tag == "br":
            self._break(1)
        elif tag == "li":
            self._break(1)
            self.parts.append("- ")
        elif tag in {"strong", "b"}:
            self.parts.append("**")
        elif tag in {"em", "i"}:
            self.parts.append("*")
        elif tag == "code":
            self.parts.append("`")
        elif tag == "a":
            self.parts.append("[")
            self.link_stack.append(_safe_href(attributes.get("href")))

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if self.math is not None:
            self.math.raw.append(
                _serialize_xml_start_tag(tag, attrs, self_closing=True)
            )
            if tag == "mglyph":
                self.math.has_presentation_content = True
            return

        self.handle_starttag(tag, attrs)
        if tag == "math" and self.math is not None and self.math.depth == 1:
            capture = self.math
            capture.raw[0] = _serialize_xml_start_tag(tag, attrs, self_closing=True)
            self.math = None
            self._append_math(capture)
            return
        self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if self.math is not None:
            capture = self.math
            if capture.annotation_depth == capture.depth and tag == "annotation":
                capture.annotation_depth = None
            capture.raw.append(f"</{tag}>")
            capture.depth -= 1
            if capture.depth == 0:
                self.math = None
                self._append_math(capture)
            return
        if self.skip_depth:
            self.skip_depth -= 1
            return
        if tag == "title":
            self.in_title = False
            return
        if tag == "head":
            self.in_head = False
            return
        if self.in_head:
            return
        if tag in {
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
            "p",
            "div",
            "section",
            "article",
            "main",
            "blockquote",
            "li",
        }:
            self._break(2 if tag != "li" else 1)
        elif tag == "pre":
            self.parts.append("\n```\n\n")
        elif tag in {"strong", "b"}:
            self.parts.append("**")
        elif tag in {"em", "i"}:
            self.parts.append("*")
        elif tag == "code":
            self.parts.append("`")
        elif tag == "a":
            href = self.link_stack.pop() if self.link_stack else None
            self.parts.append(f"]({href})" if href else "]")

    def handle_data(self, data: str) -> None:
        if self.math is not None:
            self.math.raw.append(escape(data))
            if (
                self.math.annotation is not None
                and self.math.annotation_depth is not None
            ):
                self.math.annotation.append(data)
            elif data.strip():
                self.math.has_presentation_content = True
            return
        if self.skip_depth:
            return
        if self.in_title:
            self.title_parts.append(data)
            return
        if self.in_head:
            return
        if data:
            self.parts.append(data)
            if data.strip():
                self.has_substantive_content = True

    def handle_entityref(self, name: str) -> None:
        self.handle_data(unescape(f"&{name};"))

    def handle_charref(self, name: str) -> None:
        self.handle_data(unescape(f"&#{name};"))

    def result(self) -> tuple[str, str]:
        if self.math is not None or self.skip_depth or self.in_head or self.in_title:
            raise ValueError("unclosed arXiv HTML structure")
        title = _one_line("".join(self.title_parts))
        markdown = _normalize_markdown("".join(self.parts))
        if not title:
            title = _first_heading(markdown) or "arXiv paper"
        if not markdown or not self.has_substantive_content:
            raise ValueError("empty arXiv HTML")
        return title, markdown

    def _append_math(self, capture: _MathCapture) -> None:
        rendered, substantive = _render_math(capture)
        self.parts.append(rendered)
        if substantive:
            self.has_substantive_content = True

    def _break(self, count: int) -> None:
        suffix = "\n" * count
        current = "".join(self.parts[-2:])
        missing = count - len(current) + len(current.rstrip("\n"))
        if missing > 0:
            self.parts.append(suffix[-missing:])


def _render_math(capture: _MathCapture) -> tuple[str, bool]:
    annotation = "".join(capture.annotation or [])
    if annotation.strip():
        exact = _unwrap_tex_delimiters(annotation.strip())
        if exact.strip():
            rendered = f"$${exact}$$" if capture.display else f"${exact}$"
            return rendered, True
    mathml = "".join(capture.raw)
    try:
        ET.fromstring(mathml)
    except ET.ParseError as exc:
        raise ValueError("invalid retained MathML") from exc
    return mathml, capture.has_presentation_content


def _unwrap_tex_delimiters(value: str) -> str:
    for opening, closing in (
        ("$$", "$$"),
        ("\\[", "\\]"),
        ("\\(", "\\)"),
        ("$", "$"),
    ):
        if (
            value.startswith(opening)
            and value.endswith(closing)
            and len(value) >= (len(opening) + len(closing))
        ):
            return value[len(opening) : -len(closing)]
    return value


def _serialize_xml_start_tag(
    tag: str,
    attrs: list[tuple[str, str | None]],
    *,
    self_closing: bool = False,
) -> str:
    if _XML_NAME_RE.fullmatch(tag) is None:
        raise ValueError("invalid MathML element name")
    serialized = [f"<{tag}"]
    for name, value in attrs:
        if _XML_NAME_RE.fullmatch(name) is None:
            raise ValueError("invalid MathML attribute name")
        serialized.append(f' {name}="{escape(value or "", quote=True)}"')
    serialized.append(" />" if self_closing else ">")
    return "".join(serialized)


def _safe_href(value: str | None) -> str | None:
    if not value:
        return None
    try:
        parsed = urlsplit(value)
    except ValueError:
        return None
    if parsed.scheme in {"http", "https"} or (
        not parsed.scheme and not value.startswith("//")
    ):
        return value.replace(" ", "%20")
    return None


def _normalize_markdown(value: str) -> str:
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = re.sub(r"[ \t]+\n", "\n", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def _first_heading(markdown: str) -> str | None:
    match = re.search(r"(?m)^#{1,6}\s+(.+)$", markdown)
    return _one_line(match.group(1)) if match else None


def _markdown_sections(markdown: str, *, title: str) -> tuple[ArxivSection, ...]:
    matches = list(re.finditer(r"(?m)^(#{1,6})\s+(.+?)\s*$", markdown))
    generated: list[ArxivSection] = []
    lead_end = matches[0].start() if matches else len(markdown)
    lead = markdown[:lead_end].strip()
    if lead:
        generated.append(ArxivSection("lead", "Overview", lead))
    for index, match in enumerate(matches, start=1):
        end = matches[index].start() if index < len(matches) else len(markdown)
        content = markdown[match.start() : end].strip()
        if content:
            generated.append(
                ArxivSection(
                    f"section-{index}",
                    _one_line(match.group(2)),
                    content,
                )
            )
    if not generated:
        generated.append(ArxivSection("lead", title, markdown))
    return tuple(generated)


def _window_end(text: str, *, offset: int, max_chars: int) -> int:
    hard_end = min(len(text), offset + max_chars)
    if hard_end == len(text):
        return hard_end
    paragraph = text.rfind("\n\n", offset + 1, hard_end + 1)
    if paragraph > offset:
        return paragraph
    newline = text.rfind("\n", offset + 1, hard_end + 1)
    return newline if newline > offset else hard_end


def _encode_cursor(
    *, document: ConvertedArxivDocument, section_id: str, offset: int
) -> str:
    payload = json.dumps(
        [1, document.versioned_arxiv_id, document.renderer.value, section_id, offset],
        separators=(",", ":"),
    ).encode()
    return urlsafe_b64encode(payload).decode().rstrip("=")


__all__ = [
    "ARXIV_QUERY_MAX_CHARS",
    "ARXIV_READ_MAX_CHARS",
    "ARXIV_SEARCH_MAX_RESULTS",
    "ArxivAtomParseError",
    "ArxivHtmlConversionError",
    "ArxivMetadataResult",
    "ArxivReadCursor",
    "ArxivReadWindow",
    "ArxivRenderer",
    "ArxivResearchContractError",
    "ArxivSearchQuery",
    "ConvertedArxivDocument",
    "HtmlAvailability",
    "admit_arxiv_read_cursor",
    "admit_versioned_arxiv_id",
    "convert_arxiv_html",
    "parse_arxiv_atom",
    "read_arxiv_window",
    "renderer_url",
]
