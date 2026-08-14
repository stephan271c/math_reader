"""Offline Wikipedia search and bounded reading over a Kiwix ZIM archive."""

from __future__ import annotations

from base64 import urlsafe_b64decode, urlsafe_b64encode
from dataclasses import dataclass
import importlib
import json
from pathlib import Path, PurePosixPath
import re
from threading import RLock
from typing import Any, Final, Literal, Protocol, runtime_checkable
from urllib.parse import quote, unquote_to_bytes

from app.external_sources.html_markdown import (
    MarkdownDocument,
    MarkdownSection,
    html_to_markdown,
)


WIKIPEDIA_SOURCE: Final = "wikipedia"
_ARTICLE_PREFIX: Final = "wikipedia:"
_SECTION_PREFIX: Final = "wikipedia-section:"
_CURSOR_PREFIX: Final = "wikipedia-cursor:"
_TOKEN_VERSION: Final = 1
_WINDOW_HARD_MAX_CHARS: Final = 64_000
_WORD_RE: Final = re.compile(r"[\w-]+", re.UNICODE)
_HANDLE_TOKEN_RE: Final = re.compile(r"[A-Za-z0-9_-]+")
_LEGACY_ZIM_NAMESPACE_RE: Final = re.compile(r"^[A-Z]/")


class WikipediaZimError(RuntimeError):
    """Base error for the local Wikipedia adapter."""


class WikipediaZimUnavailableError(WikipediaZimError):
    """The configured ZIM reader or archive is unavailable."""


class WikipediaHandleError(ValueError):
    """A model-supplied article, section, or cursor handle is invalid."""


@dataclass(frozen=True, slots=True)
class ZimSearchHit:
    path: str
    title: str


@dataclass(frozen=True, slots=True)
class ZimArticle:
    path: str
    title: str
    html: str


@runtime_checkable
class WikipediaZimBackend(Protocol):
    """Dependency-neutral boundary around a searchable ZIM reader."""

    def search(self, query: str, *, limit: int) -> tuple[ZimSearchHit, ...]: ...

    def get_article(self, path: str) -> ZimArticle: ...


@runtime_checkable
class WikipediaExternalSourceAdapter(Protocol):
    """Search/fetch surface consumed by the federated external-source service."""

    def search(
        self, query: str, *, limit: int = 5
    ) -> tuple[WikipediaSearchResult, ...]: ...

    def fetch(
        self,
        article_id: str,
        *,
        section_id: str | None = None,
        cursor: str | None = None,
        max_chars: int = 8_000,
    ) -> WikipediaFetchResult: ...


@dataclass(frozen=True, slots=True)
class WikipediaSearchResult:
    article_id: str
    title: str
    chunk: str
    article_path: str
    canonical_url: str


@dataclass(frozen=True, slots=True)
class WikipediaSectionLink:
    section_id: str
    title: str


@dataclass(frozen=True, slots=True)
class WikipediaFetchResult:
    article_id: str
    title: str
    content: str
    next_cursor: str | None
    sections: tuple[WikipediaSectionLink, ...]
    article_path: str
    canonical_url: str


class WikipediaZimAdapter:
    """Search and fetch exact text from one local mathematics Wikipedia ZIM."""

    def __init__(
        self,
        backend: WikipediaZimBackend,
        *,
        max_search_results: int = 10,
        search_chunk_chars: int = 4_000,
        max_fetch_chars: int = 12_000,
        max_sections: int = 100,
        window_hard_max_chars: int = _WINDOW_HARD_MAX_CHARS,
    ) -> None:
        if max_search_results < 1 or search_chunk_chars < 1 or max_fetch_chars < 1:
            raise ValueError("Wikipedia result and character bounds must be positive.")
        if max_sections < 1:
            raise ValueError("Wikipedia section bound must be positive.")
        if window_hard_max_chars < max(search_chunk_chars, max_fetch_chars):
            raise ValueError(
                "Wikipedia hard window bound must cover configured soft bounds."
            )
        self._backend = backend
        self._max_search_results = max_search_results
        self._search_chunk_chars = search_chunk_chars
        self._max_fetch_chars = max_fetch_chars
        self._max_sections = max_sections
        self._window_hard_max_chars = window_hard_max_chars

    def search(
        self, query: str, *, limit: int = 5
    ) -> tuple[WikipediaSearchResult, ...]:
        normalized_query = _required_query(query)
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("Wikipedia search limit must be a positive integer.")
        admitted_limit = min(limit, self._max_search_results)
        hits = self._backend.search(normalized_query, limit=admitted_limit * 3)
        results: list[WikipediaSearchResult] = []
        seen_paths: set[str] = set()
        for hit in hits:
            article = self._backend.get_article(_required_article_path(hit.path))
            path = _required_article_path(article.path)
            if path in seen_paths:
                continue
            document = html_to_markdown(article.html)
            if not document.markdown:
                continue
            seen_paths.add(path)
            results.append(
                WikipediaSearchResult(
                    article_id=self._article_id(path),
                    title=_required_title(article.title or hit.title),
                    chunk=_best_search_chunk(
                        document,
                        query=normalized_query,
                        article_title=article.title or hit.title,
                        max_chars=self._search_chunk_chars,
                        hard_max_chars=self._window_hard_max_chars,
                    ),
                    article_path=path,
                    canonical_url=canonical_wikipedia_url(path),
                )
            )
            if len(results) == admitted_limit:
                break
        return tuple(results)

    def fetch(
        self,
        article_id: str,
        *,
        section_id: str | None = None,
        cursor: str | None = None,
        max_chars: int = 8_000,
    ) -> WikipediaFetchResult:
        if (
            isinstance(max_chars, bool)
            or not isinstance(max_chars, int)
            or max_chars < 1
        ):
            raise ValueError("Wikipedia fetch max_chars must be a positive integer.")
        admitted_max = min(max_chars, self._max_fetch_chars)
        path = _decode_article_id(article_id)
        selected_section: int | None = None
        selected_section_title: str | None = None
        offset = 0
        if section_id is not None:
            section_payload = _decode_navigation_token(
                _SECTION_PREFIX, section_id, expected_kind="section"
            )
            if section_payload["path"] != path:
                raise WikipediaHandleError(
                    "Wikipedia section belongs to another article."
                )
            selected_section = section_payload["section"]
            selected_section_title = section_payload["section_title"]
        if cursor is not None:
            cursor_payload = _decode_navigation_token(
                _CURSOR_PREFIX, cursor, expected_kind="cursor"
            )
            if cursor_payload["path"] != path:
                raise WikipediaHandleError(
                    "Wikipedia cursor belongs to another article."
                )
            cursor_section = cursor_payload["section"]
            cursor_section_title = cursor_payload["section_title"]
            if section_id is not None and (
                cursor_section != selected_section
                or cursor_section_title != selected_section_title
            ):
                raise WikipediaHandleError("Wikipedia cursor and section disagree.")
            selected_section = cursor_section
            selected_section_title = cursor_section_title
            offset = cursor_payload["offset"]

        article = self._backend.get_article(path)
        resolved_path = _required_article_path(article.path)
        document = html_to_markdown(article.html)
        target = _fetch_target(
            document,
            selected_section,
            section_title=selected_section_title,
        )
        if offset < 0 or offset > len(target):
            raise WikipediaHandleError(
                "Wikipedia cursor offset is outside the content."
            )
        content, end = _bounded_window(
            target,
            offset=offset,
            max_chars=admitted_max,
            hard_max_chars=self._window_hard_max_chars,
        )
        next_cursor = None
        if end < len(target):
            next_cursor = _encode_navigation_token(
                _CURSOR_PREFIX,
                kind="cursor",
                path=path,
                section=selected_section,
                section_title=selected_section_title,
                offset=end,
            )
        title = _required_title(article.title)
        return WikipediaFetchResult(
            article_id=article_id,
            title=title,
            content=content,
            next_cursor=next_cursor,
            sections=tuple(
                WikipediaSectionLink(
                    section_id=_encode_navigation_token(
                        _SECTION_PREFIX,
                        kind="section",
                        path=path,
                        section=section.index,
                        section_title=section.title,
                    ),
                    title=section.title,
                )
                for section in document.sections[: self._max_sections]
            ),
            article_path=resolved_path,
            canonical_url=canonical_wikipedia_url(resolved_path),
        )

    def _article_id(self, path: str) -> str:
        return _ARTICLE_PREFIX + quote(_required_article_path(path), safe="")


class LazyWikipediaZimAdapter:
    """Open the optional archive only when Wikipedia is actually requested.

    A completed atomic archive update changes the file stamp. The next request
    then constructs a fresh reader. Article handles encode only the admitted
    article path, so they remain useful across both reader and process restarts.
    """

    def __init__(
        self,
        archive_path: Path | None,
        *,
        max_article_bytes: int = 4_000_000,
        backend_factory: type[LibzimWikipediaBackend] | None = None,
    ) -> None:
        self._archive_path = (
            archive_path.resolve() if archive_path is not None else None
        )
        self._max_article_bytes = max_article_bytes
        self._backend_factory = backend_factory or LibzimWikipediaBackend
        self._lock = RLock()
        self._stamp: tuple[int, int, int, int] | None = None
        self._adapter: WikipediaZimAdapter | None = None

    def search(
        self, query: str, *, limit: int = 5
    ) -> tuple[WikipediaSearchResult, ...]:
        return self._current_adapter().search(query, limit=limit)

    def fetch(
        self,
        article_id: str,
        *,
        section_id: str | None = None,
        cursor: str | None = None,
        max_chars: int = 8_000,
    ) -> WikipediaFetchResult:
        return self._current_adapter().fetch(
            article_id,
            section_id=section_id,
            cursor=cursor,
            max_chars=max_chars,
        )

    def _current_adapter(self) -> WikipediaZimAdapter:
        path = self._archive_path
        if path is None:
            raise WikipediaZimUnavailableError(
                "Local Wikipedia is disabled because no ZIM path is configured."
            )
        try:
            stat = path.stat()
        except OSError as exc:
            raise WikipediaZimUnavailableError(
                f"Configured Wikipedia ZIM is unavailable: {path}"
            ) from exc
        stamp = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        with self._lock:
            if self._adapter is not None and self._stamp == stamp:
                return self._adapter
            backend = self._backend_factory(
                path,
                max_article_bytes=self._max_article_bytes,
            )
            self._adapter = WikipediaZimAdapter(backend)
            self._stamp = stamp
            return self._adapter


class LibzimWikipediaBackend:
    """Optional python-libzim integration loaded only when explicitly constructed.

    ``libzim`` is GPL-family software and is intentionally not an application
    dependency. Deployments choosing this integration must install it separately
    and assess their distribution obligations.
    """

    def __init__(
        self, archive_path: Path, *, max_article_bytes: int = 4_000_000
    ) -> None:
        if max_article_bytes < 1:
            raise ValueError("Wikipedia article byte bound must be positive.")
        path = archive_path.resolve()
        if not path.is_file():
            raise WikipediaZimUnavailableError(f"Wikipedia ZIM does not exist: {path}")
        try:
            reader = importlib.import_module("libzim.reader")
            search = importlib.import_module("libzim.search")
        except ImportError as exc:
            raise WikipediaZimUnavailableError(
                "Local Wikipedia requires the optional 'libzim' Python package; "
                "install it separately or inject another WikipediaZimBackend."
            ) from exc
        try:
            archive = reader.Archive(path)
        except Exception as exc:
            raise WikipediaZimUnavailableError(
                f"Could not open Wikipedia ZIM: {path}"
            ) from exc
        if not archive.has_fulltext_index:
            raise WikipediaZimUnavailableError("Wikipedia ZIM has no full-text index.")
        self._path = path
        self._archive = archive
        self._searcher = search.Searcher(archive)
        self._query_type = search.Query
        self._max_article_bytes = max_article_bytes
        self._lock = RLock()

    def search(self, query: str, *, limit: int) -> tuple[ZimSearchHit, ...]:
        if limit < 1:
            return ()
        with self._lock:
            search = self._searcher.search(self._query_type().set_query(query))
            paths = tuple(search.getResults(0, limit))
            return tuple(
                ZimSearchHit(
                    path=path, title=self._archive.get_entry_by_path(path).title
                )
                for path in paths
            )

    def get_article(self, path: str) -> ZimArticle:
        admitted_path = _required_article_path(path)
        with self._lock:
            try:
                entry = self._archive.get_entry_by_path(admitted_path)
                if entry.is_redirect:
                    entry = entry.get_redirect_entry()
                item = entry.get_item()
            except (KeyError, RuntimeError) as exc:
                raise WikipediaZimError(
                    f"Wikipedia article is unavailable: {admitted_path}"
                ) from exc
            if item.mimetype != "text/html":
                raise WikipediaZimError(
                    f"Wikipedia ZIM entry is not HTML: {entry.path} ({item.mimetype})"
                )
            if item.size > self._max_article_bytes:
                raise WikipediaZimError(
                    f"Wikipedia article exceeds {self._max_article_bytes} bytes: {entry.path}"
                )
            try:
                html = bytes(item.content).decode("utf-8")
            except UnicodeDecodeError as exc:
                raise WikipediaZimError(
                    f"Wikipedia article is not valid UTF-8: {entry.path}"
                ) from exc
            return ZimArticle(path=entry.path, title=entry.title, html=html)


def canonical_wikipedia_url(article_path: str) -> str:
    """Map a content-namespace ZIM path to its public English Wikipedia URL."""

    path = _required_article_path(article_path)
    public_path = path[2:] if path.startswith("A/") else path
    public_path = public_path.replace(" ", "_")
    return "https://en.wikipedia.org/wiki/" + quote(public_path, safe="/()_-'!,")


def _required_query(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("Wikipedia search query must be a string.")
    normalized = " ".join(value.split())
    if not normalized or len(normalized) > 1_000:
        raise ValueError("Wikipedia search query must contain 1 to 1000 characters.")
    return normalized


def _required_title(value: str) -> str:
    normalized = " ".join(value.split())
    if not normalized:
        raise WikipediaZimError("Wikipedia article title is missing.")
    return normalized


def _required_article_path(value: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > 2_048
        or any(ord(character) < 32 for character in value)
        or "\\" in value
        or ":" in value
    ):
        raise WikipediaZimError("Wikipedia article path is invalid.")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or path.as_posix() != value
        or any(part in {"", ".", ".."} for part in path.parts)
        or value.startswith(("-", ".", "_"))
        or (
            _LEGACY_ZIM_NAMESPACE_RE.match(value) is not None
            and not value.startswith("A/")
        )
    ):
        raise WikipediaZimError("Wikipedia article path is invalid.")
    return value


def _decode_article_id(value: str) -> str:
    if not isinstance(value, str) or not value.startswith(_ARTICLE_PREFIX):
        raise WikipediaHandleError("Expected a wikipedia article handle.")
    token = value[len(_ARTICLE_PREFIX) :]
    if not token or len(token) > 6_144:
        raise WikipediaHandleError("Wikipedia article handle has an invalid length.")
    try:
        path = unquote_to_bytes(token).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise WikipediaHandleError(
            "Wikipedia article handle encoding is invalid."
        ) from exc
    if quote(path, safe="") != token:
        raise WikipediaHandleError("Wikipedia article handle encoding is invalid.")
    try:
        return _required_article_path(path)
    except WikipediaZimError as exc:
        raise WikipediaHandleError("Wikipedia article handle path is invalid.") from exc


def _encode_navigation_token(
    prefix: str,
    *,
    kind: Literal["section", "cursor"],
    path: str,
    section: int | None,
    section_title: str | None,
    offset: int | None = None,
) -> str:
    if (section is None) != (section_title is None):
        raise ValueError(
            "Wikipedia navigation section and semantic identity must agree."
        )
    if section_title is not None:
        section_title = _required_navigation_section_title(section_title)
    payload: dict[str, object] = {
        "v": _TOKEN_VERSION,
        "k": "s" if kind == "section" else "c",
        "p": _required_article_path(path),
        "s": section,
        "t": section_title,
    }
    if kind == "cursor":
        payload["o"] = offset
    body = json.dumps(
        payload,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return prefix + urlsafe_b64encode(body).rstrip(b"=").decode("ascii")


def _decode_navigation_token(
    prefix: str,
    value: str,
    *,
    expected_kind: Literal["section", "cursor"],
) -> dict[str, Any]:
    if not isinstance(value, str) or not value.startswith(prefix):
        raise WikipediaHandleError(f"Expected a {prefix.rstrip(':')} handle.")
    token = value[len(prefix) :]
    if not token or len(token) > 8_192 or _HANDLE_TOKEN_RE.fullmatch(token) is None:
        raise WikipediaHandleError("Wikipedia navigation token has an invalid length.")
    try:
        body = urlsafe_b64decode(token + "=" * (-len(token) % 4))
    except Exception as exc:
        raise WikipediaHandleError(
            "Wikipedia navigation token encoding is invalid."
        ) from exc
    if urlsafe_b64encode(body).rstrip(b"=").decode("ascii") != token:
        raise WikipediaHandleError("Wikipedia navigation token encoding is invalid.")
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise WikipediaHandleError(
            "Wikipedia navigation token payload is invalid."
        ) from exc
    expected_keys = (
        {"v", "k", "p", "s", "t"}
        if expected_kind == "section"
        else {"v", "k", "p", "s", "t", "o"}
    )
    expected_marker = "s" if expected_kind == "section" else "c"
    if not isinstance(payload, dict) or set(payload) != expected_keys:
        raise WikipediaHandleError("Wikipedia navigation token shape is invalid.")
    if payload.get("v") != _TOKEN_VERSION:
        raise WikipediaHandleError("Wikipedia navigation token version is unsupported.")
    if payload.get("k") != expected_marker:
        raise WikipediaHandleError("Wikipedia navigation token has the wrong kind.")
    encoded_path = payload.get("p")
    if not isinstance(encoded_path, str):
        raise WikipediaHandleError("Wikipedia navigation token path is invalid.")
    try:
        path = _required_article_path(encoded_path)
    except WikipediaZimError as exc:
        raise WikipediaHandleError(
            "Wikipedia navigation token path is invalid."
        ) from exc
    section = payload.get("s")
    section_title = payload.get("t")
    if expected_kind == "section":
        if isinstance(section, bool) or not isinstance(section, int) or section < 0:
            raise WikipediaHandleError(
                "Wikipedia navigation token section is malformed."
            )
        if not isinstance(section_title, str):
            raise WikipediaHandleError(
                "Wikipedia navigation token section identity is malformed."
            )
    elif section is not None and (
        isinstance(section, bool) or not isinstance(section, int) or section < 0
    ):
        raise WikipediaHandleError("Wikipedia navigation token section is malformed.")
    elif section is None and section_title is not None:
        raise WikipediaHandleError(
            "Wikipedia navigation token section identity is malformed."
        )
    elif section is not None and not isinstance(section_title, str):
        raise WikipediaHandleError(
            "Wikipedia navigation token section identity is malformed."
        )
    if isinstance(section_title, str):
        section_title = _required_navigation_section_title(section_title)
    result: dict[str, Any] = {
        "path": path,
        "section": section,
        "section_title": section_title,
    }
    if expected_kind == "cursor":
        offset = payload.get("o")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise WikipediaHandleError(
                "Wikipedia navigation token offset is malformed."
            )
        result["offset"] = offset
    return result


def _best_search_chunk(
    document: MarkdownDocument,
    *,
    query: str,
    article_title: str,
    max_chars: int,
    hard_max_chars: int,
) -> str:
    tokens = {token.casefold() for token in _WORD_RE.findall(query) if len(token) > 1}
    normalized_title = " ".join(article_title.split()).casefold()

    def score(section: MarkdownSection) -> tuple[int, int, int]:
        haystack = section.markdown.casefold()
        normalized_section = " ".join(section.markdown.lstrip("# ").split()).casefold()
        return (
            sum(token in haystack for token in tokens),
            int(normalized_section != normalized_title),
            -section.index,
        )

    target = (
        max(document.sections, key=score).markdown
        if document.sections
        else document.markdown
    )
    return _bounded_window(
        target,
        offset=0,
        max_chars=max_chars,
        hard_max_chars=hard_max_chars,
    )[0]


def _fetch_target(
    document: MarkdownDocument,
    section_index: int | None,
    *,
    section_title: str | None,
) -> str:
    if section_index is None:
        if section_title is not None:
            raise WikipediaHandleError("Wikipedia section identity is malformed.")
        return document.markdown
    if section_index < 0 or section_index >= len(document.sections):
        raise WikipediaHandleError("Wikipedia section handle is outside the article.")
    section = document.sections[section_index]
    if section.title != section_title:
        raise WikipediaHandleError(
            "Wikipedia section no longer identifies the same article section."
        )
    return section.markdown


def _required_navigation_section_title(value: str) -> str:
    if (
        not value
        or len(value) > 1_000
        or any(ord(character) < 32 for character in value)
    ):
        raise WikipediaHandleError(
            "Wikipedia navigation token section identity is malformed."
        )
    return value


def _bounded_window(
    text: str,
    *,
    offset: int,
    max_chars: int,
    hard_max_chars: int,
) -> tuple[str, int]:
    """Return one readable window and the exact exclusive continuation offset."""

    if offset < 0 or offset > len(text):
        raise WikipediaHandleError("Wikipedia window offset is outside the content.")
    if max_chars < 1 or hard_max_chars < max_chars:
        raise ValueError("Wikipedia window bounds are invalid.")
    if offset == len(text):
        return "", offset

    atoms = _analyze_wikipedia_math(text).protected_spans
    if any(atom_start < offset < atom_end for atom_start, atom_end in atoms):
        raise WikipediaHandleError(
            "Wikipedia cursor offset falls inside mathematical content."
        )
    soft_end = min(len(text), offset + max_chars)
    if soft_end == len(text):
        return text[offset:], len(text)

    floor = offset + max(1, max_chars // 2)
    paragraph = text.rfind("\n\n", floor, soft_end)
    if paragraph >= floor:
        end = paragraph + 2
    else:
        whitespace = max(
            text.rfind(" ", floor, soft_end),
            text.rfind("\n", floor, soft_end),
            text.rfind("\t", floor, soft_end),
        )
        end = whitespace + 1 if whitespace >= floor else soft_end

    hard_end = min(len(text), offset + hard_max_chars)
    for atom_start, atom_end in atoms:
        if atom_end <= offset:
            continue
        if atom_start >= end:
            break
        if atom_start < end < atom_end:
            if atom_end <= hard_end:
                end = atom_end
                break
            if atom_start > offset:
                end = atom_start
                break
            raise WikipediaZimError(
                "Wikipedia mathematical block exceeds the hard window limit."
            )
    if end <= offset:
        raise WikipediaZimError("Wikipedia content has no safe bounded window.")
    return text[offset:end], end


@dataclass(frozen=True, slots=True)
class _WikipediaMathAnalysis:
    protected_spans: tuple[tuple[int, int], ...]
    is_complete: bool


def _analyze_wikipedia_math(text: str) -> _WikipediaMathAnalysis:
    """Scan supported TeX and MathML once for spans and delimiter balance."""

    protected_spans: list[tuple[int, int]] = []
    is_complete = True
    index = 0
    lowered = text.casefold()
    while index < len(text):
        if lowered.startswith("</math", index) and _tag_boundary(text, index + 6):
            is_complete = False
            index += 1
            continue
        if text.startswith((r"\)", r"\]"), index) and not _is_escaped(text, index):
            is_complete = False
            index += 1
            continue
        if lowered.startswith("<math", index) and _tag_boundary(text, index + 5):
            tag_end = text.find(">", index + 5)
            closing = lowered.find("</math", tag_end + 1) if tag_end >= 0 else -1
            closing_end = text.find(">", closing + 6) if closing >= 0 else -1
            if closing_end >= 0:
                protected_spans.append((index, closing_end + 1))
                index = closing_end + 1
                continue
            is_complete = False
        opener_size = 0
        closing_delimiter: str | None = None
        if text.startswith("$$", index) and not _is_escaped(text, index):
            opener_size = 2
            closing_delimiter = "$$"
        elif text[index] == "$" and not _is_escaped(text, index):
            opener_size = 1
            closing_delimiter = "$"
        elif text.startswith(r"\(", index) and not _is_escaped(text, index):
            opener_size = 2
            closing_delimiter = r"\)"
        elif text.startswith(r"\[", index) and not _is_escaped(text, index):
            opener_size = 2
            closing_delimiter = r"\]"
        if closing_delimiter is not None:
            closing = _find_unescaped(text, closing_delimiter, index + opener_size)
            if closing >= 0:
                atom_end = closing + len(closing_delimiter)
                protected_spans.append((index, atom_end))
                index = atom_end
                continue
            is_complete = False
        index += 1
    return _WikipediaMathAnalysis(tuple(protected_spans), is_complete)


def wikipedia_math_is_complete(text: str) -> bool:
    """Return whether supported TeX and MathML delimiters are balanced."""

    return _analyze_wikipedia_math(text).is_complete


def _find_unescaped(text: str, delimiter: str, start: int) -> int:
    candidate = text.find(delimiter, start)
    while candidate >= 0:
        if not _is_escaped(text, candidate):
            return candidate
        candidate = text.find(delimiter, candidate + 1)
    return -1


def _is_escaped(text: str, index: int) -> bool:
    backslashes = 0
    cursor = index - 1
    while cursor >= 0 and text[cursor] == "\\":
        backslashes += 1
        cursor -= 1
    return backslashes % 2 == 1


def _tag_boundary(text: str, index: int) -> bool:
    return index >= len(text) or text[index].isspace() or text[index] in {">", "/"}
