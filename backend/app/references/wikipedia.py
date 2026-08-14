"""Offline Wikipedia search and bounded reading over a Kiwix ZIM archive."""

from __future__ import annotations

from base64 import urlsafe_b64decode, urlsafe_b64encode
from dataclasses import dataclass
import hashlib
import hmac
import importlib
import json
from pathlib import Path, PurePosixPath
import re
import secrets
from threading import RLock
from typing import Any, Final, Literal, Protocol, runtime_checkable
from urllib.parse import quote

from app.references.html_markdown import (
    MarkdownDocument,
    MarkdownSection,
    html_to_markdown,
)


WIKIPEDIA_SOURCE: Final = "wikipedia"
_ARTICLE_PREFIX: Final = "wikipedia:"
_SECTION_PREFIX: Final = "wikipedia-section:"
_CURSOR_PREFIX: Final = "wikipedia-cursor:"
_TOKEN_VERSION: Final = 1
_WORD_RE: Final = re.compile(r"[\w-]+", re.UNICODE)
_HANDLE_TOKEN_RE: Final = re.compile(r"[A-Za-z0-9_-]+")


class WikipediaZimError(RuntimeError):
    """Base error for the local Wikipedia adapter."""


class WikipediaZimUnavailableError(WikipediaZimError):
    """The configured ZIM reader or archive is unavailable."""


class WikipediaHandleError(ValueError):
    """A model-supplied article, section, or cursor handle is invalid."""


class WikipediaArticleChangedError(WikipediaZimError):
    """A pagination cursor refers to content from a different archive snapshot."""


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

    @property
    def snapshot_id(self) -> str: ...

    def search(self, query: str, *, limit: int) -> tuple[ZimSearchHit, ...]: ...

    def get_article(self, path: str) -> ZimArticle: ...


@runtime_checkable
class WikipediaReferenceAdapter(Protocol):
    """Search/fetch surface consumed by the federated reference service."""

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
        handle_secret: bytes | None = None,
        max_search_results: int = 10,
        search_chunk_chars: int = 4_000,
        max_fetch_chars: int = 12_000,
        max_sections: int = 100,
    ) -> None:
        if max_search_results < 1 or search_chunk_chars < 1 or max_fetch_chars < 1:
            raise ValueError("Wikipedia result and character bounds must be positive.")
        if max_sections < 1:
            raise ValueError("Wikipedia section bound must be positive.")
        secret = handle_secret or secrets.token_bytes(32)
        if not isinstance(secret, bytes) or len(secret) < 16:
            raise ValueError("Wikipedia handle secret must contain at least 16 bytes.")
        self._backend = backend
        self._secret = secret
        self._max_search_results = max_search_results
        self._search_chunk_chars = search_chunk_chars
        self._max_fetch_chars = max_fetch_chars
        self._max_sections = max_sections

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
                        max_chars=self._search_chunk_chars,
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
        article_payload = self._decode(
            _ARTICLE_PREFIX, article_id, expected_kind="article"
        )
        path = _required_article_path(_payload_str(article_payload, "path"))
        selected_section: int | None = None
        offset = 0
        expected_digest: str | None = None
        if section_id is not None:
            section_payload = self._decode(
                _SECTION_PREFIX, section_id, expected_kind="section"
            )
            if _payload_str(section_payload, "path") != path:
                raise WikipediaHandleError(
                    "Wikipedia section belongs to another article."
                )
            selected_section = _payload_int(section_payload, "section")
        if cursor is not None:
            cursor_payload = self._decode(
                _CURSOR_PREFIX, cursor, expected_kind="cursor"
            )
            if _payload_str(cursor_payload, "path") != path:
                raise WikipediaHandleError(
                    "Wikipedia cursor belongs to another article."
                )
            cursor_section = cursor_payload.get("section")
            if cursor_section is not None and not isinstance(cursor_section, int):
                raise WikipediaHandleError("Wikipedia cursor section is malformed.")
            if section_id is not None and cursor_section != selected_section:
                raise WikipediaHandleError("Wikipedia cursor and section disagree.")
            selected_section = cursor_section
            offset = _payload_int(cursor_payload, "offset")
            expected_digest = _payload_str(cursor_payload, "digest")

        article = self._backend.get_article(path)
        resolved_path = _required_article_path(article.path)
        if resolved_path != path:
            # Search handles are minted from redirect-resolved paths. Reject a
            # later redirect change instead of silently changing identity.
            raise WikipediaArticleChangedError(
                "Wikipedia article path changed since search."
            )
        document = html_to_markdown(article.html)
        target = _fetch_target(document, selected_section)
        digest = hashlib.sha256(target.encode("utf-8")).hexdigest()
        if expected_digest is not None and not hmac.compare_digest(
            expected_digest, digest
        ):
            raise WikipediaArticleChangedError(
                "Wikipedia content changed while following a pagination cursor."
            )
        if offset < 0 or offset > len(target):
            raise WikipediaHandleError(
                "Wikipedia cursor offset is outside the content."
            )
        end = min(len(target), offset + admitted_max)
        content = target[offset:end]
        next_cursor = None
        if end < len(target):
            next_cursor = self._encode(
                _CURSOR_PREFIX,
                {
                    "kind": "cursor",
                    "path": path,
                    "section": selected_section,
                    "offset": end,
                    "digest": digest,
                },
            )
        title = _required_title(article.title)
        return WikipediaFetchResult(
            article_id=article_id,
            title=title,
            content=content,
            next_cursor=next_cursor,
            sections=tuple(
                WikipediaSectionLink(
                    section_id=self._encode(
                        _SECTION_PREFIX,
                        {"kind": "section", "path": path, "section": section.index},
                    ),
                    title=section.title,
                )
                for section in document.sections[: self._max_sections]
            ),
            article_path=path,
            canonical_url=canonical_wikipedia_url(path),
        )

    def _article_id(self, path: str) -> str:
        return self._encode(_ARTICLE_PREFIX, {"kind": "article", "path": path})

    def _encode(self, prefix: str, payload: dict[str, object]) -> str:
        body = json.dumps(
            {"v": _TOKEN_VERSION, **payload},
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        signature = hmac.digest(self._secret, body, "sha256")[:16]
        return prefix + urlsafe_b64encode(body + signature).rstrip(b"=").decode("ascii")

    def _decode(
        self,
        prefix: str,
        value: str,
        *,
        expected_kind: Literal["article", "section", "cursor"],
    ) -> dict[str, Any]:
        if not isinstance(value, str) or not value.startswith(prefix):
            raise WikipediaHandleError(f"Expected a {prefix.rstrip(':')} handle.")
        token = value[len(prefix) :]
        if not token or len(token) > 8_192 or _HANDLE_TOKEN_RE.fullmatch(token) is None:
            raise WikipediaHandleError("Wikipedia handle has an invalid length.")
        try:
            raw = urlsafe_b64decode(token + "=" * (-len(token) % 4))
        except Exception as exc:
            raise WikipediaHandleError("Wikipedia handle encoding is invalid.") from exc
        if len(raw) <= 16:
            raise WikipediaHandleError("Wikipedia handle is truncated.")
        body, signature = raw[:-16], raw[-16:]
        expected = hmac.digest(self._secret, body, "sha256")[:16]
        if not hmac.compare_digest(signature, expected):
            raise WikipediaHandleError("Wikipedia handle signature is invalid.")
        try:
            payload = json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise WikipediaHandleError("Wikipedia handle payload is invalid.") from exc
        if not isinstance(payload, dict) or payload.get("v") != _TOKEN_VERSION:
            raise WikipediaHandleError("Wikipedia handle version is unsupported.")
        if payload.get("kind") != expected_kind:
            raise WikipediaHandleError("Wikipedia handle has the wrong kind.")
        return payload


class LazyWikipediaZimAdapter:
    """Open the optional archive only when Wikipedia is actually requested.

    A completed atomic archive update changes the file stamp. The next request
    then constructs a fresh reader while preserving the process-owned handle
    secret, so existing article handles continue to identify the same path.
    """

    def __init__(
        self,
        archive_path: Path | None,
        *,
        handle_secret: bytes | None = None,
        max_article_bytes: int = 4_000_000,
        backend_factory: type[LibzimWikipediaBackend] | None = None,
    ) -> None:
        self._archive_path = (
            archive_path.resolve() if archive_path is not None else None
        )
        self._handle_secret = handle_secret or secrets.token_bytes(32)
        self._max_article_bytes = max_article_bytes
        self._backend_factory = backend_factory or LibzimWikipediaBackend
        self._lock = RLock()
        self._stamp: tuple[int, int] | None = None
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
        stamp = (stat.st_size, stat.st_mtime_ns)
        with self._lock:
            if self._adapter is not None and self._stamp == stamp:
                return self._adapter
            backend = self._backend_factory(
                path,
                max_article_bytes=self._max_article_bytes,
            )
            self._adapter = WikipediaZimAdapter(
                backend,
                handle_secret=self._handle_secret,
            )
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
        stat = path.stat()
        self._snapshot_id = f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}"

    @property
    def snapshot_id(self) -> str:
        return self._snapshot_id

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
    if not isinstance(value, str) or not value or len(value) > 2_048 or "\x00" in value:
        raise WikipediaZimError("Wikipedia article path is invalid.")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or value.startswith(("-", ".")):
        raise WikipediaZimError("Wikipedia article path is invalid.")
    return value


def _payload_str(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str):
        raise WikipediaHandleError(f"Wikipedia handle field {key!r} is malformed.")
    return value


def _payload_int(payload: dict[str, Any], key: str) -> int:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise WikipediaHandleError(f"Wikipedia handle field {key!r} is malformed.")
    return value


def _best_search_chunk(
    document: MarkdownDocument, *, query: str, max_chars: int
) -> str:
    tokens = {token.casefold() for token in _WORD_RE.findall(query) if len(token) > 1}

    def score(section: MarkdownSection) -> tuple[int, int]:
        haystack = section.markdown.casefold()
        return (sum(token in haystack for token in tokens), -section.index)

    target = (
        max(document.sections, key=score).markdown
        if document.sections
        else document.markdown
    )
    return target[:max_chars]


def _fetch_target(document: MarkdownDocument, section_index: int | None) -> str:
    if section_index is None:
        return document.markdown
    if section_index < 0 or section_index >= len(document.sections):
        raise WikipediaHandleError("Wikipedia section handle is outside the article.")
    return document.sections[section_index].markdown
