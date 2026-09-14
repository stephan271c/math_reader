"""Math-aware text window helpers retained after the indexed Wikipedia cutover.

This module intentionally has no ZIM reader, search adapter, or filesystem
configuration. Wikipedia serving uses the shared PostgreSQL external-source
index; worker-only ZIM acquisition lives in :mod:`wikipedia_zim`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath
import re
import unicodedata


WIKIPEDIA_ARTICLE_PATH_MAX_CHARS = 2_048
WIKIPEDIA_ARTICLE_ID_MAX_ENCODED_CHARS = WIKIPEDIA_ARTICLE_PATH_MAX_CHARS * 12
WIKIPEDIA_PROJECTION_VERSION = "wikipedia-html-v2"
_URL_HOST_RE = re.compile(
    r"(?:www\.)?[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+\Z",
    re.IGNORECASE,
)
_UNSUPPORTED_WIKIPEDIA_NAMESPACES = frozenset(
    {
        "book",
        "category",
        "draft",
        "file",
        "help",
        "image",
        "media",
        "mediawiki",
        "module",
        "portal",
        "project",
        "special",
        "talk",
        "template",
        "timedtext",
        "user",
        "wikipedia",
        "wp",
        "wt",
    }
)


class WikipediaZimError(RuntimeError):
    """Wikipedia content cannot be represented within an admitted text window."""


class WikipediaHandleError(ValueError):
    """A requested text window is invalid."""


def required_wikipedia_article_path(value: object) -> str:
    """Return one validated stable article path shared by ingestion and serving."""

    if (
        not isinstance(value, str)
        or not value
        or len(value) > WIKIPEDIA_ARTICLE_PATH_MAX_CHARS
    ):
        raise ValueError("Wikipedia article path is invalid.")
    if (
        any(unicodedata.category(character).startswith("C") for character in value)
        or "\\" in value
        or "://" in value
    ):
        raise ValueError("Wikipedia article path is invalid.")
    path = PurePosixPath(value)
    first_part = path.parts[0] if path.parts else ""
    namespace = value.partition(":")[0].casefold().replace("_", " ")
    if (
        path.is_absolute()
        or path.as_posix() != value
        or any(part in {"", ".", ".."} for part in path.parts)
        or (
            len(path.parts) > 1
            and (
                _URL_HOST_RE.fullmatch(first_part) is not None
                or first_part.startswith(("-", "_"))
            )
        )
        or namespace in _UNSUPPORTED_WIKIPEDIA_NAMESPACES
    ):
        raise ValueError("Wikipedia article path is invalid.")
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


__all__ = [
    "WikipediaHandleError",
    "WikipediaZimError",
    "WIKIPEDIA_ARTICLE_ID_MAX_ENCODED_CHARS",
    "WIKIPEDIA_ARTICLE_PATH_MAX_CHARS",
    "required_wikipedia_article_path",
    "wikipedia_math_is_complete",
]
