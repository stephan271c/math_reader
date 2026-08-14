"""Small, dependency-free HTML-to-Markdown projection for external sources.

Rendered external-source HTML is not canonical mathematical source. Formula nodes are
therefore protected before the ordinary structural conversion: exact TeX
annotations win, and otherwise the original MathML is retained verbatim.
"""

from __future__ import annotations

from dataclasses import dataclass
from html import unescape
from html.parser import HTMLParser
import re
from typing import Final


_MATH_RE: Final = re.compile(r"<math\b[^>]*>.*?</math\s*>", re.IGNORECASE | re.DOTALL)
_TEX_ANNOTATION_RE: Final = re.compile(
    r"<annotation\b(?=[^>]*\bencoding\s*=\s*([\"'])application/(?:x-)?tex\1)"
    r"[^>]*>(.*?)</annotation\s*>",
    re.IGNORECASE | re.DOTALL,
)
_DISPLAY_RE: Final = re.compile(
    r"(?:\bdisplay\s*=\s*([\"'])block\1|\bclass\s*=\s*([\"'])[^\"']*\bdisplay\b)",
    re.IGNORECASE,
)
_TOKEN_RE: Final = re.compile(r"\x00MATH_(\d+)\x00")


@dataclass(frozen=True, slots=True)
class MarkdownSection:
    """One readable heading section in a converted document."""

    index: int
    title: str
    level: int
    markdown: str


@dataclass(frozen=True, slots=True)
class MarkdownDocument:
    """Complete readable projection plus its non-authoritative section view."""

    markdown: str
    sections: tuple[MarkdownSection, ...]


def html_to_markdown(html: str) -> MarkdownDocument:
    """Convert ordinary article HTML while preserving mathematical notation."""

    protected, formulas = _protect_math(html)
    parser = _MarkdownParser()
    parser.feed(protected)
    parser.close()
    markdown = _restore_math(_normalize_markdown(parser.render()), formulas)
    return MarkdownDocument(markdown=markdown, sections=_sections(markdown))


def _protect_math(source: str) -> tuple[str, tuple[str, ...]]:
    formulas: list[str] = []

    def replace(match: re.Match[str]) -> str:
        mathml = match.group(0)
        annotation = _TEX_ANNOTATION_RE.search(mathml)
        is_display = bool(_DISPLAY_RE.search(mathml.partition(">")[0]))
        if annotation is not None:
            tex = unescape(annotation.group(2)).strip()
            rendered = f"$$\n{tex}\n$$" if is_display else f"${tex}$"
        else:
            rendered = mathml.strip()
        index = len(formulas)
        formulas.append(rendered)
        return f"\x00MATH_{index}\x00"

    return _MATH_RE.sub(replace, source), tuple(formulas)


def _restore_math(markdown: str, formulas: tuple[str, ...]) -> str:
    def replace(match: re.Match[str]) -> str:
        index = int(match.group(1))
        return formulas[index]

    return _TOKEN_RE.sub(replace, markdown)


class _MarkdownParser(HTMLParser):
    _IGNORED = frozenset({"head", "script", "style", "noscript", "svg"})
    _BLOCKS = frozenset(
        {
            "article",
            "aside",
            "blockquote",
            "div",
            "figure",
            "figcaption",
            "footer",
            "header",
            "main",
            "nav",
            "p",
            "section",
        }
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.ignored_depth = 0
        self.list_stack: list[str] = []
        self.link_stack: list[tuple[str, int]] = []
        self.pre_depth = 0
        self.row_cells = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in self._IGNORED:
            self.ignored_depth += 1
            return
        if self.ignored_depth:
            return
        attributes = dict(attrs)
        if tag in self._BLOCKS:
            self._break(2)
        elif tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self._break(2)
            self.parts.append(f"{'#' * int(tag[1])} ")
        elif tag == "br":
            self._break(1)
        elif tag in {"ul", "ol"}:
            self.list_stack.append(tag)
            self._break(1)
        elif tag == "li":
            self._break(1)
            indent = "  " * max(0, len(self.list_stack) - 1)
            marker = "1. " if self.list_stack and self.list_stack[-1] == "ol" else "- "
            self.parts.append(indent + marker)
        elif tag in {"strong", "b"}:
            self.parts.append("**")
        elif tag in {"em", "i"}:
            self.parts.append("*")
        elif tag == "code" and not self.pre_depth:
            self.parts.append("`")
        elif tag == "pre":
            self._break(2)
            self.parts.append("```\n")
            self.pre_depth += 1
        elif tag == "a":
            self.link_stack.append((attributes.get("href") or "", len(self.parts)))
            self.parts.append("[")
        elif tag == "blockquote":
            self.parts.append("> ")
        elif tag == "tr":
            self._break(1)
            self.row_cells = 0
            self.parts.append("| ")
        elif tag in {"td", "th"} and self.row_cells:
            self.parts.append(" | ")
        if tag in {"td", "th"}:
            self.row_cells += 1

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in self._IGNORED:
            self.ignored_depth = max(0, self.ignored_depth - 1)
            return
        if self.ignored_depth:
            return
        if tag in self._BLOCKS or tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self._break(2)
        elif tag in {"ul", "ol"}:
            if self.list_stack:
                self.list_stack.pop()
            self._break(1)
        elif tag in {"strong", "b"}:
            self.parts.append("**")
        elif tag in {"em", "i"}:
            self.parts.append("*")
        elif tag == "code" and not self.pre_depth:
            self.parts.append("`")
        elif tag == "pre":
            self.pre_depth = max(0, self.pre_depth - 1)
            self.parts.append("\n```")
            self._break(2)
        elif tag == "a" and self.link_stack:
            href, _ = self.link_stack.pop()
            self.parts.append(f"]({href})" if href else "]")
        elif tag == "tr":
            self.parts.append(" |")
            self._break(1)

    def handle_data(self, data: str) -> None:
        if self.ignored_depth or not data:
            return
        if self.pre_depth:
            self.parts.append(data)
            return
        collapsed = re.sub(r"\s+", " ", data)
        if collapsed == " ":
            if self.parts and not self.parts[-1].endswith((" ", "\n")):
                self.parts.append(" ")
            return
        if self.parts and self.parts[-1].endswith((" ", "\n", "[", "*", "`")):
            collapsed = collapsed.lstrip()
        self.parts.append(collapsed)

    def render(self) -> str:
        return "".join(self.parts)

    def _break(self, count: int) -> None:
        if not self.parts:
            return
        trailing = len(self.parts[-1]) - len(self.parts[-1].rstrip("\n"))
        if trailing < count:
            self.parts.append("\n" * (count - trailing))


def _normalize_markdown(value: str) -> str:
    value = re.sub(r"[ \t]+\n", "\n", value)
    value = re.sub(r"\n[ \t]+", "\n", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def _sections(markdown: str) -> tuple[MarkdownSection, ...]:
    headings = list(re.finditer(r"(?m)^(#{1,6})[ \t]+(.+?)\s*$", markdown))
    sections: list[MarkdownSection] = []
    if not headings:
        return (
            (
                MarkdownSection(
                    index=0, title="Introduction", level=1, markdown=markdown
                ),
            )
            if markdown
            else ()
        )
    lead = markdown[: headings[0].start()].strip()
    if lead:
        sections.append(
            MarkdownSection(index=0, title="Introduction", level=1, markdown=lead)
        )
    for heading in headings:
        end = next(
            (
                candidate.start()
                for candidate in headings
                if candidate.start() > heading.start()
                and len(candidate.group(1)) <= len(heading.group(1))
            ),
            len(markdown),
        )
        sections.append(
            MarkdownSection(
                index=len(sections),
                title=heading.group(2).strip(),
                level=len(heading.group(1)),
                markdown=markdown[heading.start() : end].strip(),
            )
        )
    return tuple(sections)
