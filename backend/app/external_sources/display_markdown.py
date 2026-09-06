"""Pure user-facing Markdown projection for admitted nLab and Stacks source.

This is deliberately a small corpus adapter, not a TeX or Markdown interpreter.
The shared offset-preserving scanners decide which source regions are executable
syntax.  Everything not in the supported surface either remains ordinary nLab
Markdown or is made visible as inert TeX/HTML.
"""

from __future__ import annotations

import html
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal
from urllib.parse import quote, urlparse

from doc_processing.latex_utils.statements.types import ENV_TO_TYPE
from doc_processing.tex_source.latex_utils.syntax.environments import (
    LatexEnvironmentSpan,
    scan_latex_document,
)
from doc_processing.tex_source.latex_utils.syntax.groups import (
    balanced_group_span,
    is_escaped,
    read_command_name,
    skip_tex_whitespace_and_comments,
)
from doc_processing.tex_source.latex_utils.syntax.math_spans import (
    EQUATION_ENV_PATTERN,
)

from app.external_sources.contracts import ExternalSourceLinkOccurrence

EXTERNAL_SOURCE_DISPLAY_MARKDOWN_CONTRACT_VERSION = (
    "external-source-display-markdown-v1"
)
# Short alias for callers which already carry the external-source context.
DISPLAY_MARKDOWN_CONTRACT_VERSION = EXTERNAL_SOURCE_DISPLAY_MARKDOWN_CONTRACT_VERSION

_PROOF_ENVIRONMENTS = frozenset(
    {"proof", "proofsketch", "proof_sketch", "proofvariant", "proofidea"}
)
_LIST_ENVIRONMENTS = frozenset({"itemize", "enumerate", "description"})
_STRUCTURAL_ENVIRONMENTS = frozenset(
    {*ENV_TO_TYPE, *_PROOF_ENVIRONMENTS, *_LIST_ENVIRONMENTS}
)
_BLOCKQUOTE_ENVIRONMENTS = frozenset({"quote"})
_PLAIN_BLOCK_ENVIRONMENTS = frozenset({"center"})
_LABELED_BLOCK_ENVIRONMENTS = {
    "history": "History",
    "reference": "Reference",
    "remarks": "Remarks",
    "situation": "Situation",
    "slogan": "Slogan",
}
_HEADING_LEVELS = {
    "chapter": 1,
    "section": 2,
    "subsection": 3,
    "subsubsection": 4,
    "paragraph": 5,
    "subparagraph": 6,
}
_FORMATTING_COMMANDS = {
    "emph": ("*", "*"),
    "textit": ("*", "*"),
    "textbf": ("**", "**"),
    "textsc": ("", ""),
    "textrm": ("", ""),
    "textnormal": ("", ""),
    "mbox": ("", ""),
    "underline": ("", ""),
}
_DECLARATION_FORMATTING_COMMANDS = {
    "bf": ("**", "**"),
    "bfseries": ("**", "**"),
    "em": ("*", "*"),
    "it": ("*", "*"),
    "itshape": ("*", "*"),
    "rm": ("", ""),
    "rmfamily": ("", ""),
    "sc": ("", ""),
    "scshape": ("", ""),
    "sf": ("", ""),
    "sffamily": ("", ""),
    "sl": ("*", "*"),
    "slshape": ("*", "*"),
    "tt": ("", ""),
    "ttfamily": ("", ""),
}
_FONT_DECLARATION_COMMANDS = frozenset(
    {
        "Huge",
        "LARGE",
        "Large",
        "footnotesize",
        "huge",
        "large",
        "normalsize",
        "scriptsize",
        "small",
        "tiny",
    }
)
_ACCENT_COMMANDS = {
    '"': "\N{COMBINING DIAERESIS}",
    "'": "\N{COMBINING ACUTE ACCENT}",
    ".": "\N{COMBINING DOT ABOVE}",
    "=": "\N{COMBINING MACRON}",
    "H": "\N{COMBINING DOUBLE ACUTE ACCENT}",
    "`": "\N{COMBINING GRAVE ACCENT}",
    "b": "\N{COMBINING MACRON BELOW}",
    "c": "\N{COMBINING CEDILLA}",
    "d": "\N{COMBINING DOT BELOW}",
    "k": "\N{COMBINING OGONEK}",
    "r": "\N{COMBINING RING ABOVE}",
    "u": "\N{COMBINING BREVE}",
    "v": "\N{COMBINING CARON}",
    "^": "\N{COMBINING CIRCUMFLEX ACCENT}",
    "~": "\N{COMBINING TILDE}",
}
_LAYOUT_COMMANDS = frozenset(
    {
        "bigskip",
        "break",
        "centering",
        "clearpage",
        "hfill",
        "medskip",
        "newpage",
        "newline",
        "noindent",
        "pagebreak",
        "par",
        "linebreak",
        "smallskip",
        "vfill",
    }
)
_LAYOUT_GROUP_COMMANDS = frozenset(
    {"addtocounter", "hspace", "setcounter", "setlength", "vspace"}
)
_DOCUMENT_COMMANDS = frozenset(
    {
        "author",
        "bibliography",
        "bibliographystyle",
        "date",
        "documentclass",
        "externaldocument",
        "input",
        "maketitle",
        "nocite",
        "pagestyle",
        "title",
        "usepackage",
    }
)
_DIAGRAM_ENVIRONMENTS = frozenset(
    {"asy", "picture", "pspicture", "tikzcd", "tikzpicture", "xy", "xymatrix"}
)
_DIAGRAM_COMMANDS = frozenset({"includegraphics", "includepdf", "tikz", "xymatrix"})
_NLAB_DIRECTIVE_OPEN_RE = re.compile(
    r"(?m)^ {0,3}\+--[ \t]*\{:(?P<attributes>[^}\n]*)\}[ \t]*(?:\r?\n|$)"
)
_NLAB_DIRECTIVE_END_RE = re.compile(r"(?m)^ {0,3}=--[ \t]*(?:\r?\n|$)")
_NLAB_METADATA_RE = re.compile(
    r"(?im)^\s*(?:category\s*:|!redirects?\b|!include\b|"
    r"\{\{\s*(?:toc|table\s+of\s+contents|category|redirect|include)\b)[^\r\n]*"
    r"(?:\r?\n|$)"
)
_FENCE_RE = re.compile(r"^[ \t]{0,3}(?P<fence>`{3,}|~{3,})")
_SVG_BLOCK_RE = re.compile(r"(?is)<svg\b[^>]*>.*?</svg\s*>")
_HTML_TAG_RE = re.compile(r"(?s)<[^>]*>")
_MARKDOWN_IMAGE_RE = re.compile(r"!\[(?P<label>[^]\n]*)\]\([^\n)]*\)")
_MARKDOWN_REFERENCE_IMAGE_RE = re.compile(
    r"!\[(?P<label>[^]\n]*)\](?:\[(?P<reference>[^]\n]*)\])?(?![ \t]*\()"
)
_MARKDOWN_REFERENCE_DEFINITION_RE = re.compile(
    r"(?m)^ {0,3}\[(?P<label>[^]\n]+)\]:[^\r\n]*(?:\r?\n|$)"
)
_HTML_IMAGE_RE = re.compile(r"(?is)<img\b[^>]*>")


@dataclass(frozen=True, slots=True)
class _Edit:
    start: int
    end: int
    replacement: str
    priority: int = 0


def render_external_source_display_markdown(
    source: Literal["nlab", "stacks", "wikipedia"] | str,
    source_fragment: str,
    source_start_offset: int = 0,
    link_occurrences: Iterable[ExternalSourceLinkOccurrence] = (),
) -> str:
    """Render one exact admitted source fragment as safe, deterministic Markdown.

    Occurrence offsets are absolute offsets in the parent canonical projection.
    Facts which are only partially contained by this fragment are deliberately
    ignored: inventing a partial link would make independently rendered windows
    disagree about their shared source.
    """

    if type(source_fragment) is not str:
        raise TypeError("external-source display source_fragment must be a string")
    if type(source_start_offset) is not int or source_start_offset < 0:
        raise ValueError("external-source display offset must be non-negative")
    normalized_source = source.strip().casefold()
    occurrences = _fragment_occurrences(
        source_fragment, source_start_offset, link_occurrences
    )
    if normalized_source == "nlab":
        return _render_nlab(source_fragment, source_start_offset, occurrences)
    if normalized_source == "stacks":
        return _StacksRenderer(
            source_fragment, source_start_offset, occurrences
        ).render()
    if normalized_source == "wikipedia":
        # The Wikipedia parser has already produced Markdown with protected TeX.
        # Preserve source labels rather than the model's added reading references.
        return _finalize_output(source_fragment)
    raise ValueError(f"unsupported external source: {source!r}")


def _fragment_occurrences(
    text: str,
    source_start: int,
    occurrences: Iterable[ExternalSourceLinkOccurrence],
) -> tuple[ExternalSourceLinkOccurrence, ...]:
    source_end = source_start + len(text)
    selected = sorted(
        (
            occurrence
            for occurrence in occurrences
            if source_start <= occurrence.start_offset
            and occurrence.end_offset <= source_end
        ),
        key=lambda occurrence: (occurrence.start_offset, occurrence.end_offset),
    )
    result: list[ExternalSourceLinkOccurrence] = []
    last_end = source_start
    for occurrence in selected:
        if occurrence.start_offset < last_end:
            continue
        result.append(occurrence)
        last_end = occurrence.end_offset
    return tuple(result)


def _render_nlab(
    text: str,
    source_start: int,
    occurrences: tuple[ExternalSourceLinkOccurrence, ...],
) -> str:
    protected = _markdown_code_spans(text)
    edits: list[_Edit] = []
    for match in _SVG_BLOCK_RE.finditer(text):
        if not _in_spans(match.start(), protected):
            edits.append(
                _Edit(match.start(), match.end(), "\n\n*[Diagram omitted]*\n\n", 90)
            )
    for pattern in (_MARKDOWN_IMAGE_RE, _HTML_IMAGE_RE):
        for match in pattern.finditer(text):
            if not _in_spans(match.start(), protected):
                label = match.groupdict().get("label") or "Remote image"
                edits.append(
                    _Edit(match.start(), match.end(), f"*[{label} omitted]*", 80)
                )
    image_reference_labels: set[str] = set()
    for match in _MARKDOWN_REFERENCE_IMAGE_RE.finditer(text):
        if _in_spans(match.start(), protected):
            continue
        label = match.group("label")
        reference = match.group("reference")
        image_reference_labels.add((reference or label).strip().casefold())
        edits.append(
            _Edit(match.start(), match.end(), f"*[{label or 'Image'} omitted]*", 80)
        )
    for match in _MARKDOWN_REFERENCE_DEFINITION_RE.finditer(text):
        if match.group(
            "label"
        ).strip().casefold() in image_reference_labels and not _in_spans(
            match.start(), protected
        ):
            edits.append(_Edit(match.start(), match.end(), "", 80))
    for match in _NLAB_METADATA_RE.finditer(text):
        if not _in_spans(match.start(), protected):
            edits.append(_Edit(match.start(), match.end(), "", 100))
    for match in _NLAB_DIRECTIVE_OPEN_RE.finditer(text):
        if _in_spans(match.start(), protected):
            continue
        label = _nlab_directive_label(match.group("attributes"))
        edits.append(_Edit(match.start(), match.end(), f"\n**{label}.**\n\n", 60))
    for match in _NLAB_DIRECTIVE_END_RE.finditer(text):
        if not _in_spans(match.start(), protected):
            edits.append(_Edit(match.start(), match.end(), "\n", 60))

    scan = scan_latex_document(text)
    for start, end in scan.math_spans:
        if not _in_spans(start, protected):
            edits.append(_Edit(start, end, _render_math(text[start:end]), 40))
    for occurrence in occurrences:
        start = occurrence.start_offset - source_start
        end = occurrence.end_offset - source_start
        if not _in_spans(start, protected):
            replacement = (
                ""
                if occurrence.relation in {"include", "redirect_alias"}
                else _render_link(occurrence)
            )
            edits.append(_Edit(start, end, replacement, 70))
    for match in _HTML_TAG_RE.finditer(text):
        if not _in_spans(match.start(), protected):
            replacement = _supported_html_tag(match.group())
            edits.append(_Edit(match.start(), match.end(), replacement, 10))
    return _finalize_output(_apply_edits(text, edits))


def _nlab_directive_label(attributes: str) -> str:
    folded = attributes.casefold()
    if re.search(r"(?<!\S)\.proof(?!\S)", folded):
        return "Proof"
    for kind in (
        "theorem",
        "lemma",
        "proposition",
        "corollary",
        "definition",
        "example",
        "remark",
        "warning",
        "axiom",
        "claim",
        "conjecture",
    ):
        if re.search(rf"(?<![a-z]){kind}(?![a-z])", folded):
            return kind.title()
    if ".num_" in folded or ".un_" in folded:
        return "Statement"
    return "Note"


class _StacksRenderer:
    def __init__(
        self,
        text: str,
        source_start: int,
        occurrences: tuple[ExternalSourceLinkOccurrence, ...],
    ) -> None:
        self.text = text
        self.source_start = source_start
        self.occurrences = occurrences
        requested = {
            *_STRUCTURAL_ENVIRONMENTS,
            *_DIAGRAM_ENVIRONMENTS,
            *_BLOCKQUOTE_ENVIRONMENTS,
            *_PLAIN_BLOCK_ENVIRONMENTS,
            *_LABELED_BLOCK_ENVIRONMENTS,
        }
        self.scan = scan_latex_document(text, requested)
        self.environments = tuple(
            sorted(self.scan.environments, key=lambda e: (e.start, -e.end))
        )
        self.links = {
            occurrence.start_offset - source_start: occurrence
            for occurrence in occurrences
        }

    def render(self) -> str:
        return _finalize_output(self._range(0, len(self.text)))

    def _range(
        self,
        start: int,
        end: int,
        *,
        list_kind: str | None = None,
        list_depth: int = 0,
    ) -> str:
        parts: list[str] = []
        cursor = start
        while cursor < end:
            if occurrence := self.links.get(cursor):
                local_end = occurrence.end_offset - self.source_start
                if local_end <= end:
                    parts.append(_render_link(occurrence))
                    cursor = local_end
                    continue
            containing = _span_starting_at(self.scan.protected_spans, cursor, end)
            if containing is not None:
                source = self.text[containing[0] : containing[1]]
                if re.match(r"(?is)\\begin\s*\{comment\}", source):
                    parts.append("\n")
                else:
                    parts.append(_tex_fallback(source, label="Code example"))
                cursor = containing[1]
                continue
            definition = _span_starting_at(self.scan.definition_spans, cursor, end)
            if definition is not None:
                parts.append(
                    _tex_fallback(
                        self.text[definition[0] : definition[1]], label="TeX definition"
                    )
                )
                cursor = definition[1]
                continue
            math_span = _span_starting_at(self.scan.math_spans, cursor, end)
            if math_span is not None:
                parts.append(_render_math(self.text[math_span[0] : math_span[1]]))
                cursor = math_span[1]
                continue
            environment = self._environment_at(cursor, end)
            if environment is not None:
                nested_list_depth = (
                    list_depth + 1
                    if list_kind is not None
                    and environment.base_name.casefold() in _LIST_ENVIRONMENTS
                    else list_depth
                )
                parts.append(
                    self._environment(environment, list_depth=nested_list_depth)
                )
                cursor = environment.end
                continue
            if self.scan.is_commented(cursor):
                line_end = self.text.find("\n", cursor, end)
                if line_end < 0:
                    cursor = end
                else:
                    parts.append("\n")
                    cursor = line_end + 1
                continue
            if self.text[cursor] == "\\":
                rendered = self._command(
                    cursor, end, list_kind=list_kind, list_depth=list_depth
                )
                if rendered is not None:
                    replacement, cursor = rendered
                    parts.append(replacement)
                    continue
            if self.text[cursor] == "{":
                declaration = self._declaration_group(cursor, end)
                if declaration is not None:
                    replacement, cursor = declaration
                    parts.append(replacement)
                    continue
            if self.text[cursor] == "<":
                match = _HTML_TAG_RE.match(self.text, cursor, end)
                if match is not None:
                    parts.append(_supported_html_tag(match.group()))
                    cursor = match.end()
                    continue
            parts.append(self.text[cursor])
            cursor += 1
        return "".join(parts)

    def _declaration_group(self, start: int, end: int) -> tuple[str, int] | None:
        """Project a group whose first token is a legacy font declaration."""

        group = balanced_group_span(self.text, start, "{", "}", end_at=end)
        if group is None:
            return None
        command_start = skip_tex_whitespace_and_comments(self.text, start + 1)
        if command_start >= group[1] - 1 or self.text[command_start] != "\\":
            return None
        command = read_command_name(self.text, command_start)
        if command is None:
            return None
        raw_name, body_start = command
        if raw_name in _ACCENT_COMMANDS:
            accented, body_start = self._accent(body_start, group[1] - 1, raw_name)
            return accented + self._range(body_start, group[1] - 1), group[1]
        formatting = _DECLARATION_FORMATTING_COMMANDS.get(raw_name)
        if formatting is None:
            return None
        body_start = skip_tex_whitespace_and_comments(self.text, body_start)
        body = self._range(body_start, group[1] - 1)
        return _wrap_markdown_formatting(body, *formatting), group[1]

    def _environment_at(self, start: int, end: int) -> LatexEnvironmentSpan | None:
        candidates = [
            env for env in self.environments if env.start == start and env.end <= end
        ]
        return max(candidates, key=lambda env: env.end, default=None)

    def _environment(
        self, environment: LatexEnvironmentSpan, *, list_depth: int
    ) -> str:
        name = environment.base_name.casefold()
        if name in _DIAGRAM_ENVIRONMENTS:
            return "\n\n*[Diagram omitted]*\n\n"
        if name in _LIST_ENVIRONMENTS:
            body = self._range(
                environment.body_start,
                environment.body_end,
                list_kind=name,
                list_depth=list_depth,
            )
            return f"\n{_format_list_body(body, list_depth)}\n"
        if name in _BLOCKQUOTE_ENVIRONMENTS:
            body = self._range(
                environment.body_start,
                environment.body_end,
                list_depth=list_depth,
            ).strip()
            quoted = "\n".join(
                f"> {line}" if line else ">" for line in body.splitlines()
            )
            return f"\n\n{quoted}\n\n"
        if name in _PLAIN_BLOCK_ENVIRONMENTS:
            body = self._range(
                environment.body_start,
                environment.body_end,
                list_depth=list_depth,
            ).strip()
            return f"\n\n{body}\n\n"
        if label := _LABELED_BLOCK_ENVIRONMENTS.get(name):
            body = self._range(
                environment.body_start,
                environment.body_end,
                list_depth=list_depth,
            ).strip()
            return f"\n\n**{label}.**\n\n{body}\n\n"
        if name in _PROOF_ENVIRONMENTS:
            heading = "**Proof.**"
            if optional_title := self._optional_title(environment):
                heading += f" ({optional_title})"
            body = self._range(
                environment.body_start,
                environment.body_end,
                list_depth=list_depth,
            ).strip()
            return f"\n\n{heading}\n\n{body}\n\n"
        statement_type = ENV_TO_TYPE.get(name, name).replace("_", " ").title()
        heading = f"**{statement_type}.**"
        if optional_title := self._optional_title(environment):
            heading += f" ({optional_title})"
        body = self._range(
            environment.body_start,
            environment.body_end,
            list_depth=list_depth,
        ).strip()
        return f"\n\n{heading}\n\n{body}\n\n"

    def _optional_title(self, environment: LatexEnvironmentSpan) -> str:
        if not environment.optional_args:
            return ""
        command = read_command_name(self.text, environment.start)
        if command is None:
            return ""
        _, position = command
        position = skip_tex_whitespace_and_comments(self.text, position)
        name_group = balanced_group_span(
            self.text, position, "{", "}", end_at=environment.body_start
        )
        if name_group is None:
            return ""
        position = skip_tex_whitespace_and_comments(self.text, name_group[1])
        title_group = balanced_group_span(
            self.text, position, "[", "]", end_at=environment.body_start
        )
        if title_group is None:
            return ""
        return self._range(title_group[0] + 1, title_group[1] - 1).strip()

    def _command(
        self,
        start: int,
        end: int,
        *,
        list_kind: str | None,
        list_depth: int,
    ) -> tuple[str, int] | None:
        command = read_command_name(self.text, start)
        if command is None:
            return None
        raw_name, position = command
        name = raw_name.casefold()
        if raw_name == " ":
            return " ", position
        if raw_name == "\\":
            if position < end and self.text[position] == "*":
                position += 1
            spacing_start = skip_tex_whitespace_and_comments(self.text, position)
            spacing = balanced_group_span(
                self.text, spacing_start, "[", "]", end_at=end
            )
            return "  \n", spacing[1] if spacing is not None else position
        if name in {"begin", "end"}:
            environment_group = self._required_group(position, end)
            if (
                environment_group is not None
                and self.text[environment_group[0] + 1 : environment_group[1] - 1]
                .strip()
                .casefold()
                == "document"
            ):
                return "", environment_group[1]
            command_end = self._command_extent(position, end)
            return _tex_fallback(self.text[start:command_end]), command_end
        if name == "item" and list_kind is not None:
            position = skip_tex_whitespace_and_comments(self.text, position)
            label_span = balanced_group_span(self.text, position, "[", "]", end_at=end)
            if label_span is not None:
                label = self._range(label_span[0] + 1, label_span[1] - 1).strip()
                item_start = skip_tex_whitespace_and_comments(self.text, label_span[1])
                indent = "    " * list_depth
                return f"\n{indent}- **{label}:** ", item_start
            marker = "1." if list_kind == "enumerate" else "-"
            return f"\n{'    ' * list_depth}{marker} ", position
        if name in _HEADING_LEVELS:
            if position < end and self.text[position] == "*":
                position += 1
            group = self._required_group(position, end)
            if group is None:
                return _tex_fallback(self.text[start:position]), position
            group_start, group_end = group
            title = self._range(group_start + 1, group_end - 1).strip()
            heading_end = _consume_one_line_ending(self.text, group_end, end)
            return f"\n\n{'#' * _HEADING_LEVELS[name]} {title}\n\n", heading_end
        if name in _FORMATTING_COMMANDS:
            group = self._required_group(position, end)
            if group is None:
                return _tex_inline_fallback(self.text[start:position]), position
            group_start, group_end = group
            content = self._range(group_start + 1, group_end - 1)
            before, after = _FORMATTING_COMMANDS[name]
            return _wrap_markdown_formatting(content, before, after), group_end
        if raw_name in _FONT_DECLARATION_COMMANDS:
            return "", position
        if raw_name in _ACCENT_COMMANDS:
            return self._accent(position, end, raw_name)
        if name in {"footnote", "footnotetext"}:
            option_start = skip_tex_whitespace_and_comments(self.text, position)
            option = balanced_group_span(self.text, option_start, "[", "]", end_at=end)
            if option is not None:
                position = option[1]
            group = self._required_group(position, end)
            if group is not None:
                content = self._range(group[0] + 1, group[1] - 1).strip()
                return (f" ({content})" if content else "", group[1])
        if name in {"footnotemark", "phantomsection", "tableofcontents"}:
            return "", position
        if name in {"textsubscript", "textsuperscript"}:
            group = self._required_group(position, end)
            if group is not None:
                return self._range(group[0] + 1, group[1] - 1), group[1]
        if name == "hyperref":
            option_start = skip_tex_whitespace_and_comments(self.text, position)
            option = balanced_group_span(self.text, option_start, "[", "]", end_at=end)
            if option is not None:
                group = self._required_group(option[1], end)
                if group is not None:
                    return self._range(group[0] + 1, group[1] - 1), group[1]
        if name in {"cite", "citet", "citep"}:
            option_start = skip_tex_whitespace_and_comments(self.text, position)
            option = balanced_group_span(self.text, option_start, "[", "]", end_at=end)
            locator = ""
            if option is not None:
                locator = self._range(option[0] + 1, option[1] - 1).strip()
                position = option[1]
            group = self._required_group(position, end)
            if group is not None:
                keys = self.text[group[0] + 1 : group[1] - 1].strip()
                label = f"{keys}, {locator}" if locator else keys
                return f"[{label}]", group[1]
        if name in {"autoref", "cref", "eqref", "nameref", "pageref", "ref"}:
            group = self._required_group(position, end)
            if group is not None:
                label = self.text[group[0] + 1 : group[1] - 1].strip()
                return (f"({label})" if name == "eqref" else label), group[1]
        if name == "texttt":
            group = self._required_group(position, end)
            if group is not None:
                value = self.text[group[0] + 1 : group[1] - 1]
                return _markdown_code_span(value), group[1]
        if name in {"href", "url"}:
            # Valid admitted forms normally have occurrence facts. Preserve a
            # readable label for malformed/unresolved forms without trusting HTML.
            first = self._required_group(position, end)
            if first is not None:
                if name == "url":
                    url = self.text[first[0] + 1 : first[1] - 1]
                    return (_safe_external_link(url, url), first[1])
                second = self._required_group(first[1], end)
                if second is not None:
                    url = self.text[first[0] + 1 : first[1] - 1]
                    label = self._range(second[0] + 1, second[1] - 1)
                    return (_safe_external_link(label, url), second[1])
        if name == "label":
            group = self._required_group(position, end)
            return ("", group[1]) if group is not None else ("", position)
        if name in _LAYOUT_COMMANDS:
            if name in {"newline", "linebreak"}:
                if name == "linebreak":
                    argument_start = skip_tex_whitespace_and_comments(
                        self.text, position
                    )
                    argument = balanced_group_span(
                        self.text, argument_start, "[", "]", end_at=end
                    )
                    if argument is not None:
                        position = argument[1]
                return "  \n", position
            return ("\n" if name in {"par", "break"} else "", position)
        if name in _LAYOUT_GROUP_COMMANDS or name in _DOCUMENT_COMMANDS:
            return "", self._command_extent(position, end, max_groups=2)
        if name in _DIAGRAM_COMMANDS:
            return "*[Diagram omitted]*", self._command_extent(
                position, end, max_groups=2
            )
        if name in {"%", "#", "&", "_", "{", "}", "$"}:
            return raw_name, position
        command_end = self._command_extent(position, end)
        source = self.text[start:command_end]
        return _tex_inline_fallback(source), command_end

    def _accent(self, position: int, end: int, name: str) -> tuple[str, int]:
        character_start = skip_tex_whitespace_and_comments(self.text, position)
        group = balanced_group_span(self.text, character_start, "{", "}", end_at=end)
        if group is not None:
            base = self._range(group[0] + 1, group[1] - 1)
            next_position = group[1]
        elif character_start < end:
            base = self.text[character_start]
            next_position = character_start + 1
        else:
            return _tex_inline_fallback(f"\\{name}"), position
        if len(base) != 1:
            return base, next_position
        return unicodedata.normalize(
            "NFC", base + _ACCENT_COMMANDS[name]
        ), next_position

    def _required_group(self, position: int, end: int) -> tuple[int, int] | None:
        position = skip_tex_whitespace_and_comments(self.text, position)
        return balanced_group_span(self.text, position, "{", "}", end_at=end)

    def _command_extent(self, position: int, end: int, *, max_groups: int = 3) -> int:
        cursor = position
        for _ in range(max_groups):
            group_start = skip_tex_whitespace_and_comments(self.text, cursor)
            opener = self.text[group_start] if group_start < end else ""
            closer = "]" if opener == "[" else "}" if opener == "{" else ""
            if not closer:
                break
            span = balanced_group_span(
                self.text, group_start, opener, closer, end_at=end
            )
            if span is None:
                break
            cursor = span[1]
        return max(position, cursor)


def _render_math(source: str) -> str:
    source = _strip_complete_math_labels(source)
    if _contains_complete_math_diagram(source):
        return _tex_fallback(source, label="Diagram")
    if source.startswith(r"\(") and source.endswith(r"\)"):
        return f"${source[2:-2]}$"
    if source.startswith(r"\[") and source.endswith(r"\]"):
        return f"$$\n{source[2:-2]}\n$$"
    match = EQUATION_ENV_PATTERN.fullmatch(source)
    if match is None:
        return source
    name = match.group("env").casefold()
    body = match.group("body")
    if name == "alignat":
        argument_start = skip_tex_whitespace_and_comments(body, 0)
        argument = balanced_group_span(body, argument_start, "{", "}")
        if (
            argument is not None
            and body[argument[0] + 1 : argument[1] - 1].strip().isdigit()
        ):
            body = body[argument[1] :]
    if name in {"align", "alignat", "flalign", "eqnarray", "ieeeeqnarray", "multline"}:
        body = f"\\begin{{aligned}}{body}\\end{{aligned}}"
    elif name in {"gather", "gathered"}:
        body = f"\\begin{{gathered}}{body}\\end{{gathered}}"
    elif name in {"split", "aligned"}:
        body = f"\\begin{{{name}}}{body}\\end{{{name}}}"
    return f"$$\n{body}\n$$"


def _strip_complete_math_labels(source: str) -> str:
    scan = scan_latex_document(source)
    edits: list[_Edit] = []
    position = 0
    while True:
        start = source.find("\\", position)
        if start < 0:
            break
        position = start + 1
        if (
            scan.is_commented(start)
            or is_escaped(source, start)
            or _in_spans(start, scan.protected_spans)
            or _in_spans(start, scan.definition_spans)
        ):
            continue
        command = read_command_name(source, start)
        if command is None or command[0].casefold() != "label":
            continue
        group_start = skip_tex_whitespace_and_comments(source, command[1])
        group = balanced_group_span(source, group_start, "{", "}")
        if group is None:
            continue
        edits.append(_Edit(start, group[1], ""))
        position = group[1]
    return _apply_edits(source, edits)


def _contains_complete_math_diagram(source: str) -> bool:
    body = _math_body(source)
    scan = scan_latex_document(body, _DIAGRAM_ENVIRONMENTS)
    if any(
        environment.base_name.casefold() in _DIAGRAM_ENVIRONMENTS
        for environment in scan.environments
    ):
        return True

    position = 0
    while True:
        start = body.find("\\", position)
        if start < 0:
            return False
        position = start + 1
        if (
            scan.is_commented(start)
            or is_escaped(body, start)
            or _in_spans(start, scan.protected_spans)
            or _in_spans(start, scan.definition_spans)
        ):
            continue
        command = read_command_name(body, start)
        if command is None or command[0].casefold() not in _DIAGRAM_COMMANDS:
            continue
        command_end = _complete_diagram_command_end(
            body, command[1], command_name=command[0].casefold()
        )
        if command_end is not None:
            return True


def _math_body(source: str) -> str:
    if source.startswith("$$") and source.endswith("$$"):
        return source[2:-2]
    if source.startswith("$") and source.endswith("$"):
        return source[1:-1]
    if source.startswith(r"\(") and source.endswith(r"\)"):
        return source[2:-2]
    if source.startswith(r"\[") and source.endswith(r"\]"):
        return source[2:-2]
    match = EQUATION_ENV_PATTERN.fullmatch(source)
    return match.group("body") if match is not None else source


def _complete_diagram_command_end(
    source: str,
    position: int,
    *,
    command_name: str,
) -> int | None:
    cursor = position
    if cursor < len(source) and source[cursor] == "*":
        cursor += 1
    cursor = skip_tex_whitespace_and_comments(source, cursor)
    if command_name == "xymatrix" and cursor < len(source) and source[cursor] == "@":
        group_start = source.find("{", cursor, min(len(source), cursor + 128))
        if group_start < 0:
            return None
        cursor = group_start
    has_required_group = False
    for _ in range(3):
        group_start = skip_tex_whitespace_and_comments(source, cursor)
        opener = source[group_start] if group_start < len(source) else ""
        closer = "]" if opener == "[" else "}" if opener == "{" else ""
        if not closer:
            break
        group = balanced_group_span(source, group_start, opener, closer)
        if group is None:
            return None
        has_required_group = has_required_group or opener == "{"
        cursor = group[1]
    return cursor if has_required_group else None


def _render_link(occurrence: ExternalSourceLinkOccurrence) -> str:
    display = occurrence.display_text.strip() or occurrence.raw_target
    if occurrence.relation == "external":
        return _safe_external_link(
            display, occurrence.raw_target, fragment=occurrence.fragment
        )
    if occurrence.target is None:
        return display
    target = occurrence.target
    if occurrence.syntax == "stacks_ref" and display == occurrence.raw_target:
        display = target.title
    url: str | None = None
    if target.source == "nlab":
        slug = quote(target.title.replace(" ", "+"), safe="+")
        url = f"https://ncatlab.org/nlab/show/{slug}"
    elif target.source == "stacks" and target.section_key:
        tag = target.section_key.removeprefix("tag:")
        if re.fullmatch(r"[0-9A-Za-z]{4}", tag):
            url = f"https://stacks.math.columbia.edu/tag/{tag}"
    elif target.source == "wikipedia":
        article = quote(target.article.replace(" ", "_"), safe="_()")
        url = f"https://en.wikipedia.org/wiki/{article}"
    if url is not None:
        url = _append_fragment(url, occurrence.fragment, source=target.source)
    return _markdown_link(display, url) if url else display


def _safe_external_link(
    label: str,
    target: str,
    *,
    fragment: str | None = None,
) -> str:
    try:
        parsed = urlparse(target.strip())
        hostname = parsed.hostname
        _ = parsed.port
    except ValueError:
        return label
    if (
        parsed.scheme.casefold() not in {"http", "https"}
        or hostname is None
        or parsed.username is not None
        or parsed.password is not None
    ):
        return label
    selected_fragment = fragment if fragment is not None else parsed.fragment or None
    base_url = parsed._replace(fragment="").geturl()
    return _markdown_link(label, _append_fragment(base_url, selected_fragment))


def _append_fragment(
    url: str,
    fragment: str | None,
    *,
    source: str | None = None,
) -> str:
    if fragment is None or not fragment.strip():
        return url
    value = fragment.strip()
    if source == "nlab":
        value = value.replace(" ", "+")
        encoded = _quote_fragment(value, safe="+-._~")
    elif source == "wikipedia":
        value = value.replace(" ", "_")
        encoded = _quote_fragment(value, safe="_-.~")
    else:
        encoded = _quote_fragment(value, safe="-._~")
    return f"{url}#{encoded}"


def _quote_fragment(value: str, *, safe: str) -> str:
    """Quote fragment text while preserving already-valid percent escapes."""

    parts: list[str] = []
    cursor = 0
    for match in re.finditer(r"%[0-9A-Fa-f]{2}", value):
        parts.append(quote(value[cursor : match.start()], safe=safe))
        parts.append(match.group())
        cursor = match.end()
    parts.append(quote(value[cursor:], safe=safe))
    return "".join(parts)


def _markdown_link(label: str, url: str | None) -> str:
    if not url:
        return label
    safe_label = label.replace("[", r"\[").replace("]", r"\]")
    safe_url = url.replace("(", "%28").replace(")", "%29").replace(" ", "%20")
    return f"[{safe_label}]({safe_url})"


def _supported_html_tag(tag: str) -> str:
    normalized = re.sub(r"\s+", " ", tag.strip()).casefold()
    if re.fullmatch(r"<br\s*/?>", normalized):
        return "  \n"
    if re.fullmatch(r"</?(?:p|div)\s*>", normalized):
        return "\n\n"
    if re.fullmatch(r"<(?:strong|b)\s*>", normalized) or re.fullmatch(
        r"</(?:strong|b)\s*>", normalized
    ):
        return "**"
    if re.fullmatch(r"<(?:em|i)\s*>", normalized) or re.fullmatch(
        r"</(?:em|i)\s*>", normalized
    ):
        return "*"
    if re.fullmatch(r"</?code\s*>", normalized):
        return "`"
    return html.escape(tag, quote=False)


def _wrap_markdown_formatting(content: str, before: str, after: str) -> str:
    if not before and not after:
        return content
    match = re.fullmatch(r"(?s)(\s*)(.*?)(\s*)", content)
    if match is None or not match.group(2):
        return content
    return f"{match.group(1)}{before}{match.group(2)}{after}{match.group(3)}"


def _markdown_code_span(source: str) -> str:
    longest_run = max(
        (len(match.group()) for match in re.finditer(r"`+", source)), default=0
    )
    ticks = "`" * max(1, longest_run + 1)
    padding = " " if source.startswith("`") or source.endswith("`") else ""
    return f"{ticks}{padding}{source}{padding}{ticks}"


def _tex_inline_fallback(source: str) -> str:
    if "\n" in source or "\r" in source:
        return _tex_fallback(source)
    return _markdown_code_span(source)


def _tex_fallback(source: str, *, label: str | None = None) -> str:
    heading = f"*{label}:*\n" if label else ""
    longest_run = max(
        (len(match.group()) for match in re.finditer(r"`+", source)), default=0
    )
    fence = "`" * max(3, longest_run + 1)
    return f"\n\n{heading}{fence}tex\n{source}\n{fence}\n\n"


def _format_list_body(body: str, list_depth: int) -> str:
    """Keep nested markers and attach multiline prose to the owning item."""

    body = body.strip("\r\n")
    continuation = "    " * (list_depth + 1)
    current_marker = re.compile(rf"^ {{0,{list_depth * 4}}}(?:-|1\.) ")
    nested_marker = re.compile(rf"^ {{{(list_depth + 1) * 4},}}(?:-|1\.) ")
    lines: list[str] = []
    seen_item = False
    for line in body.splitlines(keepends=True):
        content = line.rstrip("\r\n")
        newline = line[len(content) :]
        if current_marker.match(content):
            seen_item = True
        elif seen_item and content.strip() and not nested_marker.match(content):
            content = continuation + content.lstrip()
        lines.append(content + newline)
    return "".join(lines).rstrip("\r\n")


def _consume_one_line_ending(text: str, position: int, end: int) -> int:
    if position < end and text[position] == "\r":
        position += 1
    if position < end and text[position] == "\n":
        position += 1
    return position


def _markdown_code_spans(text: str) -> tuple[tuple[int, int], ...]:
    spans: list[tuple[int, int]] = []
    offset = 0
    fence_start: int | None = None
    fence_character: str | None = None
    fence_length = 0
    for line in text.splitlines(keepends=True):
        match = _FENCE_RE.match(line)
        if match is not None:
            marker = match.group("fence")
            if fence_start is None:
                fence_start = offset
                fence_character = marker[0]
                fence_length = len(marker)
            elif marker[0] == fence_character and len(marker) >= fence_length:
                spans.append((fence_start, offset + len(line)))
                fence_start = None
                fence_character = None
                fence_length = 0
        offset += len(line)
    if fence_start is not None:
        spans.append((fence_start, len(text)))
    spans.extend(_markdown_inline_code_spans(text, blocked=tuple(spans)))
    return tuple(sorted(spans))


def _markdown_inline_code_spans(
    text: str,
    *,
    blocked: tuple[tuple[int, int], ...] = (),
) -> tuple[tuple[int, int], ...]:
    """Return exact-run inline-code spans outside authoritative fenced blocks."""

    spans: list[tuple[int, int]] = []
    blocked_index = 0
    position = 0
    while position < len(text):
        while blocked_index < len(blocked) and blocked[blocked_index][1] <= position:
            blocked_index += 1
        if blocked_index < len(blocked) and blocked[blocked_index][0] <= position:
            position = blocked[blocked_index][1]
            blocked_index += 1
            continue

        segment_end = (
            blocked[blocked_index][0] if blocked_index < len(blocked) else len(text)
        )
        runs: list[tuple[int, int, bool]] = []
        while position < segment_end:
            run_start = text.find("`", position, segment_end)
            if run_start < 0:
                position = segment_end
                break
            run_end = run_start + 1
            while run_end < segment_end and text[run_end] == "`":
                run_end += 1
            runs.append(
                (
                    run_start,
                    run_end,
                    _is_markdown_backtick_escaped(text, run_start),
                )
            )
            position = run_end

        next_run_by_length: dict[int, int] = {}
        matching_closers: list[int | None] = [None] * len(runs)
        for run_index in range(len(runs) - 1, -1, -1):
            run_start, run_end, opener_is_escaped = runs[run_index]
            opening_start = run_start + int(opener_is_escaped)
            opening_length = run_end - opening_start
            if opening_length:
                matching_closers[run_index] = next_run_by_length.get(opening_length)
            # Backslashes are literal after an opener, so the whole physical run
            # remains eligible to close an earlier span.
            next_run_by_length[run_end - run_start] = run_index

        run_index = 0
        while run_index < len(runs):
            closing_index = matching_closers[run_index]
            if closing_index is None:
                run_index += 1
                continue
            opening_start = runs[run_index][0] + int(runs[run_index][2])
            spans.append((opening_start, runs[closing_index][1]))
            run_index = closing_index + 1
    return tuple(spans)


def _is_markdown_backtick_escaped(text: str, position: int) -> bool:
    backslashes = 0
    cursor = position - 1
    while cursor >= 0 and text[cursor] == "\\":
        backslashes += 1
        cursor -= 1
    return backslashes % 2 == 1


def _span_starting_at(
    spans: Iterable[tuple[int, int]], start: int, end: int
) -> tuple[int, int] | None:
    return next((span for span in spans if span[0] == start and span[1] <= end), None)


def _in_spans(position: int, spans: Iterable[tuple[int, int]]) -> bool:
    return any(start <= position < end for start, end in spans)


def _apply_edits(text: str, edits: Iterable[_Edit]) -> str:
    selected: list[_Edit] = []
    for edit in sorted(edits, key=lambda item: (item.start, -item.priority, -item.end)):
        if edit.start < 0 or edit.end <= edit.start or edit.end > len(text):
            continue
        if selected and edit.start < selected[-1].end:
            continue
        selected.append(edit)
    parts: list[str] = []
    cursor = 0
    for edit in selected:
        parts.extend((text[cursor : edit.start], edit.replacement))
        cursor = edit.end
    parts.append(text[cursor:])
    return "".join(parts)


def _finalize_output(value: str) -> str:
    """Trim projection framing without rewriting protected source contents."""

    return value.strip()


__all__ = [
    "DISPLAY_MARKDOWN_CONTRACT_VERSION",
    "EXTERNAL_SOURCE_DISPLAY_MARKDOWN_CONTRACT_VERSION",
    "render_external_source_display_markdown",
]
