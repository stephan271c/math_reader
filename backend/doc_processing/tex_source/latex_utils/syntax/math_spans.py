"""Discover math regions that should be treated as opaque TeX content.

High-level scanning returns merged half-open source spans and ignores macro
definitions and verbatim-like environments. Lower-level scanners honor the
``ignored_spans`` supplied by their caller.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable

from .comments import CommentIndex, is_position_commented

from .definitions import collect_latex_definition_spans
from .groups import is_escaped
from .spans import is_position_in_spans, merge_spans

EQUATION_ENV_NAMES = (
    "equation",
    "align",
    "alignat",
    "flalign",
    "gather",
    "gathered",
    "multline",
    "split",
    "aligned",
    "eqnarray",
    "displaymath",
    "ieeeeqnarray",
)
_COMMAND_GROUP_GAP = r"(?:\s|%[^\n]*(?:\n|$))*"

EQUATION_ENV_PATTERN = re.compile(
    rf"\\begin{_COMMAND_GROUP_GAP}\{{(?P<env>equation|align|alignat|flalign|gather|gathered|multline|split|aligned|eqnarray|displaymath|ieeeeqnarray)(?P<star>\*?)\}}"
    r"(?P<body>.*?)"
    rf"\\end{_COMMAND_GROUP_GAP}\{{(?P=env)(?P=star)\}}",
    re.DOTALL | re.IGNORECASE,
)

EQUATION_ENV_TOKEN_RE = re.compile(
    rf"\\(?P<kind>begin|end){_COMMAND_GROUP_GAP}\{{(?P<env>equation|align|alignat|flalign|gather|gathered|multline|split|aligned|eqnarray|displaymath|ieeeeqnarray)(?P<star>\*?)\}}",
    re.IGNORECASE,
)

PROTECTED_ENV_NAMES = (
    "verbatim",
    "verbatim*",
    "lstlisting",
    "minted",
    "filecontents",
    "filecontents*",
    "comment",
)


def _span_containing(
    spans: Iterable[tuple[int, int]], pos: int
) -> tuple[int, int] | None:
    for start, end in spans:
        if start <= pos < end:
            return start, end
    return None


def collect_latex_protected_spans(
    tex_content: str,
    *,
    is_commented: Callable[[int], bool] | None = None,
    ignored_spans: Iterable[tuple[int, int]] = (),
) -> list[tuple[int, int]]:
    """Collect verbatim-like regions where TeX syntax should not be parsed."""
    ignored = merge_spans(ignored_spans)
    names = "|".join(re.escape(name) for name in PROTECTED_ENV_NAMES)
    begin_re = re.compile(
        rf"\\begin{_COMMAND_GROUP_GAP}\{{(?P<env>{names})\}}", re.IGNORECASE
    )

    spans: list[tuple[int, int]] = []
    pos = 0
    while pos < len(tex_content):
        match = begin_re.search(tex_content, pos)
        if match is None:
            break
        commented = (
            is_commented(match.start())
            if is_commented is not None
            else is_position_commented(tex_content, match.start())
        )
        if (
            commented
            or is_escaped(tex_content, match.start())
            or is_position_in_spans(ignored, match.start())
        ):
            pos = match.end()
            continue

        env_name = match.group("env")
        end_re = re.compile(
            rf"\\end{_COMMAND_GROUP_GAP}\{{{re.escape(env_name)}\}}",
            re.IGNORECASE,
        )
        end_match = end_re.search(tex_content, match.end())
        if end_match is None:
            spans.append((match.start(), len(tex_content)))
            break

        spans.append((match.start(), end_match.end()))
        pos = end_match.end()

    return merge_spans(spans)


def _default_ignored_spans(
    tex_content: str, is_commented: Callable[[int], bool] | None = None
) -> list[tuple[int, int]]:
    if is_commented is None:
        return collect_latex_nonexecuted_spans(tex_content)
    definitions = collect_latex_definition_spans(
        tex_content,
        is_commented=is_commented,
    )
    return merge_spans(
        definitions
        + collect_latex_protected_spans(
            tex_content,
            is_commented=is_commented,
            ignored_spans=definitions,
        )
    )


def collect_latex_nonexecuted_spans(tex_content: str) -> list[tuple[int, int]]:
    """Collect comments, protected regions, and definition bodies once."""

    comments = CommentIndex.from_text(tex_content)
    definitions = collect_latex_definition_spans(
        tex_content,
        is_commented=comments.contains,
    )
    return merge_spans(
        list(comments.spans)
        + definitions
        + collect_latex_protected_spans(
            tex_content,
            is_commented=comments.contains,
            ignored_spans=definitions,
        )
    )


def collect_latex_environment_math_spans(
    tex_content: str,
    *,
    ignored_spans: Iterable[tuple[int, int]] | None = None,
    is_commented: Callable[[int], bool] | None = None,
) -> list[tuple[int, int]]:
    """Collect equation-like environment spans using nested begin/end tokens."""
    ignored = merge_spans(ignored_spans or [])
    spans: list[tuple[int, int]] = []
    stack: list[tuple[str, int]] = []

    for match in EQUATION_ENV_TOKEN_RE.finditer(tex_content):
        token_start = match.start()
        if is_position_in_spans(ignored, token_start):
            continue
        if (
            is_commented(token_start)
            if is_commented is not None
            else is_position_commented(tex_content, token_start)
        ):
            continue
        if is_escaped(tex_content, token_start):
            continue

        env_name = f"{match.group('env').lower()}{match.group('star') or ''}"
        kind = match.group("kind").lower()
        if kind == "begin":
            stack.append((env_name, token_start))
            continue

        for index in range(len(stack) - 1, -1, -1):
            begin_env, begin_start = stack[index]
            if begin_env != env_name:
                continue
            spans.append((begin_start, match.end()))
            del stack[index:]
            break

    return merge_spans(spans)


def collect_latex_delimited_math_spans(
    tex_content: str,
    *,
    ignored_spans: Iterable[tuple[int, int]] | None = None,
    is_commented: Callable[[int], bool] | None = None,
) -> list[tuple[int, int]]:
    """Collect ``$``, ``$$``, ``\\(...)``, and ``\\[...]`` math spans."""
    ignored = (
        merge_spans(ignored_spans)
        if ignored_spans is not None
        else _default_ignored_spans(tex_content, is_commented)
    )
    spans: list[tuple[int, int]] = []
    pos = 0
    while pos < len(tex_content):
        ignored_span = _span_containing(ignored, pos)
        if ignored_span is not None:
            pos = ignored_span[1]
            continue

        if (
            is_commented(pos)
            if is_commented is not None
            else is_position_commented(tex_content, pos)
        ):
            # A comment masks the rest of the TeX line; scanning resumes on the
            # next line so delimiters in comments do not capture real content.
            line_end = tex_content.find("\n", pos)
            pos = len(tex_content) if line_end < 0 else line_end + 1
            continue

        delimiter: str | None = None
        close_delimiter: str | None = None
        if tex_content.startswith(r"\(", pos) and not is_escaped(tex_content, pos):
            delimiter = r"\("
            close_delimiter = r"\)"
        elif tex_content.startswith(r"\[", pos) and not is_escaped(tex_content, pos):
            delimiter = r"\["
            close_delimiter = r"\]"
        elif tex_content.startswith("$$", pos) and not is_escaped(tex_content, pos):
            delimiter = "$$"
            close_delimiter = "$$"
        elif tex_content[pos] == "$" and not is_escaped(tex_content, pos):
            delimiter = "$"
            close_delimiter = "$"

        if delimiter is None or close_delimiter is None:
            pos += 1
            continue

        search_pos = pos + len(delimiter)
        while search_pos < len(tex_content):
            end = tex_content.find(close_delimiter, search_pos)
            if end < 0:
                pos += len(delimiter)
                break
            ignored_close_span = _span_containing(ignored, end)
            if ignored_close_span is not None:
                search_pos = ignored_close_span[1]
                continue
            if not is_escaped(tex_content, end):
                spans.append((pos, end + len(close_delimiter)))
                pos = end + len(close_delimiter)
                break
            search_pos = end + len(close_delimiter)
        else:
            pos += len(delimiter)

    return merge_spans(spans)


def collect_latex_math_spans(tex_content: str) -> list[tuple[int, int]]:
    ignored_spans = _default_ignored_spans(tex_content)
    spans = collect_latex_environment_math_spans(
        tex_content, ignored_spans=ignored_spans
    )
    spans.extend(
        collect_latex_delimited_math_spans(tex_content, ignored_spans=ignored_spans)
    )
    return merge_spans(spans)


__all__ = [
    "EQUATION_ENV_NAMES",
    "EQUATION_ENV_PATTERN",
    "collect_latex_environment_math_spans",
    "collect_latex_delimited_math_spans",
    "collect_latex_math_spans",
    "collect_latex_nonexecuted_spans",
    "collect_latex_protected_spans",
]
