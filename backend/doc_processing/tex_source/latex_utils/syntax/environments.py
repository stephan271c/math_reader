"""Best-effort structural scanning for statement-like LaTeX environments.

The scan reports source spans for real begin/end pairs while treating
definitions, protected environments, and math as blocked regions. It is a
heuristic extractor, not a TeX expansion engine, so ambiguous or malformed
structure is skipped rather than repaired.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Iterable

from .comments import CommentIndex, is_position_commented

from ..statements.proof import PROOF_MARKERS
from .definitions import collect_latex_definition_spans
from .groups import (
    balanced_group_span,
    is_escaped,
    read_command_name,
    skip_tex_whitespace_and_comments,
)
from .math_spans import (
    EQUATION_ENV_NAMES,
    collect_latex_delimited_math_spans,
    collect_latex_environment_math_spans,
    collect_latex_protected_spans,
)
from .spans import is_position_in_spans, merge_spans


@dataclass(frozen=True)
class LatexEnvironmentSpan:
    """Half-open source span for a matched environment and its body."""

    name: str
    start: int
    end: int
    body_start: int
    body_end: int
    optional_args: tuple[str, ...] = ()

    @property
    def base_name(self) -> str:
        return self.name[:-1] if self.name.endswith("*") else self.name

    def source(self, tex_content: str) -> str:
        return tex_content[self.start : self.end]

    def body(self, tex_content: str) -> str:
        return tex_content[self.body_start : self.body_end]


@dataclass(frozen=True, slots=True)
class LatexDocumentScan:
    """Shared structural index used by statement and proof extractors."""

    environments: tuple[LatexEnvironmentSpan, ...]
    definition_spans: tuple[tuple[int, int], ...]
    math_spans: tuple[tuple[int, int], ...]
    protected_spans: tuple[tuple[int, int], ...]
    blocked_spans: tuple[tuple[int, int], ...]
    comment_index: CommentIndex

    def is_commented(self, pos: int) -> bool:
        return self.comment_index.contains(pos)


@dataclass(frozen=True, slots=True)
class _EnvironmentToken:
    kind: str
    name: str
    start: int
    end: int


def _read_environment_token_at(text: str, start: int) -> _EnvironmentToken | None:
    command = read_command_name(text, start)
    if command is None:
        return None
    raw_kind, pos = command
    kind = raw_kind.casefold()
    if kind not in {"begin", "end"}:
        return None
    pos = skip_tex_whitespace_and_comments(text, pos)
    group = balanced_group_span(text, pos, "{", "}")
    if group is None:
        return None
    group_start, end = group
    name = text[group_start + 1 : end - 1].strip()
    if not name or "\\" in name:
        return None
    return _EnvironmentToken(kind=kind, name=name, start=start, end=end)


def _iter_environment_tokens(
    text: str, start: int = 0, end: int | None = None
) -> Iterable[_EnvironmentToken]:
    limit = len(text) if end is None else end
    pos = start
    while True:
        token_start = text.find("\\", pos, limit)
        if token_start < 0:
            return
        pos = token_start + 1
        token = _read_environment_token_at(text, token_start)
        if token is None or token.end > limit:
            continue
        pos = token.end
        yield token


def first_unmasked_proof_marker(
    text: str,
    *,
    ignored_spans: Iterable[tuple[int, int]] = (),
    start: int = 0,
    end: int | None = None,
) -> int | None:
    """Find the first proof marker outside comments and caller-supplied masks."""
    ignored = list(ignored_spans)
    end_pos = len(text) if end is None else end
    first_pos: int | None = None
    for marker in PROOF_MARKERS:
        for match in marker.finditer(text, start, end_pos):
            pos = match.start()
            if is_position_in_spans(ignored, pos):
                continue
            if is_position_commented(text, pos):
                continue
            if first_pos is None or pos < first_pos:
                first_pos = pos
    return first_pos


def _read_optional_args(text: str, pos: int) -> tuple[int, tuple[str, ...]]:
    args: list[str] = []
    while True:
        arg_start = skip_tex_whitespace_and_comments(text, pos)
        span = balanced_group_span(text, arg_start, "[", "]")
        if span is None:
            return pos, tuple(args)
        start, end = span
        args.append(text[start + 1 : end - 1])
        pos = end


def _read_begin_at(
    text: str, start: int
) -> tuple[str, int, int, tuple[str, ...]] | None:
    token = _read_environment_token_at(text, start)
    if token is None or token.kind != "begin":
        return None
    body_start, optional_args = _read_optional_args(text, token.end)
    return token.name, token.end, body_start, optional_args


def _find_environment_end(
    text: str,
    *,
    env_name: str,
    search_start: int,
    ignored_spans: list[tuple[int, int]],
    is_commented: Callable[[int], bool],
) -> tuple[int, int] | None:
    depth = 1
    for token in _iter_environment_tokens(text, search_start):
        token_start = token.start
        if is_position_in_spans(ignored_spans, token_start):
            continue
        if is_commented(token_start):
            continue
        if is_escaped(text, token_start):
            continue
        if token.name != env_name:
            continue

        if token.kind == "begin":
            depth += 1
            continue

        depth -= 1
        if depth == 0:
            return token.start, token.end
    return None


def _environment_span_at(
    text: str,
    start: int,
    ignored_spans: list[tuple[int, int]],
    is_commented: Callable[[int], bool],
) -> LatexEnvironmentSpan | None:
    if is_position_in_spans(ignored_spans, start):
        return None
    if is_commented(start):
        return None

    begin = _read_begin_at(text, start)
    if begin is None:
        return None
    env_name, begin_end, body_start, optional_args = begin
    env_end = _find_environment_end(
        text,
        env_name=env_name,
        search_start=begin_end,
        ignored_spans=ignored_spans,
        is_commented=is_commented,
    )
    if env_end is None:
        return None
    body_end, end = env_end
    return LatexEnvironmentSpan(
        name=env_name,
        start=start,
        end=end,
        body_start=body_start,
        body_end=body_end,
        optional_args=optional_args,
    )


def _normalized_environment_names(environment_names: Iterable[str]) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for raw_name in environment_names:
        name = raw_name.strip()
        if not name:
            continue
        candidates = [name]
        if not name.endswith("*"):
            candidates.append(f"{name}*")
        for candidate in candidates:
            if candidate not in seen:
                seen.add(candidate)
                names.append(candidate)
    return names


def _regex_environment_starts(
    tex_content: str, environment_names: Iterable[str]
) -> set[int]:
    names = {name for name in environment_names}
    return {
        token.start
        for token in _iter_environment_tokens(tex_content)
        if token.kind == "begin" and token.name in names
    }


def _statement_structural_names(environment_names: Iterable[str]) -> list[str]:
    equation_names = _normalized_environment_names(EQUATION_ENV_NAMES)
    equation_lookup = set(equation_names)
    names: list[str] = []
    for name in _normalized_environment_names(environment_names):
        if name in equation_lookup:
            continue
        if name in {"proof", "proof*"}:
            continue
        names.append(name)
    return names


def _filter_suspicious_delimited_math_spans(
    tex_content: str,
    spans: Iterable[tuple[int, int]],
    *,
    structural_environment_names: Iterable[str],
    ignored_spans: Iterable[tuple[int, int]],
    is_commented: Callable[[int], bool],
) -> list[tuple[int, int]]:
    """Drop malformed-looking delimited spans that cross real statement tokens."""
    ignored = merge_spans(ignored_spans)
    structural_names = {name for name in structural_environment_names}
    if not structural_names:
        return list(spans)

    filtered: list[tuple[int, int]] = []
    for start, end in spans:
        if "\n" not in tex_content[start:end]:
            filtered.append((start, end))
            continue

        has_structural_token = False
        for token in _iter_environment_tokens(tex_content, start, end):
            token_start = token.start
            if token.name not in structural_names:
                continue
            if is_position_in_spans(ignored, token_start):
                continue
            if is_commented(token_start):
                continue
            if is_escaped(tex_content, token_start):
                continue
            has_structural_token = True
            break

        if not has_structural_token:
            filtered.append((start, end))

    return filtered


def scan_latex_document(
    tex_content: str,
    environment_names: Iterable[str] | None = None,
) -> LatexDocumentScan:
    """Build a structural scan without expanding arbitrary TeX macros."""
    names = _normalized_environment_names(environment_names or EQUATION_ENV_NAMES)
    comment_index = CommentIndex.from_text(tex_content)
    is_commented = comment_index.contains
    definition_spans = merge_spans(
        collect_latex_definition_spans(tex_content, is_commented=is_commented)
    )
    protected_spans = merge_spans(
        collect_latex_protected_spans(tex_content, is_commented=is_commented)
    )
    base_ignored_spans = definition_spans + protected_spans
    environment_math_spans = collect_latex_environment_math_spans(
        tex_content,
        ignored_spans=base_ignored_spans,
        is_commented=is_commented,
    )
    delimited_math_spans = collect_latex_delimited_math_spans(
        tex_content,
        ignored_spans=base_ignored_spans,
        is_commented=is_commented,
    )
    delimited_math_spans = _filter_suspicious_delimited_math_spans(
        tex_content,
        delimited_math_spans,
        structural_environment_names=_statement_structural_names(names),
        ignored_spans=base_ignored_spans + environment_math_spans,
        is_commented=is_commented,
    )
    math_spans = merge_spans(environment_math_spans + delimited_math_spans)
    ignored_spans = merge_spans(
        definition_spans + protected_spans + delimited_math_spans
    )

    candidate_starts = _regex_environment_starts(tex_content, names)

    environments: list[LatexEnvironmentSpan] = []
    seen_spans: set[tuple[int, int, str]] = set()
    for start in sorted(candidate_starts):
        span = _environment_span_at(tex_content, start, ignored_spans, is_commented)
        if span is None:
            continue
        if span.name not in names:
            continue
        key = (span.start, span.end, span.name)
        if key in seen_spans:
            continue
        seen_spans.add(key)
        environments.append(span)

    return LatexDocumentScan(
        environments=tuple(environments),
        definition_spans=tuple(definition_spans),
        math_spans=tuple(math_spans),
        protected_spans=tuple(protected_spans),
        blocked_spans=tuple(
            merge_spans(definition_spans + protected_spans + math_spans)
        ),
        comment_index=comment_index,
    )


def scan_latex_environment_spans(
    tex_content: str,
) -> tuple[LatexEnvironmentSpan, ...]:
    """Scan every literal balanced environment admitted by the shared lexer."""

    names = {
        token.name
        for token in _iter_environment_tokens(tex_content)
        if token.kind == "begin"
    }
    if not names:
        return ()
    return scan_latex_document(tex_content, names).environments


def unmatched_latex_environment_starts(tex_content: str) -> tuple[int, ...]:
    """Return unpaired literal begin positions outside comments/protected syntax."""

    scan = scan_latex_document(tex_content, ())
    matched = {span.start for span in scan_latex_environment_spans(tex_content)}
    return tuple(
        token.start
        for token in _iter_environment_tokens(tex_content)
        if token.kind == "begin"
        and token.start not in matched
        and not scan.is_commented(token.start)
        and not is_position_in_spans(scan.blocked_spans, token.start)
        and not is_escaped(tex_content, token.start)
    )


__all__ = [
    "EQUATION_ENV_NAMES",
    "LatexDocumentScan",
    "LatexEnvironmentSpan",
    "first_unmasked_proof_marker",
    "scan_latex_environment_spans",
    "scan_latex_document",
    "unmatched_latex_environment_starts",
]
