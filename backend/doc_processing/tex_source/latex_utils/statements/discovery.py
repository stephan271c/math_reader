r"""Discover bounded theorem declarations while preserving source type facts.

This is deliberately a small structural reader, not a TeX interpreter.  It
accepts ordinary TeX whitespace and comments between literal command
arguments, but it never expands macros or computes environment names.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import re
from types import MappingProxyType
from typing import Literal

from doc_processing.latex_utils.statements.types import (
    ALL_ENV_NAMES,
    CANONICAL_STATEMENT_TYPES,
    ENV_TO_TYPE,
    TYPE_ALIASES,
)
from ..syntax.comments import CommentIndex
from ..syntax.conditionals import unsafe_conditional_spans
from ..syntax.definitions import collect_latex_definition_spans
from ..syntax.groups import (
    balanced_group_span,
    read_command_name,
    skip_tex_whitespace_and_comments,
)
from ..syntax.math_spans import collect_latex_protected_spans
from ..syntax.spans import is_position_in_spans, merge_spans

SourceTypeMapping = Literal["exact", "alias", "neutral"]
SourceNumbering = Literal["numbered", "unnumbered", "unknown"]

_SHARED_COUNTER_GROUP_MAX_CHARS = 1_024

# Compatibility exports retained for callers that inspect the supported
# command vocabulary.  Discovery itself uses the bounded reader below.
NEWTHEOREM_RE = re.compile(r"\\newtheorem(?![A-Za-z@])", re.IGNORECASE)
DECLARETHEOREM_RE = re.compile(r"\\declaretheorem(?![A-Za-z@])", re.IGNORECASE)
DECLARETHEOREM_NAME_RE = re.compile(
    r"(?:^|,)\s*name\s*=\s*(?P<value>\{[^{}]*\}|[^,\]]+)",
    re.IGNORECASE,
)
SPNEWTHEOREM_RE = re.compile(r"\\spnewtheorem(?![A-Za-z@])", re.IGNORECASE)
NEWMDTHEOREMENV_RE = re.compile(r"\\newmdtheoremenv(?![A-Za-z@])", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class StatementTypeDecision:
    """One source-facing statement type and its canonical semantic mapping."""

    source_environment: str
    declared_title: str | None
    display_type: str
    canonical_type: str
    mapping: SourceTypeMapping
    numbering: SourceNumbering = "unknown"
    declaration_source_file: str | None = None
    declaration_char_start: int | None = None
    declaration_char_end: int | None = None


@dataclass(frozen=True, slots=True)
class StatementEnvironmentDiscovery:
    environment_names: tuple[str, ...]
    decisions: Mapping[str, StatementTypeDecision]
    unsupported_syntax_count: int = 0

    def __post_init__(self) -> None:
        if len(set(self.environment_names)) != len(self.environment_names) or any(
            not name or name != name.strip() for name in self.environment_names
        ):
            raise ValueError("statement environment discovery has invalid names")
        decisions = dict(self.decisions)
        if set(decisions) != set(self.environment_names):
            raise ValueError(
                "statement environment decisions must cover the discovered registry"
            )
        for name, decision in decisions.items():
            if decision.source_environment != name:
                raise ValueError(
                    "statement environment decision has a mismatched source identity"
                )
            expected = resolve_source_statement_type(
                name,
                decision.declared_title,
                numbering=decision.numbering,
            )
            if (
                decision.canonical_type != expected.canonical_type
                or decision.display_type != expected.display_type
                or decision.mapping != expected.mapping
                or len(
                    {
                        decision.declaration_source_file is None,
                        decision.declaration_char_start is None,
                        decision.declaration_char_end is None,
                    }
                )
                != 1
            ):
                raise ValueError("statement environment decision violates type policy")
        if self.unsupported_syntax_count < 0:
            raise ValueError("unsupported statement syntax count cannot be negative")
        object.__setattr__(self, "decisions", MappingProxyType(decisions))


def _read_group(
    text: str, pos: int, opener: str, closer: str
) -> tuple[int, str] | None:
    pos = skip_tex_whitespace_and_comments(text, pos)
    span = balanced_group_span(text, pos, opener, closer)
    if span is None:
        return None
    start, end = span
    return end, text[start + 1 : end - 1]


def _read_optional_group(text: str, pos: int) -> tuple[int, str | None]:
    group = _read_group(text, pos, "[", "]")
    if group is None:
        return pos, None
    return group


def _read_optional_shared_counter_group(text: str, pos: int) -> tuple[int, str | None]:
    """Read the short counter name without scanning a malformed file suffix."""

    pos = skip_tex_whitespace_and_comments(text, pos)
    span = balanced_group_span(
        text,
        pos,
        "[",
        "]",
        end_at=pos + _SHARED_COUNTER_GROUP_MAX_CHARS + 2,
    )
    if span is None:
        return pos, None
    start, end = span
    return end, text[start + 1 : end - 1]


def _declaretheorem_title(options: str) -> str | None:
    match = DECLARETHEOREM_NAME_RE.search(options)
    if not match:
        return None
    value = match.group("value").strip()
    if value.startswith("{") and value.endswith("}"):
        value = value[1:-1].strip()
    return value or None


def resolve_source_statement_type(
    environment: str,
    title: str | None = None,
    *,
    numbering: SourceNumbering = "unknown",
) -> StatementTypeDecision:
    """Apply the sole exact/alias/neutral source-type policy."""

    source_environment = environment.strip()
    normalized_environment = source_environment.casefold()
    declared_title = title.strip() if title and title.strip() else None
    exact_types = set(CANONICAL_STATEMENT_TYPES)
    title_token = declared_title.casefold() if declared_title else None
    environment_type = ENV_TO_TYPE.get(normalized_environment) or TYPE_ALIASES.get(
        normalized_environment
    )
    title_type = TYPE_ALIASES.get(title_token or "")
    if normalized_environment in exact_types:
        canonical_type = normalized_environment
        mapping: SourceTypeMapping = "exact"
    elif title_token in exact_types:
        canonical_type = title_token or "other"
        mapping = "exact"
    elif environment_type is not None:
        canonical_type = environment_type
        mapping = "alias"
    elif title_type is not None:
        canonical_type = title_type
        mapping = "alias"
    else:
        canonical_type = "other"
        mapping = "neutral"
    return StatementTypeDecision(
        source_environment=source_environment,
        declared_title=declared_title,
        display_type=declared_title or source_environment,
        canonical_type=canonical_type,
        mapping=mapping,
        numbering=numbering,
    )


def _parse_declaration(
    text: str, start: int
) -> tuple[int, StatementTypeDecision] | None:
    command = read_command_name(text, start)
    if command is None:
        return None
    raw_name, pos = command
    name = raw_name.casefold()
    if name not in {"newtheorem", "declaretheorem", "spnewtheorem", "newmdtheoremenv"}:
        return None
    pos = skip_tex_whitespace_and_comments(text, pos)
    starred = pos < len(text) and text[pos] == "*"
    if starred:
        pos = skip_tex_whitespace_and_comments(text, pos + 1)

    title: str | None = None
    if name == "declaretheorem":
        pos, options = _read_optional_group(text, pos)
        environment_group = _read_group(text, pos, "{", "}")
        if environment_group is None:
            return None
        pos, environment = environment_group
        title = _declaretheorem_title(options or "")
    else:
        if name == "newmdtheoremenv":
            pos, _ = _read_optional_group(text, pos)
        environment_group = _read_group(text, pos, "{", "}")
        if environment_group is None:
            return None
        pos, environment = environment_group
        if name in {"newtheorem", "spnewtheorem"}:
            # Counter sharing may occur before the presentation title.
            pos, _ = _read_optional_shared_counter_group(text, pos)
        elif name == "newmdtheoremenv":
            pos, _ = _read_optional_group(text, pos)
        title_group = _read_group(text, pos, "{", "}")
        if title_group is None:
            return None
        pos, title = title_group

    if (
        not environment.strip()
        or "\\" in environment
        or (title is not None and "\\" in title)
    ):
        return None
    return pos, resolve_source_statement_type(
        environment,
        title,
        numbering="unnumbered" if starred else "numbered",
    )


def discover_statement_environment_types(
    tex_contents: dict[str, str],
) -> StatementEnvironmentDiscovery:
    names = list(ALL_ENV_NAMES)
    decisions = {name: resolve_source_statement_type(name) for name in ALL_ENV_NAMES}
    seen = set(names)
    unsupported = 0
    for source_file, content in tex_contents.items():
        comment_index = CommentIndex.from_text(content)
        unsafe_conditionals = unsafe_conditional_spans(content)
        ignored_spans = merge_spans(
            collect_latex_definition_spans(
                content,
                is_commented=comment_index.contains,
            )
            + collect_latex_protected_spans(
                content,
                is_commented=comment_index.contains,
            )
        )
        pos = 0
        while True:
            start = content.find("\\", pos)
            if start < 0:
                break
            pos = start + 1
            if (
                comment_index.contains(start)
                or is_position_in_spans(ignored_spans, start)
                or is_position_in_spans(unsafe_conditionals, start)
            ):
                continue
            command = read_command_name(content, start)
            if command is None or command[0].casefold() not in {
                "newtheorem",
                "declaretheorem",
                "spnewtheorem",
                "newmdtheoremenv",
            }:
                continue
            parsed = _parse_declaration(content, start)
            if parsed is None:
                unsupported += 1
                continue
            pos, decision = parsed
            decision = replace(
                decision,
                declaration_source_file=source_file,
                declaration_char_start=start,
                declaration_char_end=pos,
            )
            key = decision.source_environment
            decisions[key] = decision
            if key not in seen:
                names.append(key)
                seen.add(key)
    return StatementEnvironmentDiscovery(tuple(names), decisions, unsupported)


def discover_statement_environments(
    tex_contents: dict[str, str],
) -> tuple[list[str], dict[str, str]]:
    """Compatibility view returning names and canonical semantic types."""

    discovery = discover_statement_environment_types(tex_contents)
    return list(discovery.environment_names), {
        name: decision.canonical_type for name, decision in discovery.decisions.items()
    }


__all__ = [
    "ALL_ENV_NAMES",
    "DECLARETHEOREM_NAME_RE",
    "DECLARETHEOREM_RE",
    "ENV_TO_TYPE",
    "NEWTHEOREM_RE",
    "NEWMDTHEOREMENV_RE",
    "SPNEWTHEOREM_RE",
    "SourceTypeMapping",
    "SourceNumbering",
    "StatementEnvironmentDiscovery",
    "StatementTypeDecision",
    "discover_statement_environment_types",
    "discover_statement_environments",
    "resolve_source_statement_type",
]
