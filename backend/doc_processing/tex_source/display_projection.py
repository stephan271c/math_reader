"""Bounded TeX-statement projection into Markdown.

This is deliberately not a TeX renderer. It accepts a bounded statement-body
subset, expands only source-visible zero-argument macros, and treats common
presentation-only constructs as lossy-but-usable evidence. When that bounded
rendering path fails, it retains a deterministic, non-empty best-effort body
from the selected statement's source-visible TeX together with the diagnostic.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import NoReturn

from doc_processing.latex_utils.syntax.text import SEMANTIC_LATEX_COMMAND_TOKEN_MAP
from doc_processing.latex_utils.references.commands import (
    scan_reference_commands,
)
from .contracts import (
    RenderedTexMatchingProjection,
    SourceGraph,
    TexDisplayDiagnostic,
    TexExtractionResult,
    TexProofCandidate,
    TexStatement,
    TexStatementDisplayProjection,
)
from .latex_utils.syntax.comments import CommentIndex
from .latex_utils.syntax.definitions import (
    LatexDefinition,
    collect_latex_definitions,
)
from .latex_utils.syntax.environments import (
    LatexDocumentScan,
    LatexEnvironmentSpan,
    scan_latex_document,
)
from .latex_utils.syntax.groups import is_escaped, read_group

from .rendered_text import build_rendered_tex_matching_projection

TEX_DISPLAY_PROJECTOR_VERSION = "bounded-markdown-v1"


class TexDisplayProjectionContextError(ValueError):
    """The extraction result and source graph do not describe one analysis."""


class _ProjectionError(Exception):
    def __init__(self, code: str, detail: str) -> None:
        self.diagnostic = TexDisplayDiagnostic(code, detail)


@dataclass(slots=True)
class TexDisplayScopeWorkCounters:
    """Deterministic work accounting for include-aware display preparation."""

    scope_preparations: int = 0
    definition_collection_scans: int = 0
    source_structural_scans: int = 0
    active_definition_queries: int = 0


@dataclass(frozen=True, slots=True)
class _PreparedSourceSegment:
    source_file: str
    source_occurrence: int
    char_start: int
    char_end: int
    expanded_start: int


@dataclass(frozen=True, slots=True)
class _DefinitionHistory:
    offsets: tuple[int, ...]
    definitions: tuple[LatexDefinition, ...]
    approved: tuple[bool, ...]


@dataclass(frozen=True, slots=True)
class _PreparedTexDisplayScope:
    """One include-expanded, source-ordered macro activation index."""

    segments_by_order: Mapping[int, _PreparedSourceSegment]
    definitions_by_name: Mapping[str, _DefinitionHistory]
    invalid_from_order: int | None
    counters: TexDisplayScopeWorkCounters = field(compare=False, repr=False)

    def active_definitions(
        self,
        owner: TexStatement | TexProofCandidate,
    ) -> Mapping[str, LatexDefinition]:
        position = owner.document_position
        if position is None:
            _raise(
                "missing_document_position",
                "include-expanded position is unavailable",
            )
        if (
            self.invalid_from_order is not None
            and position.segment_order >= self.invalid_from_order
        ):
            _raise("source_context_mismatch", "source graph content is unavailable")
        segment = self.segments_by_order.get(position.segment_order)
        if (
            segment is None
            or segment.source_file != owner.span.source_file
            or segment.source_occurrence != position.source_occurrence
            or not segment.char_start <= owner.span.char_start <= segment.char_end
        ):
            _raise("source_context_mismatch", "owner/graph position disagrees")
        owner_offset = (
            segment.expanded_start + owner.span.char_start - segment.char_start
        )
        active: dict[str, LatexDefinition] = {}
        for name, history in self.definitions_by_name.items():
            prior_count = bisect_left(history.offsets, owner_offset)
            if prior_count == 1 and history.approved[0]:
                active[name] = history.definitions[0]
        self.counters.active_definition_queries += 1
        return MappingProxyType(active)


_COMMAND_RE = re.compile(r"\\(?P<name>[A-Za-z]+|.)", re.DOTALL)
_ENV_RE = re.compile(r"\\(?P<kind>begin|end)\s*\{(?P<name>[^{}]+)\}")
_DISPLAY_ENVS = frozenset(
    "equation equation* displaymath align align* gather gather* multline multline*".split()
)
_LIST_ENVS = frozenset({"itemize", "enumerate"})
_TEXT_BLOCK_ENVS = frozenset({"proof", "quote", "quotation"})
_MATH_ENVS = frozenset(
    "aligned alignedat gathered split cases matrix pmatrix bmatrix Bmatrix "
    "vmatrix Vmatrix smallmatrix array subarray".split()
)

# A bounded portable subset, not an assertion that arbitrary package commands
# are display-safe. Document-defined commands are classified before this set.
_MATH_COMMANDS = frozenset(SEMANTIC_LATEX_COMMAND_TOKEN_MAP) | frozenset(
    """
    Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega
    frac dfrac tfrac binom dbinom tbinom sqrt mathbb mathcal mathfrak mathrm
    mathbf mathit mathsf mathtt boldsymbol bm bf it rm text textrm textnormal textbf
    textit textsf texttt mbox operatorname hat widehat check breve acute grave
    bar overline tilde widetilde vec dot ddot underline overbrace underbrace
    overset underset stackrel left right middle big Big bigg Bigg bigl bigr
    Bigl Bigr biggl biggr Biggl Biggr limits nolimits displaystyle textstyle
    scriptstyle scriptscriptstyle substack genfrac cfrac log ln exp sin cos tan
    cot sec csc sinh cosh tanh coth arcsin arccos arctan arg deg det dim gcd hom
    ker Pr ell hbar imath jmath Re Im wp aleph beth top bot ldots cdots vdots
    ddots dots equiv cong sim simeq asymp parallel perp mid nmid prec preceq
    succ succeq ll gg subsetneq supsetneq sqsubset sqsubseteq sqsupset
    sqsupseteq uplus sqcap sqcup vdash dashv models Vdash vDash Vvdash
    hookrightarrow hookleftarrow twoheadrightarrow twoheadleftarrow
    rightharpoonup rightharpoondown leftharpoonup leftharpoondown
    rightleftharpoons leadsto Longrightarrow Longleftarrow Leftrightarrow
    Longleftrightarrow Rightarrow Leftarrow mod bmod pmod pod colon begin end not
    phantom vphantom hphantom smash boxed langle rangle longmapsto
    rightrightarrows rtimes xrightarrow quad qquad enspace circ bigvee bullet
    """.split()
)
_TEXT_UNWRAP = frozenset(
    "emph textbf textit textrm textnormal textsf texttt textsc mbox paragraph subparagraph".split()
)
_TEXT_DROP_GROUP = frozenset("label thlabel index".split())
_TEXT_SPACE_GROUP = frozenset("hspace vspace".split())
_TEXT_DROP = frozenset(
    "noindent indent smallskip medskip bigskip pagebreak newpage clearpage "
    "hfill vfill centering displaystyle bf it rm sl sc".split()
)
_CITATION_COMMANDS = frozenset("cite citep citet parencite textcite".split())
_ESCAPED_TEXT = {
    "%": "%",
    "_": "_",
    "&": "&",
    "#": "#",
    "$": "$",
    "[": "[",
    "]": "]",
}
_MATH_PUNCTUATION = frozenset(
    {"\\", ",", ";", ":", "!", " ", "%", "_", "&", "#", "{", "}", "|"}
)
_MAX_MACRO_EXPANSION_DEPTH = 32
_MAX_MACRO_EXPANSIONS = 4096
_MAX_EXPANDED_CHARS = 200_000
_ENUMERATE_P_LABEL = r"label=(P\arabic*)"
_LIST_LAYOUT_PREAMBLE_RE = re.compile(
    r"(?:\\itemsep\s*=\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
    r"(?:pt|pc|in|bp|cm|mm|dd|cc|sp|em|ex)\s*)*"
)


def _raise(code: str, detail: str) -> NoReturn:
    raise _ProjectionError(code, detail)


def _scan(text: str) -> LatexDocumentScan:
    names = {match.group("name").strip() for match in _ENV_RE.finditer(text)}
    return scan_latex_document(text, names)


def _strip_comments(text: str) -> str:
    chars = list(text)
    for start, end in CommentIndex.from_text(text).spans:
        for pos in range(start - 1, min(end, len(chars))):
            if chars[pos] not in "\n\r":
                chars[pos] = " "
    return "".join(chars)


def _best_effort_markdown(text: str) -> str:
    """Retain deterministic source-visible TeX after bounded rendering fails."""

    projected = _strip_comments(text)
    display_environment_replacements = {
        "equation": ("\n$$\n", "\n$$\n"),
        "equation*": ("\n$$\n", "\n$$\n"),
        "displaymath": ("\n$$\n", "\n$$\n"),
        "align": ("\n$$\n\\begin{aligned}", "\\end{aligned}\n$$\n"),
        "align*": ("\n$$\n\\begin{aligned}", "\\end{aligned}\n$$\n"),
        "gather": ("\n$$\n\\begin{gathered}", "\\end{gathered}\n$$\n"),
        "gather*": ("\n$$\n\\begin{gathered}", "\\end{gathered}\n$$\n"),
        "multline": ("\n$$\n\\begin{aligned}", "\\end{aligned}\n$$\n"),
        "multline*": ("\n$$\n\\begin{aligned}", "\\end{aligned}\n$$\n"),
    }
    for environment, (opening, closing) in display_environment_replacements.items():
        projected = re.sub(
            rf"\\begin\s*\{{{re.escape(environment)}\}}",
            lambda _: opening,
            projected,
        )
        projected = re.sub(
            rf"\\end\s*\{{{re.escape(environment)}\}}",
            lambda _: closing,
            projected,
        )
    for environment in _LIST_ENVS | _TEXT_BLOCK_ENVS:
        projected = re.sub(
            rf"\\begin\s*\{{{re.escape(environment)}\}}(?:\s*\[[^\]]*\])?",
            "\n",
            projected,
        )
        projected = re.sub(
            rf"\\end\s*\{{{re.escape(environment)}\}}",
            "\n",
            projected,
        )
    projected = re.sub(r"\\item(?:\s*\[[^\]]*\])?", "\n- ", projected)
    projected = re.sub(
        r"\\(?:itemsep|topsep|parsep|partopsep|leftmargin)\s*=\s*"
        r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:pt|pc|in|bp|cm|mm|dd|cc|sp|em|ex)",
        "",
        projected,
    )
    projected = re.sub(r"\\(?:label|thlabel|index)\s*\{[^{}]*\}", "", projected)
    projected = re.sub(
        r"\\(?:noindent|indent|smallskip|medskip|bigskip)\b", "", projected
    )
    projected = re.sub(r"\\(?:par|newline)\b", "\n\n", projected)

    for command in reversed(scan_reference_commands(projected)):
        if command.kind == "wrapper":
            replacement = "[unsupported reference wrapper]"
        elif command.kind == "range":
            replacement = "[unresolved reference range]"
        elif (
            not command.complete
            or not command.arguments
            or any(char in command.arguments[0] for char in "\\{}")
        ):
            replacement = "[unresolved reference]"
        else:
            labels = ", ".join(
                item
                for item in (part.strip() for part in command.arguments[0].split(","))
                if item
            )
            replacement = (
                f"[unresolved equation reference: {labels}]"
                if command.command == "eqref"
                else f"[unresolved reference: {labels}]"
            )
        projected = (
            f"{projected[: command.start]}{replacement}{projected[command.end :]}"
        )

    unwrap = "|".join(sorted(_TEXT_UNWRAP, key=len, reverse=True))
    simple_group = re.compile(rf"\\(?:{unwrap})\s*\{{([^{{}}]*)\}}")
    while (updated := simple_group.sub(r"\1", projected)) != projected:
        projected = updated

    # Keep bounded math environments: stripping their wrappers leaves invalid
    # alignment markers. Other environment names are document structure;
    # unknown commands inside their bodies remain verbatim.
    def retain_math_environment(match: re.Match[str]) -> str:
        return match.group(0) if match.group("name").strip() in _MATH_ENVS else "\n"

    projected = re.sub(
        r"\\(?:begin|end)\s*\{(?P<name>[^{}]+)\}",
        retain_math_environment,
        projected,
    )
    projected = re.sub(
        r"\\(?:cite|citep|citet|parencite|textcite)\s*\{([^{}]+)\}",
        lambda match: f"[unresolved citation: {match.group(1).strip()}]",
        projected,
    )
    projected = re.sub(r"[ \t]+\n", "\n", projected)
    projected = re.sub(r"\n{3,}", "\n\n", projected)
    return projected.strip()


def _validate_group_balance(text: str) -> None:
    depth = 0
    for pos, char in enumerate(text):
        if is_escaped(text, pos):
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth < 0:
                _raise("malformed_group", "unmatched closing group delimiter")
    if depth:
        _raise("malformed_group", "unclosed group delimiter")


def _strict_environment_name(text: str, span: LatexEnvironmentSpan) -> str:
    opening = _ENV_RE.match(text, span.start)
    closing = _ENV_RE.match(text, span.body_end)
    if (
        opening is None
        or opening.group("kind") != "begin"
        or closing is None
        or closing.group("kind") != "end"
    ):
        _raise("malformed_environment", "environment boundary is not canonical")
    opening_name = opening.group("name").strip()
    closing_name = closing.group("name").strip()
    if opening_name != closing_name:
        _raise(
            "malformed_environment",
            f"mismatched environment boundary for {opening_name!r}",
        )
    return opening_name


class _Projector:
    def __init__(self, definitions: Mapping[str, LatexDefinition]) -> None:
        self.definitions = definitions
        self.expanded: set[str] = set()
        self.expansion_count = 0

    @staticmethod
    def _bounded_join(parts: list[str]) -> str:
        if sum(map(len, parts)) > _MAX_EXPANDED_CHARS:
            _raise(
                "macro_expansion_limit",
                "expanded statement exceeds the projector size limit",
            )
        return "".join(parts)

    def expand_macros(self, text: str, stack: tuple[str, ...] = ()) -> str:
        if len(text) > _MAX_EXPANDED_CHARS:
            _raise(
                "macro_expansion_limit",
                "expanded statement exceeds the projector size limit",
            )
        if len(stack) >= _MAX_MACRO_EXPANSION_DEPTH:
            _raise(
                "macro_expansion_limit",
                "macro expansion exceeds the projector depth limit",
            )
        parts: list[str] = []
        cursor = 0
        for match in _COMMAND_RE.finditer(text):
            name = match.group("name")
            definition = self.definitions.get(name)
            if definition is None:
                continue
            parts.append(text[cursor : match.start()])
            if definition.arg_count != 0 or definition.body is None:
                _raise("complex_macro", rf"\\{name} is not a zero-argument macro")
            if any(
                char == "#" and not is_escaped(definition.body, index)
                for index, char in enumerate(definition.body)
            ):
                _raise("complex_macro", rf"\\{name} contains a parameter token")
            if name in stack:
                _raise("recursive_macro", rf"\\{name} is recursive")
            self.expansion_count += 1
            if self.expansion_count > _MAX_MACRO_EXPANSIONS:
                _raise(
                    "macro_expansion_limit",
                    "macro expansion exceeds the projector count limit",
                )
            self.expanded.add(name)
            parts.append(
                self.expand_macros(_strip_comments(definition.body), (*stack, name))
            )
            cursor = match.end()
        parts.append(text[cursor:])
        return self._bounded_join(parts)

    def render(self, text: str) -> str:
        _validate_group_balance(text)
        scan = _scan(text)
        references = {item.start: item for item in scan_reference_commands(text)}
        environments = {item.start: item for item in scan.environments}
        math_spans = {start: end for start, end in scan.math_spans}
        parts: list[str] = []
        pos = 0
        while pos < len(text):
            environment = environments.get(pos)
            if environment is not None:
                parts.append(self._environment(text, environment))
                pos = environment.end
                while pos < len(text) and text[pos] in " \t":
                    pos += 1
                continue
            math_end = math_spans.get(pos)
            if math_end is not None:
                parts.append(self._delimited_math(text[pos:math_end]))
                pos = math_end
                continue
            if text[pos] != "\\":
                if text[pos] == "$":
                    _raise("malformed_math", "unmatched dollar delimiter")
                if text[pos] in "{}":
                    pos += 1
                    continue
                parts.append(" " if text[pos] == "~" else text[pos])
                pos += 1
                continue
            reference = references.get(pos)
            if reference is not None:
                if not reference.complete:
                    _raise(
                        "malformed_reference_command",
                        "reference command syntax is incomplete",
                    )
                if reference.kind == "wrapper":
                    _raise(
                        "unsupported_reference_wrapper",
                        "reference wrapper is not display-safe",
                    )
                if reference.kind == "range":
                    _raise(
                        "unresolved_reference_range",
                        "reference range endpoints are not safely renderable",
                    )
                label = ", ".join(
                    item
                    for item in (
                        part.strip() for part in reference.arguments[0].split(",")
                    )
                    if item
                )
                parts.append(
                    f"[unresolved equation reference: {label}]"
                    if reference.command == "eqref"
                    else f"[unresolved reference: {label}]"
                )
                pos = reference.end
                continue
            match = _COMMAND_RE.match(text, pos)
            if match is None:
                parts.append("\\")
                pos += 1
                continue
            name = match.group("name")
            pos = match.end()
            if name in _ESCAPED_TEXT:
                parts.append(_ESCAPED_TEXT[name])
            elif name == "\\" or name in {"newline", "linebreak", "par"}:
                parts.append("\n\n" if name == "par" else "\n")
            elif name in _TEXT_UNWRAP:
                pos, body = self._group(text, pos, name)
                parts.append(self.render(body))
            elif name in _TEXT_DROP_GROUP | _TEXT_SPACE_GROUP:
                if name in _TEXT_SPACE_GROUP and pos < len(text) and text[pos] == "*":
                    pos += 1
                pos, _ = self._group(text, pos, name)
                if name in _TEXT_SPACE_GROUP:
                    parts.append(" ")
            elif name in _TEXT_DROP:
                continue
            elif name in {",", ";", ":", "!", " "}:
                parts.append(" ")
            elif name in {"quad", "qquad", "enspace"}:
                parts.append(" ")
                while pos < len(text) and text[pos] in " \t":
                    pos += 1
            elif name == "S":
                parts.append("§")
            elif name in _CITATION_COMMANDS:
                pos, citation = self._citation(text, pos, name)
                parts.append(citation)
            elif name in {"begin", "end"}:
                _raise("malformed_environment", "unmatched environment boundary")
            else:
                _raise("unsupported_command", rf"unsupported text command \\{name}")
        return "".join(parts)

    @staticmethod
    def _group(text: str, pos: int, name: str) -> tuple[int, str]:
        group = read_group(text, pos, "{", "}")
        if group is None:
            _raise("malformed_command", rf"\\{name} requires one group")
        _, end, body = group
        return end, body

    @classmethod
    def _citation(cls, text: str, pos: int, name: str) -> tuple[int, str]:
        if pos < len(text) and text[pos] == "*":
            pos += 1
        while True:
            while pos < len(text) and text[pos] in " \t":
                pos += 1
            optional = read_group(text, pos, "[", "]")
            if optional is None:
                break
            _, pos, _ = optional
        end, body = cls._group(text, pos, name)
        label = ", ".join(
            item for item in (part.strip() for part in body.split(",")) if item
        )
        return end, f"[unresolved citation: {label}]"

    def _delimited_math(self, raw: str) -> str:
        if raw.startswith(r"\(") and raw.endswith(r"\)"):
            return f"${self._math(raw[2:-2])}$"
        if (
            raw.startswith(r"\[")
            and raw.endswith(r"\]")
            or (raw.startswith("$$") and raw.endswith("$$"))
        ):
            return f"\n\n$$\n{self._math(raw[2:-2]).strip()}\n$$\n\n"
        if raw.startswith("$") and raw.endswith("$"):
            return f"${self._math(raw[1:-1])}$"
        _raise("malformed_math", "unrecognized math delimiters")

    def _environment(self, text: str, span: LatexEnvironmentSpan) -> str:
        name = _strict_environment_name(text, span)
        body = span.body(text)
        if name in _DISPLAY_ENVS:
            if span.optional_args:
                _raise(
                    "unsupported_environment_option",
                    f"unsupported options on environment {span.name!r}",
                )
            math = self._math(body).strip()
            if name.removesuffix("*") not in {"equation", "displaymath"}:
                math = rf"\begin{{aligned}}{math}\end{{aligned}}"
            return f"\n\n$$\n{math}\n$$\n\n"
        if name in _LIST_ENVS:
            enumerate_label: str | None = None
            if span.optional_args:
                options = tuple(re.sub(r"\s+", "", item) for item in span.optional_args)
                if name == "enumerate" and options == (_ENUMERATE_P_LABEL,):
                    enumerate_label = "P"
                else:
                    _raise(
                        "unsupported_environment_option",
                        f"unsupported options on environment {span.name!r}",
                    )
            return self._list(
                body,
                ordered=name == "enumerate",
                enumerate_label=enumerate_label,
            )
        if name in _TEXT_BLOCK_ENVS:
            if span.optional_args:
                _raise(
                    "unsupported_environment_option",
                    f"unsupported options on environment {span.name!r}",
                )
            rendered = self.render(body).strip()
            return f"\n\n{rendered}\n\n"
        if name in _MATH_ENVS:
            math = self._math(text[span.start : span.end]).strip()
            return f"\n\n$$\n{math}\n$$\n\n"
        _raise("unsupported_environment", f"unsupported environment {span.name!r}")

    def _list(
        self, body: str, *, ordered: bool, enumerate_label: str | None = None
    ) -> str:
        items = _list_items(body)
        if not items:
            _raise("malformed_list", "list contains no top-level items")
        lines: list[str] = []
        for index, (label, item) in enumerate(items, start=1):
            item_lines = self.render(item).strip().splitlines() or [""]
            marker = (
                self.render(label).strip()
                if label is not None
                else f"({enumerate_label}{index})"
                if enumerate_label is not None
                else f"{index}."
                if ordered
                else "-"
            )
            lines.append(f"{marker} {item_lines[0]}".rstrip())
            lines.extend(f"  {line}".rstrip() for line in item_lines[1:])
        rendered_lines = "\n".join(lines)
        return f"\n\n{rendered_lines}\n\n"

    def _math(self, body: str) -> str:
        parts: list[str] = []
        cursor = 0
        references = {item.start: item for item in scan_reference_commands(body)}
        for match in _COMMAND_RE.finditer(body):
            if match.start() < cursor:
                continue
            name = match.group("name")
            reference_span = references.get(match.start())
            if reference_span is not None:
                parts.append(body[cursor : match.start()])
                if not reference_span.complete:
                    _raise(
                        "malformed_reference_command",
                        "reference command syntax is incomplete",
                    )
                if reference_span.kind == "range":
                    _raise(
                        "unresolved_reference_range",
                        "reference range endpoints are not safely renderable",
                    )
                label = ", ".join(
                    item
                    for item in (
                        part.strip() for part in reference_span.arguments[0].split(",")
                    )
                    if item
                )
                unresolved = (
                    f"[unresolved equation reference: {label}]"
                    if reference_span.command == "eqref"
                    else f"[unresolved reference: {label}]"
                )
                escaped = unresolved.replace("_", r"\_")
                parts.append(rf"\text{{{escaped}}}")
                cursor = reference_span.end
                continue
            parts.append(body[cursor : match.start()])
            if name in {"label", "tag"}:
                end, _ = self._group(body, match.end(), name)
                cursor = end
                continue
            if name in {"notag", "nonumber"}:
                cursor = match.end()
                continue
            if name in _CITATION_COMMANDS:
                cursor, citation = self._citation(body, match.end(), name)
                escaped = citation.replace("_", r"\_")
                parts.append(rf"\text{{{escaped}}}")
                continue
            if name not in _MATH_COMMANDS and name not in _MATH_PUNCTUATION:
                _raise("unsupported_command", rf"unsupported math command \\{name}")
            parts.append(match.group())
            cursor = match.end()
        parts.append(body[cursor:])
        rendered = "".join(parts)
        _validate_math_structure(rendered)
        return rendered


def _validate_math_structure(text: str) -> None:
    environments: list[str] = []
    group_depth = 0
    pos = 0
    while pos < len(text):
        environment = _ENV_RE.match(text, pos)
        if environment is not None:
            name = environment.group("name").strip()
            if name not in _MATH_ENVS:
                _raise(
                    "unsupported_environment",
                    f"unsupported math environment {name!r}",
                )
            if environment.group("kind").lower() == "begin":
                environments.append(name)
            elif not environments or environments.pop() != name:
                _raise(
                    "malformed_environment",
                    f"mismatched math environment boundary for {name!r}",
                )
            pos = environment.end()
            continue
        command = _COMMAND_RE.match(text, pos)
        if command is not None:
            if command.group("name") in {"begin", "end"}:
                _raise(
                    "malformed_environment",
                    "environment command has no strict braced boundary",
                )
            pos = command.end()
            continue
        if text[pos] == "{" and not is_escaped(text, pos):
            group_depth += 1
        elif text[pos] == "}" and not is_escaped(text, pos):
            group_depth -= 1
            if group_depth < 0:
                _raise("malformed_math", "unbalanced math group")
        pos += 1
    if environments:
        _raise(
            "malformed_environment",
            f"unclosed math environment {environments[-1]!r}",
        )
    if group_depth:
        _raise("malformed_math", "unbalanced math group")


def _list_items(body: str) -> list[tuple[str | None, str]]:
    scan = _scan(body)
    blocked = [
        *scan.math_spans,
        *((item.start, item.end) for item in scan.environments),
    ]
    starts: list[tuple[int, int, str | None]] = []
    for match in re.finditer(r"\\item(?![A-Za-z])", body):
        if any(start <= match.start() < end for start, end in blocked):
            continue
        group = read_group(body, match.end(), "[", "]")
        end, label = (group[1], group[2]) if group is not None else (match.end(), None)
        starts.append((match.start(), end, label))
    if starts:
        preamble = body[: starts[0][0]].strip()
        if preamble and _LIST_LAYOUT_PREAMBLE_RE.fullmatch(preamble) is None:
            _raise("malformed_list", "list has visible content before its first item")
    return [
        (label, body[end : starts[index + 1][0] if index + 1 < len(starts) else None])
        for index, (_, end, label) in enumerate(starts)
    ]


def _top_level_definition_starts(
    text: str,
    definitions: tuple[LatexDefinition, ...],
) -> frozenset[int]:
    """Classify definition scope in one source-order pass."""

    masked = _strip_comments(text)
    definitions_by_start = {item.start: item for item in definitions}
    math_spans = tuple(_scan(text).math_spans)
    math_index = 0
    top_level: set[int] = set()
    group_depth = 0
    conditional_depth = 0
    environment_stack: list[str] = []
    invalid_scope = False
    pos = 0
    while pos < len(masked):
        while math_index < len(math_spans) and math_spans[math_index][1] <= pos:
            math_index += 1
        definition = definitions_by_start.get(pos)
        if definition is not None:
            in_math = (
                math_index < len(math_spans)
                and math_spans[math_index][0] <= pos < math_spans[math_index][1]
            )
            if (
                not invalid_scope
                and group_depth == 0
                and conditional_depth == 0
                and not environment_stack
                and not in_math
            ):
                top_level.add(pos)
            pos = max(definition.end, pos + 1)
            continue
        environment = _ENV_RE.match(masked, pos)
        if environment is not None:
            name = environment.group("name").strip()
            if name != "document":
                if environment.group("kind") == "begin":
                    environment_stack.append(name)
                elif not environment_stack or environment_stack.pop() != name:
                    invalid_scope = True
            pos = environment.end()
            continue
        command = _COMMAND_RE.match(masked, pos)
        if command is not None:
            name = command.group("name")
            if name in {"begingroup", "bgroup"}:
                group_depth += 1
            elif name in {"endgroup", "egroup"}:
                group_depth -= 1
            elif name == "newif":
                following = _COMMAND_RE.match(text, command.end())
                if following is not None:
                    pos = following.end()
                    continue
            elif name == "fi":
                conditional_depth -= 1
            elif name.startswith("if") and name not in {"iff", "ifthenelse"}:
                conditional_depth += 1
            if group_depth < 0 or conditional_depth < 0:
                invalid_scope = True
            pos = command.end()
            continue
        if masked[pos] == "{" and not is_escaped(masked, pos):
            group_depth += 1
        elif masked[pos] == "}" and not is_escaped(masked, pos):
            group_depth -= 1
            if group_depth < 0:
                invalid_scope = True
        pos += 1
    return frozenset(top_level)


def _prepare_display_scope(
    source_texts: Mapping[str, str],
    graph: SourceGraph,
    counters: TexDisplayScopeWorkCounters,
) -> _PreparedTexDisplayScope:
    counters.scope_preparations += 1
    expanded_parts: list[str] = []
    segments_by_order: dict[int, _PreparedSourceSegment] = {}
    expanded_offset = 0
    invalid_from_order: int | None = None
    for segment in sorted(graph.source_segments, key=lambda item: item.document_order):
        source = source_texts.get(segment.source_file)
        if source is None or segment.char_end > len(source):
            invalid_from_order = segment.document_order
            break
        if segment.document_order in segments_by_order:
            invalid_from_order = segment.document_order
            break
        segments_by_order[segment.document_order] = _PreparedSourceSegment(
            source_file=segment.source_file,
            source_occurrence=segment.source_occurrence,
            char_start=segment.char_start,
            char_end=segment.char_end,
            expanded_start=expanded_offset,
        )
        text = source[segment.char_start : segment.char_end]
        expanded_parts.extend((text, "\n"))
        expanded_offset += len(text) + 1

    expanded_text = "".join(expanded_parts)
    counters.definition_collection_scans += 1
    collected = tuple(collect_latex_definitions(expanded_text))
    counters.source_structural_scans += 1
    top_level_starts = _top_level_definition_starts(expanded_text, collected)
    definitions_by_name: defaultdict[str, list[LatexDefinition]] = defaultdict(list)
    for definition in collected:
        if definition.macro_name is not None:
            definitions_by_name[definition.macro_name].append(definition)

    histories: dict[str, _DefinitionHistory] = {}
    for name, definitions in definitions_by_name.items():
        ordered = tuple(definitions)
        histories[name] = _DefinitionHistory(
            offsets=tuple(item.start for item in ordered),
            definitions=ordered,
            approved=tuple(
                (command := _COMMAND_RE.match(expanded_text, item.start)) is not None
                and command.group("name") in {"newcommand", "def"}
                and item.start in top_level_starts
                for item in ordered
            ),
        )
    return _PreparedTexDisplayScope(
        segments_by_order=MappingProxyType(segments_by_order),
        definitions_by_name=MappingProxyType(histories),
        invalid_from_order=invalid_from_order,
        counters=counters,
    )


def _project(
    owner: TexStatement | TexProofCandidate,
    rendered_references: str,
    source_texts: Mapping[str, str],
    display_scope: _PreparedTexDisplayScope,
) -> TexStatementDisplayProjection:
    projector: _Projector | None = None
    try:
        source = source_texts.get(owner.span.source_file)
        if source is None:
            _raise("source_context_mismatch", "owner source is unavailable")
        if source[owner.span.char_start : owner.span.char_end] != owner.raw_tex:
            _raise("source_span_mismatch", "owner source span disagrees")
        projector = _Projector(display_scope.active_definitions(owner))
        expanded = projector.expand_macros(_strip_comments(rendered_references))
        markdown = re.sub(
            r"\n{3,}",
            "\n\n",
            "\n".join(
                line.rstrip() for line in projector.render(expanded).splitlines()
            ),
        ).strip()
        if not markdown:
            _raise("empty_projection", "projection has no visible content")
        return TexStatementDisplayProjection(
            "rendered", markdown, expanded_macros=tuple(sorted(projector.expanded))
        )
    except _ProjectionError as error:
        expanded = () if projector is None else tuple(sorted(projector.expanded))
        fallback = _best_effort_markdown(rendered_references or owner.raw_tex)
        if fallback:
            return TexStatementDisplayProjection(
                "best_effort", fallback, (error.diagnostic,), expanded
            )
        return TexStatementDisplayProjection(
            "abstained", None, (error.diagnostic,), expanded
        )
    except RecursionError:
        expanded = () if projector is None else tuple(sorted(projector.expanded))
        diagnostic = TexDisplayDiagnostic(
            "macro_expansion_limit", "macro expansion exceeded the runtime depth limit"
        )
        fallback = _best_effort_markdown(rendered_references or owner.raw_tex)
        if fallback:
            return TexStatementDisplayProjection(
                "best_effort", fallback, (diagnostic,), expanded
            )
        return TexStatementDisplayProjection("abstained", None, (diagnostic,), expanded)


def build_tex_statement_display_projections(
    tex_result: TexExtractionResult,
    *,
    source_texts: Mapping[str, str],
    source_graph: SourceGraph,
    matching_projection: RenderedTexMatchingProjection | None = None,
    work_counters: TexDisplayScopeWorkCounters | None = None,
) -> Mapping[str, TexStatementDisplayProjection]:
    """Build projections while include-ordered source and graph facts coexist."""
    _validate_display_context(tex_result, source_graph)
    counters = work_counters or TexDisplayScopeWorkCounters()
    display_scope = _prepare_display_scope(source_texts, source_graph, counters)
    references = matching_projection or build_rendered_tex_matching_projection(
        tex_result
    )
    return MappingProxyType(
        {
            statement.tex_id: _project(
                statement,
                references.statement_text(statement),
                source_texts,
                display_scope,
            )
            for statement in tex_result.statements
        }
    )


def build_tex_proof_display_projections(
    tex_result: TexExtractionResult,
    *,
    source_texts: Mapping[str, str],
    source_graph: SourceGraph,
    matching_projection: RenderedTexMatchingProjection | None = None,
    work_counters: TexDisplayScopeWorkCounters | None = None,
) -> Mapping[str, TexStatementDisplayProjection]:
    """Build proof projections with the same bounded renderer as statements."""

    _validate_display_context(tex_result, source_graph)
    counters = work_counters or TexDisplayScopeWorkCounters()
    display_scope = _prepare_display_scope(source_texts, source_graph, counters)
    references = matching_projection or build_rendered_tex_matching_projection(
        tex_result
    )
    return MappingProxyType(
        {
            proof.proof_id: _project(
                proof,
                references.proof_text(proof),
                source_texts,
                display_scope,
            )
            for proof in tex_result.proof_candidates
        }
    )


def _validate_display_context(
    tex_result: TexExtractionResult, source_graph: SourceGraph
) -> None:
    if (
        tex_result.selected_root != source_graph.selected_root
        or tex_result.source_tree_hash != source_graph.source_tree_hash
        or tex_result.reachable_files != source_graph.reachable_files
    ):
        raise TexDisplayProjectionContextError(
            "TeX extraction result and source graph identities disagree"
        )


def build_tex_display_projections(
    tex_result: TexExtractionResult,
    *,
    source_texts: Mapping[str, str],
    source_graph: SourceGraph,
    matching_projection: RenderedTexMatchingProjection | None = None,
    work_counters: TexDisplayScopeWorkCounters | None = None,
) -> tuple[
    Mapping[str, TexStatementDisplayProjection],
    Mapping[str, TexStatementDisplayProjection],
]:
    """Project statements and proofs through one immutable prepared source scope."""

    _validate_display_context(tex_result, source_graph)
    counters = work_counters or TexDisplayScopeWorkCounters()
    display_scope = _prepare_display_scope(source_texts, source_graph, counters)
    references = matching_projection or build_rendered_tex_matching_projection(
        tex_result
    )
    statement_projections = MappingProxyType(
        {
            statement.tex_id: _project(
                statement,
                references.statement_text(statement),
                source_texts,
                display_scope,
            )
            for statement in tex_result.statements
        }
    )
    proof_projections = MappingProxyType(
        {
            proof.proof_id: _project(
                proof,
                references.proof_text(proof),
                source_texts,
                display_scope,
            )
            for proof in tex_result.proof_candidates
        }
    )
    return statement_projections, proof_projections


__all__ = [
    "TEX_DISPLAY_PROJECTOR_VERSION",
    "TexDisplayProjectionContextError",
    "TexDisplayScopeWorkCounters",
    "TexDisplayDiagnostic",
    "TexStatementDisplayProjection",
    "build_tex_display_projections",
    "build_tex_statement_display_projections",
    "build_tex_proof_display_projections",
]
