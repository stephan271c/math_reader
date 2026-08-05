"""Statement extraction from normalized LaTeX content.

This parser owns statement/proof boundaries, not reference resolution. It emits
private spans and labels for later equation blocking and linking, then the
pipeline removes those fields before writing statements.json.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass, replace
import heapq
from pathlib import Path
import re
from typing import Literal

from doc_processing.latex_utils.references.commands import LABEL_RE
from ..contracts import TexDocumentPosition

from ..latex_utils.statements.aliases import (
    NormalizedLatexSource,
    normalize_latex_structure_aliases_with_map,
)
from ..latex_utils.statements.discovery import (
    StatementEnvironmentDiscovery,
    discover_statement_environment_types,
)
from ..latex_utils.statements.context import (
    line_number_from_pos,
    line_positions,
)
from ..latex_utils.statements.proof import (
    extract_trailing_proof_with_offset,
    split_statement_and_proof_with_offset,
)
from ..latex_utils.syntax.environments import (
    LatexDocumentScan,
    LatexEnvironmentSpan,
    scan_latex_document,
)
from ..latex_utils.syntax.math_spans import EQUATION_ENV_NAMES
from ..latex_utils.syntax.spans import (
    mask_spans,
    only_whitespace_or_comments,
)

_RAW_ENVIRONMENT_TOKEN_RE = re.compile(
    r"\\(?P<kind>begin|end)(?:\s|%[^\n]*(?:\n|$))*\{(?P<name>[^{}]+?)\}",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ContainedEquationFact:
    """One equation associated with a statement or its attached proof."""

    owner_region: Literal["statement", "proof"]
    environment_name: str
    normalized_span: tuple[int, int]
    normalized_body_span: tuple[int, int]
    raw_span: tuple[int, int] | None
    raw_body_span: tuple[int, int] | None
    labels: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ParsedStatementFact:
    """Parser-local statement syntax facts before canonical graph assembly."""

    canonical_type: str
    environment_name: str
    latex_label: str | None
    statement: str
    proof: str | None
    source_file: str
    source_file_rel: str
    line_number: int
    statement_span: tuple[int, int]
    environment_span: tuple[int, int]
    normalized_statement_span: tuple[int, int]
    normalized_environment_span: tuple[int, int]
    statement_line_span: tuple[int, int]
    proof_span: tuple[int, int] | None
    normalized_proof_span: tuple[int, int] | None
    statement_labels: tuple[str, ...]
    all_labels: tuple[str, ...]
    contained_equations: tuple[ContainedEquationFact, ...]
    source_file_path: str
    document_position: TexDocumentPosition | None = None
    source_environment: str | None = None
    source_title: str | None = None
    display_type: str | None = None
    type_mapping: Literal["exact", "alias", "neutral"] = "exact"


@dataclass(frozen=True, slots=True)
class PreparedStatementParseInput:
    """One source-bound set of facts ready for statement parsing."""

    raw_source: str
    tex_file: Path
    source_file_rel: str
    normalized_source: NormalizedLatexSource
    environment_discovery: StatementEnvironmentDiscovery
    raw_line_starts: tuple[int, ...]
    structural_scan: LatexDocumentScan

    def __post_init__(self) -> None:
        if not self.tex_file.name:
            raise ValueError("prepared statement input requires a source filename")
        if (
            not self.source_file_rel
            or Path(self.source_file_rel).is_absolute()
            or self.source_file_rel != self.source_file_rel.strip()
        ):
            raise ValueError(
                "prepared statement input requires relative source identity"
            )
        relative_path = Path(self.source_file_rel)
        if self.tex_file.as_posix() != relative_path.as_posix() and (
            not self.tex_file.is_absolute()
            or len(self.tex_file.parts) < len(relative_path.parts)
            or self.tex_file.parts[-len(relative_path.parts) :] != relative_path.parts
        ):
            raise ValueError(
                "prepared statement source path disagrees with its relative identity"
            )
        if not self.normalized_source.matches_raw_source(self.raw_source):
            raise ValueError("normalized statement source belongs to different raw TeX")
        if (
            self.normalized_source.environment_names
            != self.environment_discovery.environment_names
        ):
            raise ValueError(
                "normalized statement source belongs to a different environment policy"
            )
        structural_environment_names = (
            *self.environment_discovery.environment_names,
            "proof",
            *EQUATION_ENV_NAMES,
        )
        if not self.structural_scan.matches(
            self.normalized_source.normalized_source_sha256,
            structural_environment_names,
        ):
            raise ValueError(
                "statement structural scan belongs to a different source or policy"
            )
        if (
            len(self.raw_line_starts) != self.raw_source.count("\n") + 1
            or not self.raw_line_starts
            or self.raw_line_starts[0] != 0
            or any(
                start <= previous
                or start > len(self.raw_source)
                or self.raw_source[start - 1] != "\n"
                for previous, start in zip(
                    self.raw_line_starts, self.raw_line_starts[1:]
                )
            )
        ):
            raise ValueError("raw line starts do not describe the prepared raw source")


_DEFAULT_STATEMENT_ENVIRONMENT_DISCOVERY = discover_statement_environment_types({})


def _raw_equation_projection(
    tex_content: str,
    raw_boundaries: tuple[int, ...],
    environment: LatexEnvironmentSpan,
) -> tuple[
    tuple[int, int] | None,
    tuple[int, int] | None,
    tuple[str, ...],
]:
    raw_environment_start = raw_boundaries[environment.start]
    raw_environment_end_start = raw_boundaries[environment.body_end]
    raw_begin = _RAW_ENVIRONMENT_TOKEN_RE.match(
        tex_content,
        raw_environment_start,
    )
    raw_end = _RAW_ENVIRONMENT_TOKEN_RE.match(
        tex_content,
        raw_environment_end_start,
    )
    if (
        raw_begin is None
        or raw_begin.group("kind").casefold() != "begin"
        or raw_begin.group("name").strip() != environment.name
        or raw_end is None
        or raw_end.group("kind").casefold() != "end"
        or raw_end.group("name").strip() != environment.name
    ):
        return None, None, ()

    raw_body_span = (
        raw_boundaries[environment.body_start],
        raw_boundaries[environment.body_end],
    )
    labels = tuple(
        dict.fromkeys(
            label
            for label in LABEL_RE.findall(
                tex_content[raw_body_span[0] : raw_body_span[1]]
            )
            if label
        )
    )
    return (
        (
            raw_environment_start,
            raw_boundaries[environment.end],
        ),
        raw_body_span,
        labels,
    )


def _associate_contained_equations(
    statements: list[ParsedStatementFact],
    *,
    scan: LatexDocumentScan,
    normalized: str,
    tex_content: str,
    raw_boundaries: tuple[int, ...],
) -> list[ParsedStatementFact]:
    """Associate ordered equations with all containing statement/proof ranges."""

    owner_ranges: list[tuple[int, int, int, Literal["statement", "proof"]]] = []
    for index, statement in enumerate(statements):
        owner_ranges.append((*statement.normalized_statement_span, index, "statement"))
        if statement.normalized_proof_span is not None:
            owner_ranges.append((*statement.normalized_proof_span, index, "proof"))
    owner_ranges.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

    contained: list[list[ContainedEquationFact]] = [[] for _ in statements]
    active_ranges: dict[int, tuple[int, int, int, Literal["statement", "proof"]]] = {}
    active_ends: list[tuple[int, int]] = []
    range_index = 0
    for environment in scan.environments:
        if environment.base_name not in EQUATION_ENV_NAMES:
            continue
        while (
            range_index < len(owner_ranges)
            and owner_ranges[range_index][0] <= environment.start
        ):
            owner = owner_ranges[range_index]
            active_ranges[range_index] = owner
            heapq.heappush(active_ends, (owner[1], range_index))
            range_index += 1
        while active_ends and active_ends[0][0] <= environment.start:
            _, expired_index = heapq.heappop(active_ends)
            active_ranges.pop(expired_index, None)

        owners: dict[int, Literal["statement", "proof"]] = {}
        for _, owner_end, statement_index, region in active_ranges.values():
            if environment.end > owner_end:
                continue
            current = owners.get(statement_index)
            if current is None or (current == "proof" and region == "statement"):
                owners[statement_index] = region
        if not owners:
            continue

        raw_span, raw_body_span, labels = _raw_equation_projection(
            tex_content,
            raw_boundaries,
            environment,
        )
        for statement_index, region in owners.items():
            contained[statement_index].append(
                ContainedEquationFact(
                    owner_region=region,
                    environment_name=environment.name,
                    normalized_span=(environment.start, environment.end),
                    normalized_body_span=(
                        environment.body_start,
                        environment.body_end,
                    ),
                    raw_span=raw_span,
                    raw_body_span=raw_body_span,
                    labels=labels,
                )
            )

    associated: list[ParsedStatementFact] = []
    for statement, equations in zip(statements, contained, strict=True):
        start, end = statement.normalized_statement_span
        statement_label_text = list(normalized[start:end])
        for equation in equations:
            if equation.owner_region != "statement":
                continue
            equation_start, equation_end = equation.normalized_span
            for position in range(equation_start - start, equation_end - start):
                statement_label_text[position] = " "
        statement_labels = tuple(
            raw_label
            for raw_label in LABEL_RE.findall("".join(statement_label_text))
            if raw_label
        )
        associated.append(
            replace(
                statement,
                latex_label=statement_labels[0] if statement_labels else None,
                statement_labels=statement_labels,
                contained_equations=tuple(equations),
            )
        )
    return associated


def _raw_statement_parse_input(
    tex_content: str,
    tex_file: Path,
) -> PreparedStatementParseInput:
    discovery = _DEFAULT_STATEMENT_ENVIRONMENT_DISCOVERY
    normalized_source = normalize_latex_structure_aliases_with_map(
        tex_content, discovery.environment_names
    )
    structural_environment_names = [
        *discovery.environment_names,
        "proof",
        *EQUATION_ENV_NAMES,
    ]
    _, raw_line_starts = line_positions(tex_content)
    return PreparedStatementParseInput(
        raw_source=tex_content,
        tex_file=tex_file,
        source_file_rel=tex_file.name,
        environment_discovery=discovery,
        raw_line_starts=tuple(raw_line_starts),
        normalized_source=normalized_source,
        structural_scan=scan_latex_document(
            normalized_source.text, structural_environment_names
        ),
    )


def parse_statement_facts(
    tex_content: str,
    tex_file: Path,
) -> list[ParsedStatementFact]:
    """Parse raw TeX using the canonical statement environment policy."""
    return parse_prepared_statement_facts(
        _raw_statement_parse_input(tex_content, tex_file)
    )


def parse_prepared_statement_facts(
    prepared: PreparedStatementParseInput,
) -> list[ParsedStatementFact]:
    """Parse one coherent set of source-bound prepared statement facts."""
    return _parse_prepared_statement_facts(prepared)


def _parse_prepared_statement_facts(
    prepared: PreparedStatementParseInput,
) -> list[ParsedStatementFact]:
    statements: list[ParsedStatementFact] = []
    tex_content = prepared.raw_source
    tex_file = prepared.tex_file
    normalized = prepared.normalized_source.text
    raw_boundaries = prepared.normalized_source.raw_boundaries
    line_positions_index = prepared.raw_line_starts
    active_env_names = prepared.environment_discovery.environment_names

    def raw_span(start: int, end: int) -> tuple[int, int]:
        return raw_boundaries[start], raw_boundaries[end]

    def is_commented_out(content: str) -> bool:
        stripped = content.strip()
        if not stripped:
            return True
        non_empty_lines = [line for line in stripped.split("\n") if line.strip()]
        if not non_empty_lines:
            return True
        return all(line.strip().startswith("%") for line in non_empty_lines)

    active_env_lookup = {env_name for env_name in active_env_names}
    scan = prepared.structural_scan
    blocked_spans = tuple(sorted(scan.blocked_spans))
    blocked_starts = tuple(start for start, _end in blocked_spans)
    blocked_ends = tuple(end for _start, end in blocked_spans)

    def position_is_blocked(position: int) -> bool:
        span_index = bisect_right(blocked_starts, position) - 1
        return span_index >= 0 and position < blocked_ends[span_index]

    def relative_ignored_spans(start: int, end: int) -> list[tuple[int, int]]:
        span_index = bisect_right(blocked_ends, start)
        overlaps: list[tuple[int, int]] = []
        while span_index < len(blocked_spans):
            span_start, span_end = blocked_spans[span_index]
            if span_start >= end:
                break
            overlaps.append(
                (max(span_start, start) - start, min(span_end, end) - start)
            )
            span_index += 1
        return overlaps

    matches: list[LatexEnvironmentSpan] = []
    for env in scan.environments:
        env_name = env.base_name
        if env_name not in active_env_lookup:
            continue
        content = env.body(normalized).strip()
        if position_is_blocked(env.start):
            continue
        if scan.is_commented(env.start):
            continue
        if is_commented_out(content):
            continue
        matches.append(env)
    matches.sort(key=lambda env: (env.start, env.end))

    proof_envs = [
        env
        for env in scan.environments
        if env.base_name == "proof"
        and not position_is_blocked(env.start)
        and not scan.is_commented(env.start)
    ]
    proof_envs.sort(key=lambda env: (env.start, env.end))
    proof_starts = tuple(env.start for env in proof_envs)
    statement_starts = tuple(env.start for env in matches)

    def find_trailing_proof_env(start: int, end: int) -> LatexEnvironmentSpan | None:
        proof_index = bisect_left(proof_starts, start)
        if proof_index >= len(proof_envs):
            return None
        proof_env = proof_envs[proof_index]
        if proof_env.start >= end:
            return None

        statement_index = bisect_right(statement_starts, start)
        if (
            statement_index < len(statement_starts)
            and statement_starts[statement_index] < proof_env.end
        ):
            return None

        prefix = normalized[start : proof_env.start]
        ignored_spans = relative_ignored_spans(start, proof_env.start)
        if only_whitespace_or_comments(mask_spans(prefix, ignored_spans)):
            return proof_env
        return None

    canonical_source_file_rel = prepared.source_file_rel
    for idx, match in enumerate(matches):
        env_name = match.base_name
        content_raw = match.body(normalized)
        content = content_raw.strip()
        leading_trim = len(content_raw) - len(content_raw.lstrip())
        content_abs_start = match.body_start + leading_trim
        content_abs_end = content_abs_start + len(content)

        decision = prepared.environment_discovery.decisions[env_name]
        statement_type = decision.canonical_type

        raw_environment_start, raw_environment_end = raw_span(match.start, match.end)
        line_num = line_number_from_pos(line_positions_index, raw_environment_start)
        line_end = line_number_from_pos(line_positions_index, raw_environment_end)

        statement_text, proof_text, inline_proof_offset = (
            split_statement_and_proof_with_offset(
                content,
                ignored_spans=relative_ignored_spans(
                    content_abs_start, content_abs_end
                ),
            )
        )
        statement_rel_start = content.find(statement_text)
        statement_normalized_span = (
            content_abs_start + statement_rel_start,
            content_abs_start + statement_rel_start + len(statement_text),
        )
        all_labels: list[str] = []
        for raw_label in LABEL_RE.findall(content):
            if raw_label and raw_label not in all_labels:
                all_labels.append(raw_label)

        trailing_proof_span: tuple[int, int] | None = None
        if proof_text is None:
            next_start = (
                matches[idx + 1].start if idx + 1 < len(matches) else len(normalized)
            )
            proof_env = find_trailing_proof_env(match.end, next_start)
            if proof_env is not None:
                proof_text = proof_env.source(normalized).strip()
                trailing_proof_span = (
                    proof_env.start,
                    proof_env.end,
                )
            else:
                trailing_segment = normalized[match.end : next_start]
                trailing_proof, trailing_cut = extract_trailing_proof_with_offset(
                    trailing_segment,
                    ignored_spans=relative_ignored_spans(match.end, next_start),
                )
                if trailing_proof is not None and trailing_cut is not None:
                    proof_text = trailing_proof
                    proof_rel_start = trailing_segment.find(
                        trailing_proof, trailing_cut
                    )
                    proof_abs_start = match.end + proof_rel_start
                    trailing_proof_span = (
                        proof_abs_start,
                        proof_abs_start + len(trailing_proof),
                    )

        proof_span: tuple[int, int] | None = None
        normalized_proof_span: tuple[int, int] | None = None
        if inline_proof_offset is not None and proof_text is not None:
            proof_search_start = inline_proof_offset
            proof_rel_start = content.find(proof_text, proof_search_start)
            proof_abs_start = content_abs_start + proof_rel_start
            normalized_proof_span = (
                proof_abs_start,
                proof_abs_start + len(proof_text),
            )
            proof_span = raw_span(*normalized_proof_span)
        elif trailing_proof_span is not None:
            normalized_proof_span = trailing_proof_span
            proof_span = raw_span(*normalized_proof_span)

        statement_span = raw_span(*statement_normalized_span)
        raw_statement_text = tex_content[statement_span[0] : statement_span[1]]
        raw_proof_text = (
            tex_content[proof_span[0] : proof_span[1]]
            if proof_span is not None
            else None
        )

        statements.append(
            ParsedStatementFact(
                canonical_type=statement_type,
                environment_name=env_name,
                latex_label=None,
                statement=raw_statement_text,
                proof=raw_proof_text,
                source_file=tex_file.name,
                source_file_rel=canonical_source_file_rel,
                line_number=line_num,
                statement_span=statement_span,
                environment_span=(raw_environment_start, raw_environment_end),
                normalized_statement_span=statement_normalized_span,
                normalized_environment_span=(match.start, match.end),
                statement_line_span=(line_num, line_end),
                proof_span=proof_span,
                normalized_proof_span=normalized_proof_span,
                statement_labels=(),
                all_labels=tuple(all_labels),
                contained_equations=(),
                source_file_path=str(tex_file),
                source_environment=decision.source_environment,
                source_title=decision.declared_title,
                display_type=decision.display_type,
                type_mapping=decision.mapping,
            )
        )

    return _associate_contained_equations(
        statements,
        scan=scan,
        normalized=normalized,
        tex_content=tex_content,
        raw_boundaries=raw_boundaries,
    )


def _collect_blocked_spans(
    statements: list[ParsedStatementFact],
) -> dict[str, list[tuple[int, int]]]:
    """Group statement/proof spans that standalone equation extraction must skip."""
    blocked: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for statement in statements:
        blocked[statement.source_file_rel].append(statement.normalized_environment_span)
        if statement.normalized_proof_span is not None:
            blocked[statement.source_file_rel].append(statement.normalized_proof_span)

    for spans in blocked.values():
        spans.sort(key=lambda item: (item[0], item[1]))
    return blocked


__all__ = [
    "ContainedEquationFact",
    "ParsedStatementFact",
    "PreparedStatementParseInput",
    "parse_prepared_statement_facts",
    "parse_statement_facts",
]
