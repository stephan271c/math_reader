"""Statement extraction from normalized LaTeX content.

This parser owns statement/proof boundaries, not reference resolution. It emits
private spans and labels for later equation blocking and linking, then the
pipeline removes those fields before writing statements.json.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from doc_processing.latex_utils.references.commands import LABEL_RE
from doc_processing.latex_utils.statements.types import ALL_ENV_NAMES, ENV_TO_TYPE
from ..contracts import TexDocumentPosition

from ..latex_utils.statements.aliases import (
    normalize_latex_structure_aliases_with_map,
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
    is_position_in_spans,
    mask_spans,
    only_whitespace_or_comments,
)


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
    source_file_path: str
    document_position: TexDocumentPosition | None = None


def parse_statement_facts(
    tex_content: str,
    tex_file: Path,
    *,
    normalized_content: str | None = None,
    normalized_to_raw: tuple[int, ...] | None = None,
    source_file_rel: str | None = None,
    statement_env_names: list[str] | None = None,
    statement_env_to_type: dict[str, str] | None = None,
    raw_line_starts: tuple[int, ...] | None = None,
    structural_scan: LatexDocumentScan | None = None,
) -> list[ParsedStatementFact]:
    """Parse statement environments from raw TeX and normalized TeX aliases."""
    statements: list[ParsedStatementFact] = []
    active_env_names = (
        statement_env_names if statement_env_names is not None else ALL_ENV_NAMES
    )
    active_env_to_type = (
        statement_env_to_type if statement_env_to_type is not None else ENV_TO_TYPE
    )
    if normalized_content is None:
        normalized_source = normalize_latex_structure_aliases_with_map(
            tex_content, active_env_names
        )
        normalized = normalized_source.text
        raw_boundaries = normalized_source.raw_boundaries
    else:
        normalized = normalized_content
        raw_boundaries = normalized_to_raw or tuple(range(len(normalized) + 1))
    if len(raw_boundaries) != len(normalized) + 1:
        raise ValueError("normalized-to-raw boundary map has the wrong length")

    if raw_line_starts is None:
        _, line_positions_index = line_positions(tex_content)
    else:
        line_positions_index = raw_line_starts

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

    active_env_lookup = {env_name.lower() for env_name in active_env_names}
    scan = structural_scan or scan_latex_document(
        normalized, [*active_env_lookup, "proof", *EQUATION_ENV_NAMES]
    )
    matches: list[LatexEnvironmentSpan] = []
    for env in scan.environments:
        env_name = env.base_name
        if env_name not in active_env_lookup:
            continue
        content = env.body(normalized).strip()
        if is_position_in_spans(scan.blocked_spans, env.start):
            continue
        if scan.is_commented(env.start):
            continue
        if is_commented_out(content):
            continue
        matches.append(env)

    proof_envs = [
        env
        for env in scan.environments
        if env.base_name == "proof"
        and not is_position_in_spans(scan.blocked_spans, env.start)
        and not scan.is_commented(env.start)
    ]

    def relative_ignored_spans(start: int, end: int) -> list[tuple[int, int]]:
        return [
            (max(span_start, start) - start, min(span_end, end) - start)
            for span_start, span_end in scan.blocked_spans
            if span_start < end and span_end > start
        ]

    def find_trailing_proof_env(start: int, end: int) -> LatexEnvironmentSpan | None:
        for proof_env in proof_envs:
            if proof_env.start < start:
                continue
            if proof_env.start >= end:
                return None
            if any(
                start < candidate.start < proof_env.end
                for candidate in matches
                if candidate.start != start
            ):
                return None
            prefix = normalized[start : proof_env.start]
            ignored_spans = relative_ignored_spans(start, proof_env.start)
            if only_whitespace_or_comments(mask_spans(prefix, ignored_spans)):
                return proof_env
            return None
        return None

    canonical_source_file_rel = source_file_rel or tex_file.name
    for idx, match in enumerate(matches):
        env_name = match.base_name
        content_raw = match.body(normalized)
        content = content_raw.strip()
        leading_trim = len(content_raw) - len(content_raw.lstrip())
        content_abs_start = match.body_start + leading_trim
        content_abs_end = content_abs_start + len(content)

        statement_type = active_env_to_type.get(env_name, env_name)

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
        statement_label_text = list(statement_text)
        for nested in scan.environments:
            if (
                nested.base_name not in EQUATION_ENV_NAMES
                or nested.start < statement_normalized_span[0]
                or nested.end > statement_normalized_span[1]
            ):
                continue
            for position in range(
                nested.start - statement_normalized_span[0],
                nested.end - statement_normalized_span[0],
            ):
                statement_label_text[position] = " "
        statement_labels = [
            raw_label
            for raw_label in LABEL_RE.findall("".join(statement_label_text))
            if raw_label
        ]
        # The public label follows the statement text itself; labels discovered
        # only in proof or nested equation content remain private linking facts.
        label = statement_labels[0] if statement_labels else None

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
                latex_label=label,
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
                statement_labels=tuple(statement_labels),
                all_labels=tuple(all_labels),
                source_file_path=str(tex_file),
            )
        )

    return statements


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


__all__ = ["ParsedStatementFact", "parse_statement_facts"]
