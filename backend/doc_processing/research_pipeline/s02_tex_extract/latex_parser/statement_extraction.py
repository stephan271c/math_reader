"""Statement extraction from normalized LaTeX content."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from doc_processing.latex_utils.core import LABEL_RE
from doc_processing.latex_utils.environment_discovery import ALL_ENV_NAMES, ENV_TO_TYPE
from doc_processing.latex_utils.reference_normalization import (
    normalize_reference_label_verbatim,
)
from doc_processing.latex_utils.statement_text import (
    extract_trailing_proof_with_offset,
    is_position_commented,
    line_number_from_pos,
    line_positions,
    normalize_shorthand_env_endings,
    split_statement_and_proof_with_offset,
)


def parse_statements(
    tex_content: str,
    tex_file: Path,
    *,
    normalized_content: str | None = None,
    source_file_rel: str | None = None,
    statement_env_names: list[str] | None = None,
    statement_env_to_type: dict[str, str] | None = None,
) -> list[dict]:
    """Parse all mathematical statements from LaTeX content."""
    statements: list[dict[str, Any]] = []
    normalized = (
        normalized_content
        if normalized_content is not None
        else normalize_shorthand_env_endings(tex_content)
    )

    active_env_names = (
        statement_env_names if statement_env_names is not None else ALL_ENV_NAMES
    )
    active_env_to_type = (
        statement_env_to_type if statement_env_to_type is not None else ENV_TO_TYPE
    )
    env_pattern = "|".join(re.escape(name) for name in active_env_names)
    pattern = re.compile(
        r"\\begin\{(" + env_pattern + r")(\*?)\}"
        r"(?:\s*\[[^\]]*\])?"
        r"(.*?)"
        r"\\end\{\1\2\}",
        re.DOTALL | re.IGNORECASE,
    )

    _, line_positions_index = line_positions(normalized)

    def get_line_number(pos: int) -> int:
        return line_number_from_pos(line_positions_index, pos)

    def is_commented_out(content: str) -> bool:
        stripped = content.strip()
        if not stripped:
            return True
        non_empty_lines = [line for line in stripped.split("\n") if line.strip()]
        if not non_empty_lines:
            return True
        return all(line.strip().startswith("%") for line in non_empty_lines)

    matches = list(pattern.finditer(normalized))
    canonical_source_file_rel = source_file_rel or tex_file.name
    for idx, match in enumerate(matches):
        env_name = match.group(1).lower()
        content_raw = match.group(3)
        content = content_raw.strip()

        if is_position_commented(normalized, match.start()):
            continue
        if is_commented_out(content):
            continue

        statement_type = active_env_to_type.get(env_name, env_name)

        line_num = get_line_number(match.start())
        line_end = get_line_number(match.end())

        statement_text, proof_text, inline_proof_offset = (
            split_statement_and_proof_with_offset(content)
        )
        statement_labels = [
            label
            for raw_label in LABEL_RE.findall(statement_text)
            if (label := normalize_reference_label_verbatim(raw_label)) is not None
        ]
        label = statement_labels[0] if statement_labels else None

        all_labels: list[str] = []
        for raw_label in LABEL_RE.findall(content):
            normalized_label = normalize_reference_label_verbatim(raw_label)
            if normalized_label and normalized_label not in all_labels:
                all_labels.append(normalized_label)

        trailing_proof_span: tuple[int, int] | None = None
        if proof_text is None:
            next_start = (
                matches[idx + 1].start() if idx + 1 < len(matches) else len(normalized)
            )
            trailing_segment = normalized[match.end() : next_start]
            trailing_proof, trailing_cut = extract_trailing_proof_with_offset(
                trailing_segment
            )
            if trailing_proof is not None and trailing_cut is not None:
                proof_text = trailing_proof
                proof_abs_start = match.end() + trailing_cut
                trailing_proof_span = (
                    proof_abs_start,
                    proof_abs_start + len(trailing_proof),
                )

        proof_span: tuple[int, int] | None = None
        if inline_proof_offset is not None and proof_text is not None:
            proof_abs_start = match.start(3) + inline_proof_offset
            proof_span = (proof_abs_start, proof_abs_start + len(proof_text))
        elif trailing_proof_span is not None:
            proof_span = trailing_proof_span

        statements.append(
            {
                "type": statement_type,
                "label": label,
                "statement": statement_text,
                "proof": proof_text,
                "source_file": tex_file.name,
                "source_file_rel": canonical_source_file_rel,
                "line_number": line_num,
                "_statement_span": (match.start(), match.end()),
                "_statement_line_span": (line_num, line_end),
                "_proof_span": proof_span,
                "_all_labels": all_labels,
                "_source_file_path": str(tex_file),
                "_source_file_rel": canonical_source_file_rel,
            }
        )

    return statements


def _collect_blocked_spans(
    statements: list[dict[str, Any]],
) -> dict[str, list[tuple[int, int]]]:
    blocked: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for stmt in statements:
        source_file = (
            stmt.get("_source_file_rel")
            or stmt.get("source_file_rel")
            or stmt.get("source_file")
        )
        if not isinstance(source_file, str):
            continue
        span = stmt.get("_statement_span")
        if isinstance(span, tuple) and len(span) == 2:
            blocked[source_file].append((int(span[0]), int(span[1])))
        proof_span = stmt.get("_proof_span")
        if isinstance(proof_span, tuple) and len(proof_span) == 2:
            blocked[source_file].append((int(proof_span[0]), int(proof_span[1])))

    for spans in blocked.values():
        spans.sort(key=lambda item: (item[0], item[1]))
    return blocked
