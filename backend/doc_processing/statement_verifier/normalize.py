from __future__ import annotations

import re
from typing import Any

from doc_processing.latex_utils.tex_normalization import (
    LATEX_COMMAND_TOKEN_MAP,
    RE as LATEX_TEXT_RE,
    normalize_latex_text,
    normalize_operators,
    replace_latex_command,
    strip_citations_and_refs,
    strip_latex_comments,
    strip_latex_delimiters,
    strip_remaining_latex,
    unwrap_format_commands,
)

RE = {
    **LATEX_TEXT_RE,
    "part_number": re.compile(r"_part_(\d+)\.json$"),
    "leading_label": re.compile(
        r"^\s*(?:definition|notation|algorithm|example|remark|assumption|observation|"
        r"lemma|proposition|theorem|corollary|conjecture|claim|problem|exercise"
        r")\s+\d+(?:\.\d+)*(?:\s*\([^)]*\))?\.?\s*",
        re.IGNORECASE,
    ),
}


def strip_comments_and_labels(text: str) -> str:
    text = strip_latex_comments(text)
    return RE["leading_label"].sub("", text)


def normalize_statement_text(text: Any) -> str:
    return normalize_latex_text(text, preprocess=strip_comments_and_labels)


__all__ = [
    "LATEX_COMMAND_TOKEN_MAP",
    "RE",
    "normalize_operators",
    "normalize_statement_text",
    "replace_latex_command",
    "strip_citations_and_refs",
    "strip_comments_and_labels",
    "strip_latex_delimiters",
    "strip_remaining_latex",
    "unwrap_format_commands",
]
