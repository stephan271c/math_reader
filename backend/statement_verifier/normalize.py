from __future__ import annotations

import re
import unicodedata
from typing import Any

from backend.latex_utils.text_normalization import (
    LATEX_COMMAND_TOKEN_MAP,
    RE as LATEX_TEXT_RE,
    join_spaced_letters,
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
    normalized = unicodedata.normalize("NFKC", str(text or ""))
    normalized = strip_comments_and_labels(normalized)
    normalized = strip_citations_and_refs(normalized)
    normalized = normalized.lower().replace("\n", " ")
    normalized = normalize_operators(normalized)
    normalized = strip_latex_delimiters(normalized)
    normalized = unwrap_format_commands(normalized)
    normalized = strip_remaining_latex(normalized)
    normalized = RE["spaced_letters"].sub(join_spaced_letters, normalized)
    normalized = re.sub(r"[^a-z0-9_]+", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


__all__ = [
    "LATEX_COMMAND_TOKEN_MAP",
    "RE",
    "join_spaced_letters",
    "normalize_operators",
    "normalize_statement_text",
    "replace_latex_command",
    "strip_citations_and_refs",
    "strip_comments_and_labels",
    "strip_latex_delimiters",
    "strip_remaining_latex",
    "unwrap_format_commands",
]
