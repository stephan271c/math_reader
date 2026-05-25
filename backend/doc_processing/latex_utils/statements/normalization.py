"""Statement-specific LaTeX text normalization helpers."""

from __future__ import annotations

import re
from typing import Any

from ..syntax.text import normalize_latex_text, strip_latex_comments

LEADING_STATEMENT_LABEL_RE = re.compile(
    r"^\s*(?:definition|notation|algorithm|example|remark|assumption|observation|"
    r"lemma|proposition|theorem|corollary|conjecture|claim|problem|exercise"
    r")\s+\d+(?:\.\d+)*(?:\s*\([^)]*\))?\.?\s*",
    re.IGNORECASE,
)


def strip_comments_and_labels(text: str) -> str:
    text = strip_latex_comments(text)
    return LEADING_STATEMENT_LABEL_RE.sub("", text)


def normalize_statement_text(text: Any) -> str:
    return normalize_latex_text(text, preprocess=strip_comments_and_labels)


__all__ = [
    "LEADING_STATEMENT_LABEL_RE",
    "normalize_statement_text",
    "strip_comments_and_labels",
]
