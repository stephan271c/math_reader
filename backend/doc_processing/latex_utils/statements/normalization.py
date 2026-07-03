"""Statement text normalization used for matching extracted LaTeX statements.

Normalization is intentionally lossy: comments, citations, references, LaTeX
formatting, and leading printed statement labels are removed before comparison.
"""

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
    """Remove source-only comments and printed statement headings from text."""
    text = strip_latex_comments(text)
    return LEADING_STATEMENT_LABEL_RE.sub("", text)


def normalize_statement_text(text: Any) -> str:
    """Return the canonical comparison key for statement body text."""
    return normalize_latex_text(text, preprocess=strip_comments_and_labels)


__all__ = [
    "LEADING_STATEMENT_LABEL_RE",
    "normalize_statement_text",
    "strip_comments_and_labels",
]
