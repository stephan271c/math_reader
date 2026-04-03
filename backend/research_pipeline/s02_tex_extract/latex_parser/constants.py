"""Source-extraction regex patterns and constant mappings for statement parsing."""

from __future__ import annotations

import re

from backend.latex_utils.core import BIBITEM_RE, CITE_COMMAND_RE, LABEL_RE, REF_COMMAND_RE
from backend.latex_utils.grammar import EQUATION_ENV_PATTERN, TAG_RE

FIGURE_CONTEXT_RE = re.compile(r"\\begin\{figure\*?\}|\\caption\{|\\includegraphics", re.IGNORECASE)
TABLE_CONTEXT_RE = re.compile(r"\\begin\{table\*?\}", re.IGNORECASE)
SECTION_CONTEXT_RE = re.compile(r"\\(?:sub)*section\*?\{|\\chapter\*?\{|\\part\*?\{|\\paragraph\*?\{", re.IGNORECASE)
ITEM_CONTEXT_RE = re.compile(r"\\item\b|\\begin\{(?:itemize|enumerate|description)\}", re.IGNORECASE)

NON_MATH_LABEL_PREFIXES: dict[str, tuple[str, ...]] = {
    "figure": ("fig", "figure", "img", "image", "plot"),
    "table": ("tab", "table", "tbl"),
    "section": ("sec", "section", "subsec", "subsection", "chap", "chapter", "app", "appendix"),
    "item": ("item", "itm", "enum"),
}

NON_MATH_REASON_PRIORITY = {
    "figure": 0,
    "table": 1,
    "section": 2,
    "item": 3,
}
