"""Constant mappings and regex patterns for statement parsing."""

from __future__ import annotations

import re

from latex_utils.aliases import ABSOLUTE_TYPE_GROUP, STATEMENT_ENVIRONMENTS, TYPE_ALIASES

ALL_ENV_NAMES: list[str] = []
for env_names in STATEMENT_ENVIRONMENTS.values():
    ALL_ENV_NAMES.extend(env_names)

ENV_TO_TYPE: dict[str, str] = {}
for canonical, variants in STATEMENT_ENVIRONMENTS.items():
    for variant in variants:
        ENV_TO_TYPE[variant] = canonical

ABSOLUTE_REFERENCE_RE = re.compile(
    rf"\b(?P<type>{ABSOLUTE_TYPE_GROUP})(?:s)?\b"
    r"\.?"
    r"(?:\s+(?:no\.?|number))?"
    r"\s*[:#]?\s*"
    r"[\(\[]?\s*"
    r"(?P<label>"
    r"[A-Za-z]?\d+(?:\.(?:\d+|[A-Za-z]|\([A-Za-z]\)))*(?:[A-Za-z])?"
    r"|[A-Za-z]\.\d+(?:\.(?:\d+|[A-Za-z]|\([A-Za-z]\)))*(?:[A-Za-z])?"
    r")"
    r"\s*[\)\]]?",
    re.IGNORECASE,
)

SUBITEM_TRAILING_RE = re.compile(
    r"(?:\.\(\s*[a-zivxlcdm]+\s*\)|\(\s*[a-zivxlcdm]+\s*\))$",
    re.IGNORECASE,
)
EQUATION_PAREN_SEGMENT_RE = re.compile(r"\(\s*([A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*)\s*\)")
EQUATION_LABEL_GROUP = r"(?:[A-Za-z]?\d+(?:\.\d+)+|[A-Za-z]\.\d+(?:\.\d+)*)"
EQUATION_SUFFIX_STYLE_RE = re.compile(
    rf"^\s*\(\s*{EQUATION_LABEL_GROUP}\s*\)\s*\(\s*(?:[ivxlcdm]+|[a-z])\s*\)\s*$",
    re.IGNORECASE,
)
EQUATION_STYLE_RE = re.compile(
    r"^\s*(?:Eq(?:uation)?\.?\s*)?"
    rf"\(\s*{EQUATION_LABEL_GROUP}\s*\)"
    rf"(?:\s*(?:,|and|-)\s*\(\s*{EQUATION_LABEL_GROUP}\s*\))*\s*$",
    re.IGNORECASE,
)
BRACKET_GROUP_RE = re.compile(r"\[([^\]]+)\]")

PROOF_MARKERS = (
    re.compile(r"\\begin\{proof\*?\}", re.IGNORECASE),
    re.compile(r"\\proof\b", re.IGNORECASE),
    re.compile(r"(?:^|\n)\s*proof\.?(?=\s|$)", re.IGNORECASE),
)

END_COMMAND_TO_ENV = {
    "et": "theorem",
    "el": "lemma",
    "ep": "proposition",
    "ec": "corollary",
    "ed": "definition",
}

EQUATION_ENV_PATTERN = re.compile(
    r"\\begin\{(?P<env>equation|align|alignat|flalign|gather|gathered|multline|split|aligned|eqnarray|displaymath|ieeeeqnarray)(?P<star>\*?)\}"
    r"(?P<body>.*?)"
    r"\\end\{(?P=env)(?P=star)\}",
    re.DOTALL | re.IGNORECASE,
)

TAG_RE = re.compile(r"\\tag\*?\{([^}]*)\}")
LABEL_RE = re.compile(r"\\label\{([^}]*)\}")
NEWLABEL_RE = re.compile(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}")
BIBCITE_RE = re.compile(r"\\bibcite\{([^}]*)\}\{([^}]*)\}")

REF_COMMAND_RE = re.compile(r"\\(?P<cmd>eqref|ref|cref|Cref|autoref|vref|Vref)\{(?P<labels>[^}]+)\}")
CITE_COMMAND_RE = re.compile(
    r"\\cite[a-zA-Z*]*\s*(?:\[[^\]]*\]\s*)?(?:\[[^\]]*\]\s*)?\{(?P<keys>[^}]+)\}"
)
EQUATION_MENTION_RE = re.compile(
    r"(?:\b(?:Eq(?:uation)?|System|Formula|Identity|Estimate)s?\.?\s*)?"
    rf"\(\s*{EQUATION_LABEL_GROUP}\s*\)"
    rf"(?:\s*\(\s*[a-zivxlcdm]+\s*\))?"
    rf"(?:\s*(?:,|and|or|-)\s*\(\s*{EQUATION_LABEL_GROUP}\s*\)\s*(?:\(\s*[a-zivxlcdm]+\s*\))?)*",
    re.IGNORECASE,
)
BIBITEM_RE = re.compile(r"\\bibitem(?:\[[^\]]*\])?\{([^}]*)\}")
NEWTHEOREM_RE = re.compile(
    r"\\newtheorem\*?\{(?P<env>[^}]+)\}"
    r"(?:\[[^\]]+\])?"
    r"\{(?P<title>[^}]*)\}"
    r"(?:\[[^\]]+\])?",
    re.IGNORECASE,
)
DECLARETHEOREM_RE = re.compile(
    r"\\declaretheorem(?:\[(?P<options>[^\]]*)\])?\{(?P<env>[^}]+)\}",
    re.IGNORECASE,
)
DECLARETHEOREM_NAME_RE = re.compile(
    r"(?:^|,)\s*name\s*=\s*(?P<value>\{[^{}]*\}|[^,\]]+)",
    re.IGNORECASE,
)
SPNEWTHEOREM_RE = re.compile(
    r"\\spnewtheorem\*?\{(?P<env>[^}]+)\}\{(?P<title>[^}]*)\}",
    re.IGNORECASE,
)
NEWMDTHEOREMENV_RE = re.compile(
    r"\\newmdtheoremenv\*?"
    r"(?:\[[^\]]+\])?"
    r"\{(?P<env>[^}]+)\}"
    r"(?:\[[^\]]+\])?"
    r"\{(?P<title>[^}]*)\}"
    r"(?:\[[^\]]+\])?",
    re.IGNORECASE,
)

STATEMENT_DELIMITER_RE = re.compile(
    r"\\(?:begin|end)\{(?:"
    + "|".join(re.escape(name) for name in ALL_ENV_NAMES)
    + r"|proof\*?)\}",
    re.IGNORECASE,
)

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
