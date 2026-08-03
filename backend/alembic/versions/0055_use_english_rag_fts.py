"""use English stemming for normalized RAG full-text search

Revision ID: 0055_use_english_rag_fts
Revises: 0054_repair_observability_cost
"""

from __future__ import annotations

import re
import unicodedata

from alembic import op
import sqlalchemy as sa


revision = "0055_use_english_rag_fts"
down_revision = "0054_repair_observability_cost"
branch_labels = None
depends_on = None


SIMPLE_INDEX_NAME = "ix_document_chunks_search_text_gin"
ENGLISH_INDEX_NAME = "ix_document_chunks_search_text_english_gin"
BACKFILL_BATCH_SIZE = 500

_RENDERED_CHAR_TRANSLATIONS = str.maketrans(
    {
        "\u00a0": " ",
        "\u00ad": "",
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00b7": " math_dot ",
        "\u00d7": " math_times ",
        "\u00f7": " math_divide ",
        "\u00ac": " logic_not ",
        "\u2192": " math_to ",
        "\u2190": " math_from ",
        "\u2194": " math_iff ",
        "\u21a6": " math_mapsto ",
        "\u21d2": " math_implies ",
        "\u21d4": " math_iff ",
        "\u2208": " math_in ",
        "\u2209": " math_notin ",
        "\u221d": " math_propto ",
        "\u2227": " logic_and ",
        "\u2228": " logic_or ",
        "\u22c5": " math_dot ",
        "\u2264": " le ",
        "\u2265": " ge ",
        "\u2260": " ne ",
        "\u221e": " infty ",
        "\u2211": " sum ",
        "\u220f": " prod ",
        "\u222b": " int ",
        "\u221a": " sqrt ",
        "\u2248": " approx ",
        "\u2282": " subset ",
        "\u2286": " subseteq ",
        "\u2283": " supset ",
        "\u2287": " supseteq ",
        "\u2229": " cap ",
        "\u222a": " cup ",
        "\u2200": " forall ",
        "\u2203": " exists ",
        "\u2205": " emptyset ",
        "\u2115": " n natural set_natural ",
        "\u211a": " q rational set_rational ",
        "\u211d": " r real set_real ",
        "\u2124": " z integer set_integer ",
        "\u2102": " c complex set_complex ",
        "\u03b1": " alpha ",
        "\u03b2": " beta ",
        "\u03b3": " gamma ",
        "\u03b4": " delta ",
        "\u03b5": " epsilon ",
        "\u03b6": " zeta ",
        "\u03b7": " eta ",
        "\u03b8": " theta ",
        "\u03b9": " iota ",
        "\u03ba": " kappa ",
        "\u03bb": " lambda ",
        "\u03bc": " mu ",
        "\u03bd": " nu ",
        "\u03be": " xi ",
        "\u03bf": " omicron ",
        "\u03c0": " pi ",
        "\u03c1": " rho ",
        "\u03c3": " sigma ",
        "\u03c4": " tau ",
        "\u03c5": " upsilon ",
        "\u03c6": " phi ",
        "\u03c7": " chi ",
        "\u03c8": " psi ",
        "\u03c9": " omega ",
        "\u0393": " gamma ",
        "\u0394": " delta ",
        "\u0398": " theta ",
        "\u039b": " lambda ",
        "\u039e": " xi ",
        "\u03a0": " pi ",
        "\u03a3": " sigma ",
        "\u03a6": " phi ",
        "\u03a8": " psi ",
        "\u03a9": " omega ",
    }
)

_COMMAND_TOKEN_MAP = {
    "alpha": "alpha",
    "beta": "beta",
    "gamma": "gamma",
    "delta": "delta",
    "epsilon": "epsilon",
    "varepsilon": "epsilon",
    "zeta": "zeta",
    "eta": "eta",
    "theta": "theta",
    "vartheta": "theta",
    "iota": "iota",
    "kappa": "kappa",
    "lambda": "lambda",
    "mu": "mu",
    "nu": "nu",
    "xi": "xi",
    "pi": "pi",
    "varpi": "pi",
    "rho": "rho",
    "varrho": "rho",
    "sigma": "sigma",
    "varsigma": "sigma",
    "tau": "tau",
    "upsilon": "upsilon",
    "phi": "phi",
    "varphi": "phi",
    "chi": "chi",
    "psi": "psi",
    "omega": "omega",
    "infty": "infty",
    "leq": "le",
    "leqslant": "le",
    "geq": "ge",
    "geqslant": "ge",
    "ne": "ne",
    "neq": "ne",
    "le": "le",
    "ge": "ge",
    "lt": "lt",
    "gt": "gt",
    "approx": "approx",
    "propto": "math_propto",
    "in": "math_in",
    "notin": "math_notin",
    "ni": "contains",
    "subset": "subset",
    "subseteq": "subseteq",
    "supset": "supset",
    "supseteq": "supseteq",
    "cap": "cap",
    "cup": "cup",
    "setminus": "setminus",
    "emptyset": "emptyset",
    "varnothing": "emptyset",
    "forall": "forall",
    "exists": "exists",
    "nexists": "notexists",
    "sum": "sum",
    "prod": "prod",
    "coprod": "coprod",
    "int": "int",
    "oint": "oint",
    "sqrt": "sqrt",
    "partial": "partial",
    "nabla": "nabla",
    "lim": "lim",
    "sup": "sup",
    "inf": "inf",
    "max": "max",
    "min": "min",
    "times": "math_times",
    "div": "math_divide",
    "cdot": "math_dot",
    "ast": "ast",
    "otimes": "otimes",
    "oplus": "oplus",
    "odot": "odot",
    "pm": "plusminus",
    "mp": "minusplus",
    "to": "math_to",
    "mapsto": "math_mapsto",
    "rightarrow": "math_to",
    "longrightarrow": "math_to",
    "leftarrow": "math_from",
    "longleftarrow": "math_from",
    "leftrightarrow": "math_iff",
    "longleftrightarrow": "math_iff",
    "Rightarrow": "math_implies",
    "Longrightarrow": "math_implies",
    "Leftarrow": "math_impliedby",
    "Longleftarrow": "math_impliedby",
    "Leftrightarrow": "math_iff",
    "Longleftrightarrow": "math_iff",
    "implies": "math_implies",
    "iff": "math_iff",
    "land": "logic_and",
    "wedge": "logic_and",
    "lor": "logic_or",
    "vee": "logic_or",
    "neg": "logic_not",
    "lnot": "logic_not",
}

_MATHBB_EXPANSIONS = {
    "n": "n natural set_natural",
    "q": "q rational set_rational",
    "r": "r real set_real",
    "z": "z integer set_integer",
    "c": "c complex set_complex",
}
_SET_TERM_PATTERNS = (
    (re.compile(r"\bnatural(?:\s+numbers?|\s+number|_numbers?|s)\b"), "natural"),
    (re.compile(r"\brational(?:\s+numbers?|\s+number|_numbers?|s)\b"), "rational"),
    (re.compile(r"\breal(?:\s+numbers?|\s+number|_numbers?|s)\b"), "real"),
    (re.compile(r"\binteger(?:\s+numbers?|\s+number|_numbers?|s)\b"), "integer"),
    (re.compile(r"\bcomplex(?:\s+numbers?|\s+number|_numbers?|es)\b"), "complex"),
)
_FORMAT_COMMAND_RE = re.compile(
    r"\\(?:operatorname|mathrm|mathbf|mathit|text|textrm|mathbb|mathcal"
    r"|mathsf|mathtt|boldsymbol|bm|emph)\s*\{([^{}]*)\}"
)
_SPACED_LETTERS_RE = re.compile(r"\b(?:[a-zA-Z]\s+){2,}[a-zA-Z]\b")
_LATEX_COMMENT_RE = re.compile(r"(?<!\\)%.*$")
_MATHBB_RE = re.compile(r"\\mathbb\s*\{\s*([A-Za-z])\s*\}")
_REFERENCE_COMMAND_RE = re.compile(
    r"\\(?P<cmd>eqref|ref|label|thlabel|autoref|cref|Cref|pageref|vref|"
    r"cite[a-zA-Z*]*)\s*\{(?P<arg>[^{}]*)\}"
)
_GENERIC_COMMAND_RE = re.compile(r"\\([a-zA-Z]+)\*?")
_MARKDOWN_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]+\)")
_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_BEGIN_END_RE = re.compile(r"\\(?:begin|end)\{[^}]+\}")


def _normalize_search_text(text: object) -> str:
    normalized = str(text or "").translate(_RENDERED_CHAR_TRANSLATIONS)
    normalized = unicodedata.normalize("NFKC", normalized)
    normalized = normalized.translate(_RENDERED_CHAR_TRANSLATIONS)
    normalized = "\n".join(
        _LATEX_COMMENT_RE.sub(" ", line) for line in normalized.splitlines()
    )
    normalized = _MARKDOWN_IMAGE_RE.sub(r" \1 ", normalized)
    normalized = _MARKDOWN_LINK_RE.sub(r" \1 ", normalized)
    normalized = _REFERENCE_COMMAND_RE.sub(_replace_reference_command, normalized)
    normalized = _MATHBB_RE.sub(_replace_mathbb, normalized)
    normalized = _normalize_literal_operators(normalized)
    normalized = _strip_latex_delimiters(normalized)
    previous = None
    while previous != normalized:
        previous = normalized
        normalized = _FORMAT_COMMAND_RE.sub(r" \1 ", normalized)
    normalized = _GENERIC_COMMAND_RE.sub(_replace_latex_command, normalized)
    normalized = re.sub(r"\\[,;:!]", " ", normalized)
    normalized = re.sub(r"\\.", " ", normalized)
    normalized = normalized.replace("\r", "\n").replace("-\n", "")
    normalized = normalized.replace("\n", " ").lower()
    normalized = _SPACED_LETTERS_RE.sub(
        lambda match: match.group(0).replace(" ", ""), normalized
    )
    normalized = re.sub(r"[^a-z0-9_]+", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    for pattern, plain_term in _SET_TERM_PATTERNS:
        normalized = pattern.sub(f"{plain_term} set_{plain_term}", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def _replace_reference_command(match: re.Match[str]) -> str:
    command = match.group("cmd").lower()
    if command.startswith("cite"):
        command = "cite"
    args = unicodedata.normalize("NFKC", match.group("arg"))
    args = args.translate(_RENDERED_CHAR_TRANSLATIONS)
    args = re.sub(r"[^A-Za-z0-9_]+", " ", args)
    args = re.sub(r"\s+", " ", args).strip().lower()
    return f" {command} {args} "


def _replace_mathbb(match: re.Match[str]) -> str:
    value = match.group(1).lower()
    return f" {_MATHBB_EXPANSIONS.get(value, value)} "


def _replace_latex_command(match: re.Match[str]) -> str:
    command = match.group(1)
    token = _COMMAND_TOKEN_MAP.get(command) or _COMMAND_TOKEN_MAP.get(command.lower())
    return f" {token} " if token else " "


def _normalize_literal_operators(text: str) -> str:
    return (
        text.replace("<=>", " math_iff ")
        .replace("<->", " math_iff ")
        .replace("=>", " math_implies ")
        .replace("->", " math_to ")
        .replace(">=", " ge ")
        .replace("<=", " le ")
        .replace("=<", " le ")
        .replace("!=", " ne ")
        .replace(">", " gt ")
        .replace("<", " lt ")
    )


def _strip_latex_delimiters(text: str) -> str:
    for old in ("$$", "$", "\\(", "\\)", "\\[", "\\]"):
        text = text.replace(old, " ")
    text = re.sub(r"\\(?:left|right)(?![a-zA-Z])", " ", text)
    return _BEGIN_END_RE.sub(" ", text)


def _backfill_search_text() -> None:
    bind = op.get_bind()
    chunks = sa.table(
        "document_chunks",
        sa.column("id", sa.Uuid()),
        sa.column("text", sa.Text()),
        sa.column("search_text", sa.Text()),
    )
    last_id = None
    while True:
        statement = sa.select(
            chunks.c.id,
            chunks.c.text,
            chunks.c.search_text,
        ).order_by(chunks.c.id.asc())
        if last_id is not None:
            statement = statement.where(chunks.c.id > last_id)
        rows = bind.execute(statement.limit(BACKFILL_BATCH_SIZE)).all()
        if not rows:
            return
        for chunk_id, text, search_text in rows:
            normalized = _normalize_search_text(text)
            if normalized != search_text:
                bind.execute(
                    chunks.update()
                    .where(chunks.c.id == chunk_id)
                    .values(search_text=normalized)
                )
        last_id = rows[-1][0]


def upgrade() -> None:
    bind = op.get_bind()
    _backfill_search_text()
    if bind.dialect.name != "postgresql":
        return

    with op.get_context().autocommit_block():
        op.execute(
            f"""
            CREATE INDEX CONCURRENTLY {ENGLISH_INDEX_NAME}
            ON document_chunks
            USING gin (to_tsvector('english', search_text))
            """
        )

    with op.get_context().autocommit_block():
        op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {SIMPLE_INDEX_NAME}")


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return

    with op.get_context().autocommit_block():
        op.execute(
            f"""
            CREATE INDEX CONCURRENTLY {SIMPLE_INDEX_NAME}
            ON document_chunks
            USING gin (to_tsvector('simple', search_text))
            """
        )

    with op.get_context().autocommit_block():
        op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {ENGLISH_INDEX_NAME}")
