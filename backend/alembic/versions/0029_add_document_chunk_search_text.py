"""add document chunk search text

Revision ID: 0029_add_document_chunk_search_text
Revises: 0028_add_document_processing_progress
Create Date: 2026-05-26 00:00:00.000000
"""

from __future__ import annotations

import re
import unicodedata

from alembic import op
import sqlalchemy as sa

revision = "0029_add_document_chunk_search_text"
down_revision = "0028_add_document_processing_progress"
branch_labels = None
depends_on = None

OLD_INDEX_NAME = "ix_document_chunks_text_search_gin"
NEW_INDEX_NAME = "ix_document_chunks_search_text_gin"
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
        "\u00d7": " x ",
        "\u00f7": " / ",
        "\u2264": " le ",
        "\u2265": " ge ",
        "\u2260": " ne ",
        "\u221e": " infty ",
        "\u2211": " sum ",
        "\u220f": " prod ",
        "\u222b": " int ",
        "\u221a": " sqrt ",
        "\u2248": " approx ",
        "\u221d": " prop ",
        "\u2192": " to ",
        "\u2190": " from ",
        "\u2194": " iff ",
        "\u21d2": " implies ",
        "\u21d4": " iff ",
        "\u2208": " in ",
        "\u2209": " notin ",
        "\u2282": " subset ",
        "\u2286": " subseteq ",
        "\u2283": " supset ",
        "\u2287": " supseteq ",
        "\u2229": " cap ",
        "\u222a": " cup ",
        "\u2200": " forall ",
        "\u2203": " exists ",
        "\u2205": " emptyset ",
        "\u2115": " n natural naturals natural_numbers ",
        "\u211a": " q rational rationals rational_numbers ",
        "\u211d": " r real reals real_numbers ",
        "\u2124": " z integer integers integer_numbers ",
        "\u2102": " c complex complexes complex_numbers ",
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
    "neq": "ne",
    "ne": "ne",
    "le": "le",
    "ge": "ge",
    "lt": "lt",
    "gt": "gt",
    "in": "in",
    "notin": "notin",
    "subset": "subset",
    "subseteq": "subseteq",
    "supset": "supset",
    "supseteq": "supseteq",
    "cup": "cup",
    "cap": "cap",
    "forall": "forall",
    "exists": "exists",
    "emptyset": "emptyset",
    "sum": "sum",
    "prod": "prod",
    "int": "int",
    "sqrt": "sqrt",
    "approx": "approx",
    "times": "x",
    "cdot": "dot",
    "pm": "plusminus",
    "to": "to",
    "mapsto": "to",
    "rightarrow": "to",
    "longrightarrow": "to",
    "leftarrow": "from",
    "longleftarrow": "from",
    "leftrightarrow": "iff",
    "longleftrightarrow": "iff",
    "Rightarrow": "implies",
    "Longrightarrow": "implies",
    "Leftarrow": "impliedby",
    "Longleftarrow": "impliedby",
    "Leftrightarrow": "iff",
    "Longleftrightarrow": "iff",
    "implies": "implies",
    "iff": "iff",
    "land": "and",
    "lor": "or",
    "neg": "not",
}

_MATHBB_EXPANSIONS = {
    "n": "n natural naturals natural_numbers",
    "q": "q rational rationals rational_numbers",
    "r": "r real reals real_numbers",
    "z": "z integer integers integer_numbers",
    "c": "c complex complexes complex_numbers",
}

_SET_CANONICAL_REPLACEMENTS = [
    (re.compile(r"\bnatural(?:\s+numbers?|\s+number|_numbers?|s)\b"), "natural"),
    (re.compile(r"\brational(?:\s+numbers?|\s+number|_numbers?|s)\b"), "rational"),
    (re.compile(r"\breal(?:\s+numbers?|\s+number|_numbers?|s)\b"), "real"),
    (re.compile(r"\binteger(?:\s+numbers?|\s+number|_numbers?|s)\b"), "integer"),
    (re.compile(r"\bcomplex(?:\s+numbers?|\s+number|_numbers?|es)\b"), "complex"),
]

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
    normalized = _strip_latex_comments(normalized)
    normalized = _MARKDOWN_IMAGE_RE.sub(r" \1 ", normalized)
    normalized = _MARKDOWN_LINK_RE.sub(r" \1 ", normalized)
    normalized = _REFERENCE_COMMAND_RE.sub(_replace_reference_command, normalized)
    normalized = _MATHBB_RE.sub(_replace_mathbb, normalized)
    normalized = _normalize_literal_operators(normalized)
    normalized = _strip_latex_delimiters(normalized)
    normalized = _unwrap_format_commands(normalized)
    normalized = _GENERIC_COMMAND_RE.sub(_replace_latex_command, normalized)
    normalized = re.sub(r"\\[,;:!]", " ", normalized)
    normalized = re.sub(r"\\.", " ", normalized)
    normalized = normalized.replace("\r", "\n").replace("-\n", "")
    normalized = normalized.replace("\n", " ").lower()
    normalized = _SPACED_LETTERS_RE.sub(
        lambda match: match.group(0).replace(" ", ""),
        normalized,
    )
    normalized = re.sub(r"[^a-z0-9_]+", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return _canonicalize_set_terms(normalized)


def _strip_latex_comments(text: str) -> str:
    return "\n".join(_LATEX_COMMENT_RE.sub(" ", line) for line in text.splitlines())


def _unwrap_format_commands(text: str) -> str:
    prev = None
    while prev != text:
        prev = text
        text = _FORMAT_COMMAND_RE.sub(r" \1 ", text)
    return text


def _canonicalize_set_terms(text: str) -> str:
    normalized = text
    for pattern, replacement in _SET_CANONICAL_REPLACEMENTS:
        normalized = pattern.sub(replacement, normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def _replace_reference_command(match: re.Match[str]) -> str:
    command = match.group("cmd").lower()
    if command.startswith("cite"):
        command = "cite"
    args = _argument_tokens(match.group("arg"))
    return f" {command} {args} "


def _argument_tokens(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value)
    normalized = normalized.translate(_RENDERED_CHAR_TRANSLATIONS)
    normalized = re.sub(r"[^A-Za-z0-9_]+", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip().lower()


def _replace_mathbb(match: re.Match[str]) -> str:
    value = match.group(1).lower()
    return f" {_MATHBB_EXPANSIONS.get(value, value)} "


def _replace_latex_command(match: re.Match[str]) -> str:
    command = match.group(1)
    token = _COMMAND_TOKEN_MAP.get(command) or _COMMAND_TOKEN_MAP.get(command.lower())
    return f" {token} " if token else " "


def _normalize_literal_operators(text: str) -> str:
    return (
        text.replace("<=>", " iff ")
        .replace("<->", " iff ")
        .replace("=>", " implies ")
        .replace("->", " to ")
        .replace(">=", " ge ")
        .replace("<=", " le ")
        .replace("=<", " le ")
        .replace("!=", " ne ")
    )


def _strip_latex_delimiters(text: str) -> str:
    for old, new in [
        ("$$", " "),
        ("$", " "),
        ("\\(", " "),
        ("\\)", " "),
        ("\\[", " "),
        ("\\]", " "),
        ("\\left", " "),
        ("\\right", " "),
    ]:
        text = text.replace(old, new)
    return _BEGIN_END_RE.sub(" ", text)


def _backfill_search_text() -> None:
    bind = op.get_bind()
    chunks = sa.table(
        "document_chunks",
        sa.column("id", sa.Uuid()),
        sa.column("text", sa.Text()),
        sa.column("search_text", sa.Text()),
    )

    while True:
        rows = bind.execute(
            sa.select(chunks.c.id, chunks.c.text)
            .where(chunks.c.search_text.is_(None))
            .limit(BACKFILL_BATCH_SIZE)
        ).all()
        if not rows:
            return

        for chunk_id, text_value in rows:
            bind.execute(
                chunks.update()
                .where(chunks.c.id == chunk_id)
                .values(search_text=_normalize_search_text(text_value))
            )


def upgrade() -> None:
    bind = op.get_bind()

    with op.batch_alter_table("document_chunks") as batch_op:
        batch_op.add_column(sa.Column("search_text", sa.Text(), nullable=True))

    _backfill_search_text()

    with op.batch_alter_table("document_chunks") as batch_op:
        batch_op.alter_column("search_text", nullable=False)

    if bind.dialect.name != "postgresql":
        return

    with op.get_context().autocommit_block():
        op.execute(
            f"""
            CREATE INDEX CONCURRENTLY {NEW_INDEX_NAME}
            ON document_chunks
            USING gin (to_tsvector('simple', search_text))
            """
        )

    with op.get_context().autocommit_block():
        op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {OLD_INDEX_NAME}")


def downgrade() -> None:
    bind = op.get_bind()

    if bind.dialect.name == "postgresql":
        with op.get_context().autocommit_block():
            op.execute(
                f"""
                CREATE INDEX CONCURRENTLY {OLD_INDEX_NAME}
                ON document_chunks
                USING gin (to_tsvector('simple', text))
                """
            )

        with op.get_context().autocommit_block():
            op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {NEW_INDEX_NAME}")

    with op.batch_alter_table("document_chunks") as batch_op:
        batch_op.drop_column("search_text")
