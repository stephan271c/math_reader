"""Safe PostgreSQL prefix-query values for chat-message full-text search."""

from __future__ import annotations

from dataclasses import dataclass
import re

from doc_processing.retrieval.search_normalization import normalize_search_query

_NORMALIZED_TERM_RE = re.compile(r"[a-z0-9_]+")
_PREFIX_QUERY_RE = re.compile(r"[a-z0-9_]+:\*(?: \| [a-z0-9_]+:\*)*")


@dataclass(frozen=True, slots=True)
class ChatSearchPrefixQuery:
    """A validated, OR-connected PostgreSQL prefix ``tsquery`` input."""

    value: str

    def __post_init__(self) -> None:
        if _PREFIX_QUERY_RE.fullmatch(self.value) is None:
            raise ValueError("Chat prefix queries must contain validated terms only.")


def normalize_chat_search_terms(query: object) -> str:
    """Normalize raw chat input into optional terms with no query operators."""

    text = re.sub(
        r"(?<![A-Za-z0-9_])or(?![A-Za-z0-9_])",
        " ",
        str(query or ""),
        flags=re.I,
    )
    return normalize_search_query(text)


def compile_chat_search_prefix_query(
    normalized_query: str,
) -> ChatSearchPrefixQuery | None:
    """Compile normalized lexical terms without accepting ``tsquery`` syntax."""

    terms = normalized_query.split()
    if not terms:
        return None
    if any(_NORMALIZED_TERM_RE.fullmatch(term) is None for term in terms):
        raise ValueError("Chat search terms must use the normalized lexical alphabet.")
    return ChatSearchPrefixQuery(" | ".join(f"{term}:*" for term in terms))


__all__ = [
    "ChatSearchPrefixQuery",
    "compile_chat_search_prefix_query",
    "normalize_chat_search_terms",
]
