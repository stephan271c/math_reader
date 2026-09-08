"""Pipeline-local prepared views for statement and proof location.

The canonical Markdown buffer remains the only source text.  Projections and
token indexes retain zero-based, half-open coordinates into that buffer and are
owned by one disposable ``PreparedStatementSearchContext``.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Mapping
import unicodedata

from doc_processing.matching.evidence import TokenEvidenceMemo
from doc_processing.matching.normalization import (
    STATEMENT_OFFSET_PROFILE_ID,
    StatementOffsetTokens,
)


if TYPE_CHECKING:
    from .statement_offsets import StatementRecoveryAlignmentGroup

# Source identity/provenance, normalization profiles, query tokens, and absolute
# window bounds identify tier-independent alignment work within one operation.
StatementAlignmentGroupKey = tuple[str, int, str, str, str, tuple[str, ...], int, int]


LIGHT_EXACT_PROFILE_ID = "statement-light-exact-casefold-ws-v1"
PreparedStatementSearchScopeKey = tuple[str, int, int]


@dataclass(frozen=True, slots=True)
class StatementSearchSourceScope:
    """Stable, bounded raw source for deterministic statement location."""

    scope_id: str
    raw_text: str
    document_start: int
    document_end: int

    def __post_init__(self) -> None:
        if not isinstance(self.scope_id, str) or not self.scope_id:
            raise ValueError("statement search scope requires a stable identity")
        if not isinstance(self.raw_text, str):
            raise TypeError("statement search scope raw text must be a string")
        if any(
            not isinstance(value, int) or isinstance(value, bool)
            for value in (self.document_start, self.document_end)
        ):
            raise TypeError("statement search scope bounds must be integers")
        if self.document_start < 0 or self.document_end < self.document_start:
            raise ValueError(
                "statement search scope bounds must be ordered and non-negative"
            )
        if self.document_end - self.document_start != len(self.raw_text):
            raise ValueError(
                "statement search scope bounds must match its raw text length"
            )

    def source_span(
        self, document_span: tuple[int, int] | None
    ) -> tuple[int, int] | None:
        if document_span is None:
            return None
        start, end = document_span
        if self.document_start <= start <= end <= self.document_end:
            return start - self.document_start, end - self.document_start
        return None


def extraction_part_source_scope(
    *,
    part_name: str,
    source_chunk_id: str,
    raw_text: str,
    document_start: int,
    document_end: int,
    document_markdown: str,
) -> StatementSearchSourceScope:
    """Project provider-owned extraction context into location-only facts."""

    source_scope = StatementSearchSourceScope(
        scope_id=f"part:{part_name}:{source_chunk_id}",
        raw_text=raw_text,
        document_start=document_start,
        document_end=document_end,
    )
    if not isinstance(document_markdown, str):
        raise TypeError("statement search document must be a string")
    if source_scope.document_end > len(document_markdown):
        raise ValueError("statement search scope extends beyond the document")
    if (
        document_markdown[source_scope.document_start : source_scope.document_end]
        != source_scope.raw_text
    ):
        raise ValueError(
            "statement search scope text does not match its document bounds"
        )
    return source_scope


@dataclass(frozen=True, slots=True)
class LightExactProjection:
    """A case-folded, whitespace-compacted string with raw provenance."""

    text: str
    raw_starts: tuple[int, ...]
    raw_ends: tuple[int, ...]
    profile_id: str = LIGHT_EXACT_PROFILE_ID

    def __post_init__(self) -> None:
        if len(self.text) != len(self.raw_starts) or len(self.text) != len(
            self.raw_ends
        ):
            raise ValueError("projection text and raw-coordinate maps must align")

    def projected_bounds(self, raw_start: int, raw_end: int) -> tuple[int, int]:
        """Return the projected interval intersecting one bounded raw interval."""

        if raw_start < 0 or raw_start > raw_end:
            raise ValueError("raw projection bounds must be ordered and non-negative")
        start = bisect_right(self.raw_ends, raw_start)
        end = bisect_left(self.raw_starts, raw_end)
        return start, max(start, end)

    def raw_span(self, projected_start: int, projected_end: int) -> tuple[int, int]:
        if not 0 <= projected_start < projected_end <= len(self.text):
            raise ValueError("projected span must be non-empty and in range")
        return self.raw_starts[projected_start], self.raw_ends[projected_end - 1]


def _light_projection(text: str) -> LightExactProjection:
    projected: list[str] = []
    raw_starts: list[int] = []
    raw_ends: list[int] = []
    whitespace_start: int | None = None

    def flush_whitespace(raw_end: int) -> None:
        nonlocal whitespace_start
        if whitespace_start is None:
            return
        projected.append(" ")
        raw_starts.append(whitespace_start)
        raw_ends.append(raw_end)
        whitespace_start = None

    raw_index = 0
    while raw_index < len(text):
        raw_char = text[raw_index]
        if raw_char.isspace():
            if whitespace_start is None:
                whitespace_start = raw_index
            raw_index += 1
            continue
        flush_whitespace(raw_index)
        cluster_end = raw_index + 1
        while cluster_end < len(text) and unicodedata.combining(text[cluster_end]):
            cluster_end += 1
        normalized = text[raw_index:cluster_end].casefold()
        for char in normalized:
            projected.append(char)
            raw_starts.append(raw_index)
            raw_ends.append(cluster_end)
        raw_index = cluster_end
    flush_whitespace(len(text))
    return LightExactProjection(
        text="".join(projected),
        raw_starts=tuple(raw_starts),
        raw_ends=tuple(raw_ends),
    )


@dataclass(frozen=True, slots=True)
class PreparedStatementSearchQuery:
    """One statement/proof query prepared once for an explicit profile set."""

    raw_text: str
    light: LightExactProjection
    offset_tokens: StatementOffsetTokens
    token_values: tuple[str, ...]
    profile_id: str

    @property
    def light_text(self) -> str:
        return self.light.text


@dataclass(frozen=True, slots=True)
class PreparedStatementSearchScope:
    """Immutable query-many indexes over one document or extraction part."""

    scope_id: str
    raw_text: str
    document_start: int
    light: LightExactProjection
    offset_tokens: StatementOffsetTokens
    token_values: tuple[str, ...]
    postings: Mapping[str, tuple[int, ...]]
    token_starts: tuple[int, ...]
    token_ends: tuple[int, ...]
    profile_id: str

    @property
    def document_end(self) -> int:
        return self.document_start + len(self.raw_text)

    def projected_bounds(self, raw_start: int, raw_end: int) -> tuple[int, int]:
        start = max(0, min(raw_start, len(self.raw_text)))
        end = max(start, min(raw_end, len(self.raw_text)))
        return self.light.projected_bounds(start, end)

    def token_range(self, raw_start: int, raw_end: int) -> tuple[int, int]:
        """Return token indexes wholly contained by the bounded raw interval."""

        start = max(0, min(raw_start, len(self.raw_text)))
        end = max(start, min(raw_end, len(self.raw_text)))
        token_start = bisect_left(self.token_starts, start)
        token_end = bisect_right(self.token_ends, end)
        while token_start < token_end and self.token_starts[token_start] < start:
            token_start += 1
        while token_end > token_start and self.token_ends[token_end - 1] > end:
            token_end -= 1
        return token_start, token_end

    def token_values_in(self, raw_start: int, raw_end: int) -> tuple[str, ...]:
        start, end = self.token_range(raw_start, raw_end)
        return self.token_values[start:end]

    def raw_span_for_token_range(
        self, token_start: int, token_end: int
    ) -> tuple[int, int]:
        if not 0 <= token_start < token_end <= len(self.offset_tokens.tokens):
            raise ValueError("token range must be non-empty and in range")
        return self.token_starts[token_start], self.token_ends[token_end - 1]

    def posting_positions(
        self,
        value: str,
        *,
        start_token: int = 0,
        end_token: int | None = None,
    ) -> tuple[int, ...]:
        positions = self.postings.get(value, ())
        upper = len(self.token_values) if end_token is None else end_token
        first = bisect_left(positions, start_token)
        last = bisect_left(positions, upper)
        return positions[first:last]


class PreparedStatementSearchContext:
    """Request-local owner for prepared source scopes and query profiles."""

    def __init__(self) -> None:
        self._scopes: dict[tuple[str, int, str], PreparedStatementSearchScope] = {}
        self._queries: dict[tuple[str, str], PreparedStatementSearchQuery] = {}
        self.token_evidence = TokenEvidenceMemo()
        self.statement_alignment_groups: dict[
            StatementAlignmentGroupKey, StatementRecoveryAlignmentGroup | None
        ] = {}

    def prepare_scope(
        self,
        *,
        scope_id: str,
        raw_text: str,
        document_start: int,
    ) -> PreparedStatementSearchScope:
        key = (scope_id, document_start, raw_text)
        existing = self._scopes.get(key)
        if existing is not None:
            return existing
        offset_tokens = StatementOffsetTokens.from_text(raw_text)
        token_values = offset_tokens.values
        postings: dict[str, list[int]] = {}
        for index, value in enumerate(token_values):
            postings.setdefault(value, []).append(index)
        scope = PreparedStatementSearchScope(
            scope_id=scope_id,
            raw_text=raw_text,
            document_start=document_start,
            light=_light_projection(raw_text),
            offset_tokens=offset_tokens,
            token_values=token_values,
            postings=MappingProxyType(
                {value: tuple(indices) for value, indices in postings.items()}
            ),
            token_starts=tuple(token.raw_start for token in offset_tokens.tokens),
            token_ends=tuple(token.raw_end for token in offset_tokens.tokens),
            profile_id=(f"{LIGHT_EXACT_PROFILE_ID}+{STATEMENT_OFFSET_PROFILE_ID}"),
        )
        self._scopes[key] = scope
        return scope

    def prepare_query(self, text: str) -> PreparedStatementSearchQuery:
        profile_id = f"{LIGHT_EXACT_PROFILE_ID}+{STATEMENT_OFFSET_PROFILE_ID}"
        key = (profile_id, text)
        existing = self._queries.get(key)
        if existing is not None:
            return existing
        offset_tokens = StatementOffsetTokens.from_text(text)
        query = PreparedStatementSearchQuery(
            raw_text=text,
            light=_light_projection(text),
            offset_tokens=offset_tokens,
            token_values=offset_tokens.values,
            profile_id=profile_id,
        )
        self._queries[key] = query
        return query


def prepare_statement_search_scope(
    context: PreparedStatementSearchContext,
    *,
    document_markdown: str,
    source_scope: StatementSearchSourceScope | None,
) -> PreparedStatementSearchScope:
    """Prepare the canonical document or bounded-part location scope."""

    if source_scope is None:
        return context.prepare_scope(
            scope_id="document",
            raw_text=document_markdown,
            document_start=0,
        )
    return context.prepare_scope(
        scope_id=source_scope.scope_id,
        raw_text=source_scope.raw_text,
        document_start=source_scope.document_start,
    )


def prepared_scope_key(
    scope: PreparedStatementSearchScope,
) -> PreparedStatementSearchScopeKey:
    return scope.scope_id, scope.document_start, scope.document_end


__all__ = [
    "LIGHT_EXACT_PROFILE_ID",
    "LightExactProjection",
    "PreparedStatementSearchContext",
    "PreparedStatementSearchQuery",
    "PreparedStatementSearchScope",
    "PreparedStatementSearchScopeKey",
    "StatementSearchSourceScope",
    "extraction_part_source_scope",
    "prepare_statement_search_scope",
    "prepared_scope_key",
]
