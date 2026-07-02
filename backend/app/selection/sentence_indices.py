"""Strict validators for app-exposed sentence index lists.

Sentence indices identify zero-based resolved markdown sentence positions.
Optional payload fields may be null, but present lists do not coerce values.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import ConfigDict, Field, TypeAdapter

SentenceIndex = Annotated[int, Field(strict=True, ge=0)]
SentenceIndexList = list[SentenceIndex]

_SENTENCE_INDEX_LIST = TypeAdapter(
    SentenceIndexList,
    config=ConfigDict(strict=True),
)


def validate_sentence_index_list(value: object) -> list[int]:
    """Validate a required zero-based sentence-index list for app payloads."""

    return list(_SENTENCE_INDEX_LIST.validate_python(value))


def validate_optional_sentence_index_list(value: object) -> list[int] | None:
    """Validate a nullable sentence-index list from persisted app JSON."""

    if value is None:
        return None
    return validate_sentence_index_list(value)
