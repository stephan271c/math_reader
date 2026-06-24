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
    return list(_SENTENCE_INDEX_LIST.validate_python(value))


def validate_optional_sentence_index_list(value: object) -> list[int] | None:
    if value is None:
        return None
    return validate_sentence_index_list(value)
