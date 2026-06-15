from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, ClassVar

from doc_processing.layout.bbox_index import OcrBlocksPayload


@dataclass(frozen=True, slots=True)
class AlignmentSourceHashes(Mapping[str, str | None]):
    ocr_markdown_sha256: str | None
    ocr_blocks_sha256: str | None
    source_pdf_sha256: str | None

    _FIELDS: ClassVar[tuple[str, str, str]] = (
        "ocr_markdown_sha256",
        "ocr_blocks_sha256",
        "source_pdf_sha256",
    )

    def __getitem__(self, key: str) -> str | None:
        if key == "ocr_markdown_sha256":
            return self.ocr_markdown_sha256
        if key == "ocr_blocks_sha256":
            return self.ocr_blocks_sha256
        if key == "source_pdf_sha256":
            return self.source_pdf_sha256
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self._FIELDS)

    def __len__(self) -> int:
        return len(self._FIELDS)

    def as_dict(self) -> dict[str, str | None]:
        return {
            "ocr_markdown_sha256": self.ocr_markdown_sha256,
            "ocr_blocks_sha256": self.ocr_blocks_sha256,
            "source_pdf_sha256": self.source_pdf_sha256,
        }

    def require_ocr_currentness(self, *, context: str) -> None:
        if self.ocr_markdown_sha256 is None or self.ocr_blocks_sha256 is None:
            raise ValueError(f"{context} requires OCR source hashes")


SourceHashes = AlignmentSourceHashes


class _FrozenJsonDict(dict[str, Any]):
    def __readonly(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("AlignmentSourceSnapshot OCR blocks are immutable")

    __setitem__ = __readonly
    __delitem__ = __readonly
    __ior__ = __readonly
    clear = __readonly
    pop = __readonly
    popitem = __readonly
    setdefault = __readonly
    update = __readonly


class _FrozenJsonList(list[Any]):
    def __readonly(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("AlignmentSourceSnapshot OCR blocks are immutable")

    __setitem__ = __readonly
    __delitem__ = __readonly
    __iadd__ = __readonly
    __imul__ = __readonly
    append = __readonly
    clear = __readonly
    extend = __readonly
    insert = __readonly
    pop = __readonly
    remove = __readonly
    reverse = __readonly
    sort = __readonly


def _freeze_json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return _FrozenJsonDict(
            {key: _freeze_json_value(item) for key, item in value.items()}
        )
    if isinstance(value, list):
        return _FrozenJsonList(_freeze_json_value(item) for item in value)
    return value


def _freeze_ocr_blocks(ocr_blocks: OcrBlocksPayload) -> OcrBlocksPayload:
    return _freeze_json_value(ocr_blocks)


@dataclass(frozen=True, slots=True)
class AlignmentSourceSnapshot:
    markdown_text: str
    ocr_blocks: OcrBlocksPayload
    source_pdf: bytes | None
    source_hashes: AlignmentSourceHashes = field(init=False)

    def __post_init__(self) -> None:
        frozen_ocr_blocks = _freeze_ocr_blocks(self.ocr_blocks)
        object.__setattr__(self, "ocr_blocks", frozen_ocr_blocks)
        object.__setattr__(
            self,
            "source_hashes",
            build_alignment_source_hashes(
                markdown_text=self.markdown_text,
                ocr_blocks=frozen_ocr_blocks,
                source_pdf=self.source_pdf,
            ),
        )


def _sha256(data: bytes | str | None) -> str | None:
    if data is None:
        return None
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _canonical_json_sha256(payload: Any) -> str | None:
    if payload is None:
        return None
    return _sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")))


def build_alignment_source_hashes(
    *,
    markdown_text: str | None,
    ocr_blocks: OcrBlocksPayload | None,
    source_pdf: bytes | None,
) -> AlignmentSourceHashes:
    return AlignmentSourceHashes(
        ocr_markdown_sha256=_sha256(markdown_text),
        ocr_blocks_sha256=_canonical_json_sha256(ocr_blocks),
        source_pdf_sha256=_sha256(source_pdf),
    )
