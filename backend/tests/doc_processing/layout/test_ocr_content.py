from __future__ import annotations

import pytest

import doc_processing.layout.ocr_content as ocr_content_module
from doc_processing.layout.bbox_index import OcrBlocksPayload
from doc_processing.layout.ocr_content import CanonicalOcrContent
from tests.ocr_fixtures import canonical_ocr_block, canonical_ocr_payload


@pytest.mark.parametrize(
    "factory",
    [
        CanonicalOcrContent.from_admitted,
        CanonicalOcrContent.from_owned_admitted,
        CanonicalOcrContent.from_external,
    ],
    ids=("admitted", "owned_admitted", "external"),
)
def test_canonical_ocr_content_rejects_blank_markdown(factory) -> None:
    with pytest.raises(ValueError, match="OCR markdown output was empty"):
        factory(
            markdown=" \n\t",
            blocks=canonical_ocr_payload("Parsed OCR"),
        )


@pytest.mark.parametrize(
    "factory",
    [
        CanonicalOcrContent.from_admitted,
        CanonicalOcrContent.from_owned_admitted,
        CanonicalOcrContent.from_external,
    ],
    ids=("admitted", "owned_admitted", "external"),
)
def test_canonical_ocr_content_rejects_empty_outer_page_payload(factory) -> None:
    with pytest.raises(ValueError, match="at least one page"):
        factory(markdown="Parsed OCR", blocks=[])


@pytest.mark.parametrize(
    "factory",
    [
        CanonicalOcrContent.from_admitted,
        CanonicalOcrContent.from_owned_admitted,
        CanonicalOcrContent.from_external,
    ],
    ids=("admitted", "owned_admitted", "external"),
)
@pytest.mark.parametrize("blocks", [[[]], [[], []]])
def test_canonical_ocr_content_rejects_pages_without_retained_text(
    factory,
    blocks: OcrBlocksPayload,
) -> None:
    with pytest.raises(ValueError, match="retained text block"):
        factory(markdown="Parsed OCR", blocks=blocks)


def test_canonical_ocr_content_preserves_empty_pages_and_counts() -> None:
    content = CanonicalOcrContent.from_admitted(
        markdown="Parsed OCR",
        blocks=[[], [canonical_ocr_block("Parsed OCR")], []],
    )

    assert content.copy_blocks() == [[], [canonical_ocr_block("Parsed OCR")], []]
    assert content.page_count == 3
    assert content.block_count == 1


def test_admitted_content_copies_once_without_external_reparsing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original: OcrBlocksPayload = [[canonical_ocr_block("Stable OCR")], []]
    deepcopy_calls: list[object] = []
    real_deepcopy = ocr_content_module.deepcopy

    def counting_deepcopy(payload: object):
        deepcopy_calls.append(payload)
        return real_deepcopy(payload)

    def unexpected_external_parse(payload: object) -> OcrBlocksPayload:
        raise AssertionError(f"admitted blocks were reparsed: {payload!r}")

    monkeypatch.setattr(ocr_content_module, "deepcopy", counting_deepcopy)
    monkeypatch.setattr(
        ocr_content_module,
        "parse_external_ocr_blocks_payload",
        unexpected_external_parse,
    )

    content = CanonicalOcrContent.from_admitted(
        markdown="Stable OCR",
        blocks=original,
    )
    assert deepcopy_calls == [original]

    original[0][0]["content"] = "mutated input"
    original.append([canonical_ocr_block("injected")])
    serialized = content.copy_blocks()
    serialized[0][0]["content"] = "mutated output"
    serialized.clear()

    assert content.markdown == "Stable OCR"
    assert content.copy_blocks() == [[canonical_ocr_block("Stable OCR")], []]
    assert content.page_count == 2
    assert content.block_count == 1


def test_owned_admitted_content_transfers_without_deepcopy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owned: OcrBlocksPayload = [[canonical_ocr_block("Owned OCR")], []]

    def unexpected_deepcopy(payload: object):
        raise AssertionError(f"owned blocks were deep-copied: {payload!r}")

    monkeypatch.setattr(ocr_content_module, "deepcopy", unexpected_deepcopy)

    content = CanonicalOcrContent.from_owned_admitted(
        markdown="Owned OCR",
        blocks=owned,
    )

    assert content.borrow_blocks() is owned
    assert content.page_count == 2
    assert content.block_count == 1


def test_external_construction_parses_blocks_exactly_once_without_recopying(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[object] = []
    real_parse = ocr_content_module.parse_external_ocr_blocks_payload

    def counting_parse(payload: object) -> OcrBlocksPayload:
        calls.append(payload)
        return real_parse(payload)

    monkeypatch.setattr(
        ocr_content_module,
        "parse_external_ocr_blocks_payload",
        counting_parse,
    )
    blocks = canonical_ocr_payload("Hydrated OCR")

    deepcopy_calls: list[object] = []
    real_deepcopy = ocr_content_module.deepcopy

    def counting_deepcopy(payload: object):
        deepcopy_calls.append(payload)
        return real_deepcopy(payload)

    monkeypatch.setattr(ocr_content_module, "deepcopy", counting_deepcopy)

    content = CanonicalOcrContent.from_external(
        markdown="Hydrated OCR",
        blocks=blocks,
    )
    assert deepcopy_calls == []

    blocks[0][0]["content"] = "mutated external input"
    blocks[0][0]["bbox_2d"][0] = 999
    blocks.clear()
    copied = content.copy_blocks()
    copied[0][0]["content"] = "caller mutation"

    assert len(calls) == 1
    assert calls[0] is blocks
    assert len(deepcopy_calls) == 1
    assert content.copy_blocks() == canonical_ocr_payload("Hydrated OCR")


def test_trust_paths_calculate_identical_counts() -> None:
    blocks: OcrBlocksPayload = [
        [canonical_ocr_block("First"), canonical_ocr_block("Second", index=1)],
        [],
    ]

    admitted = CanonicalOcrContent.from_admitted(
        markdown="First\n\nSecond",
        blocks=blocks,
    )
    external = CanonicalOcrContent.from_external(
        markdown="First\n\nSecond",
        blocks=blocks,
    )

    assert (admitted.page_count, admitted.block_count) == (2, 2)
    assert (external.page_count, external.block_count) == (2, 2)
