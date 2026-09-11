from __future__ import annotations

import pytest

import doc_processing.layout.artifacts.ocr_content as ocr_content_module
from doc_processing.layout.artifacts.ocr_blocks import OcrBlocksPayload
from doc_processing.layout.artifacts.ocr_content import CanonicalOcrContent
from tests.ocr_fixtures import canonical_ocr_block, canonical_ocr_payload


def test_canonical_ocr_content_rejects_blank_markdown() -> None:
    with pytest.raises(ValueError, match="OCR markdown output was empty"):
        CanonicalOcrContent(
            markdown=" \n\t",
            blocks=canonical_ocr_payload("Parsed OCR"),
        )


@pytest.mark.parametrize("blocks", [[], [[]], [[], []]])
def test_canonical_ocr_content_preserves_text_without_geometry(
    blocks: OcrBlocksPayload,
) -> None:
    content = CanonicalOcrContent(markdown="Parsed OCR", blocks=blocks)
    restored = CanonicalOcrContent.from_persisted(
        markdown=content.markdown, blocks=content.copy_blocks()
    )
    assert restored.markdown == "Parsed OCR"
    assert restored.block_count == 0
    assert restored.page_count == len(blocks)


def test_canonical_ocr_content_preserves_empty_pages_and_counts() -> None:
    content = CanonicalOcrContent(
        markdown="Parsed OCR",
        blocks=[[], [canonical_ocr_block("Parsed OCR")], []],
    )

    assert content.copy_blocks() == [[], [canonical_ocr_block("Parsed OCR")], []]
    assert content.page_count == 3
    assert content.block_count == 1


def test_canonical_content_isolated_from_caller_mutation() -> None:
    caller_blocks: OcrBlocksPayload = [[canonical_ocr_block("Stable OCR")], []]
    content = CanonicalOcrContent(
        markdown="Stable OCR",
        blocks=caller_blocks,
    )

    caller_blocks[0][0]["content"] = "mutated input"
    caller_blocks.append([canonical_ocr_block("injected")])

    assert content.copy_blocks() == [[canonical_ocr_block("Stable OCR")], []]
    assert content.page_count == 2
    assert content.block_count == 1


def test_owned_content_transfers_without_deepcopy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owned: OcrBlocksPayload = [[canonical_ocr_block("Owned OCR")], []]

    def unexpected_deepcopy(payload: object):
        raise AssertionError(f"owned blocks were deep-copied: {payload!r}")

    monkeypatch.setattr(ocr_content_module, "deepcopy", unexpected_deepcopy)

    content = CanonicalOcrContent.from_owned(
        markdown="Owned OCR",
        blocks=owned,
    )

    assert content.borrow_blocks() is owned
    assert content.page_count == 2
    assert content.block_count == 1


def test_copy_blocks_returns_an_isolated_mutable_copy() -> None:
    content = CanonicalOcrContent(
        markdown="Stable OCR",
        blocks=[[canonical_ocr_block("Stable OCR")], []],
    )

    copied = content.copy_blocks()
    copied[0][0]["content"] = "mutated output"
    copied.clear()

    assert content.copy_blocks() == [[canonical_ocr_block("Stable OCR")], []]
    assert content.page_count == 2
    assert content.block_count == 1
