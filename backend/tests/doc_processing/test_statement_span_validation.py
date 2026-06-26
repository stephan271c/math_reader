import pytest

from doc_processing.statement_span_validation import (
    classify_statement_span_offsets,
    classify_statement_span_text,
)


def test_classify_statement_span_text_accepts_exact_match() -> None:
    statement = "Lemma 1. Every finite group has an identity."

    result = classify_statement_span_text(
        ocr_slice=statement,
        statement_text=statement,
    )

    assert result.kind == "exact"
    assert result.accepted is True
    assert result.char_similarity == 1.0
    assert result.token_precision == 1.0
    assert result.token_recall == 1.0


def test_classify_statement_span_text_accepts_compact_whitespace_match() -> None:
    result = classify_statement_span_text(
        ocr_slice="Lemma 1. Let x be fixed.\n\n$$\nx=1\n$$",
        statement_text="Lemma 1. Let x be fixed.\n$$\nx=1\n$$",
    )

    assert result.kind == "compact_whitespace"
    assert result.accepted is True


def test_classify_statement_span_text_accepts_guarded_fuzzy_match() -> None:
    result = classify_statement_span_text(
        ocr_slice=r"Lemma 2. Let \underline {{a}}^{\prime} be fixed.",
        statement_text=r"Lemma 2. Let \underline {{a}}^\prime be fixed.",
    )

    assert result.kind == "fuzzy"
    assert result.accepted is True
    assert result.char_similarity is not None
    assert result.char_similarity >= 0.95
    assert result.token_precision is not None
    assert result.token_precision >= 0.90
    assert result.token_recall is not None
    assert result.token_recall >= 0.90


def test_classify_statement_span_text_rejects_prefix_only_span_as_partial() -> None:
    prefix = "Definition 1.2."
    statement = f"{prefix} " + " ".join(f"term{idx}" for idx in range(80))

    result = classify_statement_span_text(
        ocr_slice=prefix,
        statement_text=statement,
    )

    assert result.kind == "partial"
    assert result.accepted is False
    assert result.len_ratio is not None
    assert result.len_ratio < 0.90


def test_classify_statement_span_text_rejects_materially_different_span() -> None:
    result = classify_statement_span_text(
        ocr_slice="Lemma 1. alpha beta gamma delta epsilon zeta eta theta.",
        statement_text="Lemma 1. alpha beta gamma kappa lambda sigma omega theta.",
    )

    assert result.kind == "mismatch"
    assert result.accepted is False
    assert result.char_similarity is not None
    assert result.token_precision is not None
    assert result.token_recall is not None


def test_classify_statement_span_offsets_accepts_valid_exact_slice() -> None:
    document_markdown = "Intro.\nLemma 1. Let x be fixed.\n\nFooter."
    statement_text = "Lemma 1. Let x be fixed."
    start = document_markdown.index("Lemma 1")
    end = start + len(statement_text)

    result = classify_statement_span_offsets(
        document_markdown=document_markdown,
        statement_text=statement_text,
        start=start,
        end=end,
    )

    assert result.kind == "exact"
    assert result.accepted is True
    assert result.span_length == len(statement_text)


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (None, 5),
        (5, 1),
        ("0", 5),
        (True, 5),
        (0, 500),
    ],
)
def test_classify_statement_span_offsets_rejects_invalid_offsets(
    start: object, end: object
) -> None:
    result = classify_statement_span_offsets(
        document_markdown="Lemma 1. Statement.",
        statement_text="Lemma 1. Statement.",
        start=start,
        end=end,
    )

    assert result.kind == "invalid_offsets"
    assert result.accepted is False
    assert result.span_length is None
    assert (
        result.reason == "invalid markdown offsets: "
        f"start={start!r}, end={end!r}, text_length={len('Lemma 1. Statement.')}"
    )
