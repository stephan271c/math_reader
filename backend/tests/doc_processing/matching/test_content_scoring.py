from __future__ import annotations

import math

import pytest

from doc_processing.latex_utils.statements.normalization import analyze_statement_text
from doc_processing.matching import content as content_module
from doc_processing.matching.content import (
    ContentGateThresholds,
    ContentMatchScores,
    PreparedStatementContent,
    score_content,
)


def test_prepared_content_analyzes_once_and_composes_body_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def analyze_once(text: str):
        calls.append(text)
        return analyze_statement_text(text)

    monkeypatch.setattr(content_module, "analyze_statement_text", analyze_once)

    prepared = PreparedStatementContent.from_text(
        r"Theorem 2. Let \frac{x}{y} recur recur."
    )

    assert calls == [r"Theorem 2. Let \frac{x}{y} recur recur."]
    assert prepared.tokens == tuple(prepared.body.text.split())
    assert dict(prepared.token_counts) == {"let": 1, "x": 1, "y": 1, "recur": 2}
    assert prepared.text == prepared.body.text
    assert prepared.exact_key == prepared.body.exact_key
    assert prepared.lossy_commands == ("fraction",)
    assert prepared.unknown_commands == ()
    assert isinstance(hash(prepared), int)


def test_prepared_content_keeps_unknown_commands_nested_in_body() -> None:
    prepared = PreparedStatementContent.from_text(r"A \mysterycmd{x} statement")

    assert prepared.unknown_commands == ("mysterycmd",)
    assert prepared.exact_key is None


@pytest.mark.parametrize(
    ("tex", "unicode"),
    [
        (r"x \ge 0", "x ≥ 0"),
        (r"x \in A", "x ∈ A"),
        (r"x \to y", "x → y"),
        (r"x \leftarrow y", "x ← y"),
        (r"x \leftrightarrow y", "x ↔ y"),
    ],
)
def test_tex_and_unicode_operators_prepare_identically(
    tex: str,
    unicode: str,
) -> None:
    assert PreparedStatementContent.from_text(
        tex
    ) == PreparedStatementContent.from_text(unicode)


def test_repeated_tokens_contribute_only_up_to_multiset_counts() -> None:
    scores = score_content(
        PreparedStatementContent.from_text("alpha alpha alpha beta"),
        PreparedStatementContent.from_text("alpha alpha gamma"),
    )

    assert scores.overlap_count == 2
    assert scores.multiset_recall == 0.5
    assert scores.multiset_precision == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    ("source", "candidate", "expected"),
    [
        ("", "", ContentMatchScores(0, 0, 0, 0)),
        ("alpha", "", ContentMatchScores(0, 0, 0, 0)),
        ("alpha beta", "alpha beta", ContentMatchScores(2, 1, 1, 1)),
    ],
)
def test_content_score_edge_cases(
    source: str,
    candidate: str,
    expected: ContentMatchScores,
) -> None:
    assert (
        score_content(
            PreparedStatementContent.from_text(source),
            PreparedStatementContent.from_text(candidate),
        )
        == expected
    )


def test_content_score_preserves_order_and_partial_overlap_semantics() -> None:
    reordered = score_content(
        PreparedStatementContent.from_text("alpha beta gamma"),
        PreparedStatementContent.from_text("gamma beta alpha"),
    )
    partial = score_content(
        PreparedStatementContent.from_text("alpha beta gamma delta"),
        PreparedStatementContent.from_text("alpha beta noise"),
    )

    assert reordered.overlap_count == 3
    assert reordered.multiset_recall == 1
    assert reordered.multiset_precision == 1
    assert reordered.ordered_similarity < 1
    assert partial.overlap_count == 2
    assert partial.multiset_recall == 0.5
    assert partial.multiset_precision == pytest.approx(2 / 3)
    assert 0 < partial.ordered_similarity < 1


@pytest.mark.parametrize(
    "values",
    [
        (-1, 0.0, 0.0, 0.0),
        (True, 0.0, 0.0, 0.0),
        (0, -0.1, 0.0, 0.0),
        (0, 0.0, 1.1, 0.0),
        (0, 0.0, 0.0, math.inf),
    ],
)
def test_content_scores_reject_invalid_numbers(
    values: tuple[int, float, float, float],
) -> None:
    with pytest.raises(ValueError):
        ContentMatchScores(*values)


@pytest.mark.parametrize(
    "values",
    [
        (0, 0.0, 0.0, 0.0),
        (True, 0.0, 0.0, 0.0),
        (1, -0.1, 0.0, 0.0),
        (1, 0.0, 1.1, 0.0),
        (1, 0.0, 0.0, math.nan),
    ],
)
def test_content_gates_reject_invalid_numbers(
    values: tuple[int, float, float, float],
) -> None:
    with pytest.raises(ValueError):
        ContentGateThresholds(*values)


def test_content_gate_accepts_threshold_boundary() -> None:
    gate = ContentGateThresholds(2, 0.5, 0.6, 0.7)

    assert gate.accepts(ContentMatchScores(2, 0.5, 0.6, 0.7))
    assert not gate.accepts(ContentMatchScores(1, 1, 1, 1))
