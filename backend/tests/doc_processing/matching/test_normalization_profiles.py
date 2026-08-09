from __future__ import annotations

import random

import pytest

import doc_processing.matching.evidence as evidence_module
from doc_processing.latex_utils.references.normalization import (
    VisibleStatementNameKey,
    normalize_source_label_key,
)
from doc_processing.latex_utils.statements.normalization import analyze_statement_text
from doc_processing.matching.evidence import (
    TokenEditCounts,
    TokenEvidence,
    TokenEvidenceMemo,
    _ordered_match_and_edit_counts,
    collect_token_evidence,
)
from doc_processing.matching.normalization import (
    RenderedAlignmentTokens,
    StatementOffsetTokens,
)
from tests.dp_reference_fixtures import (
    ordered_match_and_edit_counts_python_reference,
)


@pytest.mark.parametrize(
    ("latex", "rendered"),
    [
        (r"\alpha \le \beta", "α ≤ β"),
        (r"x \rightarrow y", "x → y"),
        (r"A \subseteq B \cap C", "A ⊆ B ∩ C"),
        ("‘quoted’ — value", "'quoted' - value"),
        ("soft\u00adhyphen", "softhyphen"),
        ("inter-\nnal", "internal"),
    ],
)
def test_rendered_alignment_profile_normalizes_paired_surfaces_symmetrically(
    latex: str,
    rendered: str,
) -> None:
    assert RenderedAlignmentTokens.from_text(latex).values == (
        RenderedAlignmentTokens.from_text(rendered).values
    )


def test_statement_offset_profile_retains_visible_discriminators() -> None:
    first = StatementOffsetTokens.from_text("Theorem 4.5 [2]: x²")
    second = StatementOffsetTokens.from_text("Theorem 4.6 [3]: x₂")

    assert first.values == ("theorem", "4", "5", "2", "x", "sup", "2")
    assert second.values == ("theorem", "4", "6", "3", "x", "sub", "2")
    assert first.values != second.values


def test_profile_tokens_reconstruct_valid_raw_half_open_spans() -> None:
    raw = "Before inter-\nnal x² after"
    profile = StatementOffsetTokens.from_text(raw)

    assert profile.values == ("before", "internal", "x", "sup", "2", "after")
    for token in profile.tokens:
        assert 0 <= token.raw_start < token.raw_end <= len(raw)
    internal = profile.tokens[1]
    assert raw[internal.raw_start : internal.raw_end] == "inter-\nnal"
    raw_start = profile.tokens[1].raw_start
    raw_end = profile.tokens[4].raw_end
    assert raw[raw_start:raw_end] == "inter-\nnal x²"


@pytest.mark.parametrize(
    "raw",
    [
        "inter-\nnal α ≤ 2",
        r"x \in A and y \Rightarrow z",
        "Theorem 4.5 [2] x² x₂",
    ],
)
def test_full_string_and_span_token_normalization_agree(raw: str) -> None:
    rendered = RenderedAlignmentTokens.from_text(raw)
    offsets = StatementOffsetTokens.from_text(raw)

    assert rendered.normalized_text == " ".join(rendered.values)
    assert offsets.normalized_text == " ".join(offsets.values)


@pytest.mark.parametrize(
    "profile_type",
    [RenderedAlignmentTokens, StatementOffsetTokens],
)
def test_profile_normalization_is_idempotent(
    profile_type: type[RenderedAlignmentTokens] | type[StatementOffsetTokens],
) -> None:
    first = profile_type.from_text(r"Theorem 4.5: x² \le y₂").normalized_text
    assert profile_type.from_text(first).normalized_text == first


@pytest.mark.parametrize(
    ("raw", "rendered_values", "offset_values", "warnings"),
    [
        (
            "Alpha alpha, beta.",
            ("alpha", "alpha", "beta"),
            ("alpha", "alpha", "beta"),
            (),
        ),
        (
            r"x^2 \le y_2",
            ("x", "sup", "2", "le", "y", "sub", "2"),
            ("x", "sup", "2", "le", "y", "sub", "2"),
            (),
        ),
        (
            r"Theorem 4.5 [2] \eqref{eq:key}",
            ("theorem", "4", "5"),
            ("theorem", "4", "5", "2", "eq", "key"),
            (),
        ),
        (
            r"\frac{n}{k} \mystery{x}",
            ("n", "k", "x"),
            ("fraction", "n", "k", "x"),
            ("lossy_structure:fraction", "unknown_command:mystery"),
        ),
        ("", (), (), ()),
    ],
)
def test_profiles_preserve_profile_specific_behavior(
    raw: str,
    rendered_values: tuple[str, ...],
    offset_values: tuple[str, ...],
    warnings: tuple[str, ...],
) -> None:
    rendered = RenderedAlignmentTokens.from_text(raw)
    offsets = StatementOffsetTokens.from_text(raw)

    assert rendered.raw_text == offsets.raw_text == raw
    assert rendered.values == rendered_values
    assert offsets.values == offset_values
    assert rendered.warnings == offsets.warnings == warnings


def test_reference_normalization_shares_only_one_argument_scanner_commands() -> None:
    one_argument = r"See \cpageref{Secret:Page} and \nameref{Secret:Name}."
    reference_range = r"See \crefrange{first}{last}."

    assert RenderedAlignmentTokens.from_text(one_argument).values == ("see", "and")
    assert StatementOffsetTokens.from_text(one_argument).values == (
        "see",
        "secret",
        "page",
        "and",
        "secret",
        "name",
    )
    range_tokens = RenderedAlignmentTokens.from_text(reference_range)
    assert range_tokens.values == ("see", "first", "last")
    assert range_tokens.warnings == ("unknown_command:crefrange",)


@pytest.mark.parametrize("value", [None, False, 0, [1], {"alpha": "beta"}])
@pytest.mark.parametrize(
    "profile_type",
    [RenderedAlignmentTokens, StatementOffsetTokens],
)
def test_profiles_do_not_coerce_non_string_values_to_text(
    profile_type: type[RenderedAlignmentTokens] | type[StatementOffsetTokens],
    value: object,
) -> None:
    with pytest.raises((AttributeError, KeyError, TypeError)):
        profile_type.from_text(value)  # type: ignore[arg-type]


def test_multiset_and_order_evidence_preserve_repeated_tokens() -> None:
    repeated = collect_token_evidence(
        ("alpha", "alpha", "beta"),
        ("alpha", "beta", "alpha"),
    )
    missing_repeat = collect_token_evidence(
        ("alpha", "alpha", "beta"),
        ("alpha", "beta"),
    )

    assert repeated.multiset_overlap_count == 3
    assert repeated.ordered_match_count == 2
    assert repeated.source_recall == repeated.candidate_precision == 1.0
    assert missing_repeat.multiset_overlap_count == 2
    assert missing_repeat.source_recall == pytest.approx(2 / 3)
    assert missing_repeat.candidate_precision == 1.0


def test_collect_token_evidence_handles_empty_sequences() -> None:
    evidence = collect_token_evidence((), ())

    assert evidence.source_token_count == evidence.candidate_token_count == 0
    assert evidence.multiset_overlap_count == evidence.ordered_match_count == 0
    assert evidence.source_recall == evidence.candidate_precision == 1.0
    assert (
        evidence.edits.insertions,
        evidence.edits.deletions,
        evidence.edits.substitutions,
    ) == (0, 0, 0)


@pytest.mark.parametrize(
    "tokens",
    [(), ("alpha",), ("alpha", "beta", "alpha")],
)
def test_exact_token_evidence_matches_general_semantics_without_dp(
    tokens: tuple[str, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    general_ordered, general_edits = _ordered_match_and_edit_counts(tokens, tokens)

    def unexpected_dp(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("exact equality must not enter quadratic evidence DP")

    monkeypatch.setattr(
        evidence_module,
        "_ordered_match_and_edit_counts",
        unexpected_dp,
    )

    evidence = collect_token_evidence(tokens, tokens)

    expected = TokenEvidence(
        source_token_count=len(tokens),
        candidate_token_count=len(tokens),
        multiset_overlap_count=len(tokens),
        ordered_match_count=len(tokens),
        edits=TokenEditCounts(0, 0, 0),
    )
    assert evidence == expected
    assert (general_ordered, general_edits) == (
        expected.ordered_match_count,
        expected.edits,
    )
    assert evidence.source_recall == evidence.candidate_precision == 1.0


def test_long_repeated_exact_token_evidence_bypasses_quadratic_dp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proof_tokens = ("proof", "repeated", "step") * 2_000

    def unexpected_dp(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("long exact proof must not enter quadratic evidence DP")

    monkeypatch.setattr(
        evidence_module,
        "_ordered_match_and_edit_counts",
        unexpected_dp,
    )

    evidence = collect_token_evidence(proof_tokens, proof_tokens)

    token_count = len(proof_tokens)
    assert evidence == TokenEvidence(
        source_token_count=token_count,
        candidate_token_count=token_count,
        multiset_overlap_count=token_count,
        ordered_match_count=token_count,
        edits=TokenEditCounts(0, 0, 0),
    )
    assert evidence.source_recall == evidence.candidate_precision == 1.0


def test_numba_token_evidence_matches_tie_stable_python_parity() -> None:
    random_source = random.Random(20260805)

    for _case_index in range(2_000):
        source = tuple(
            random_source.choice("abcd")
            for _index in range(random_source.randint(0, 20))
        )
        candidate = tuple(
            random_source.choice("abcd")
            for _index in range(random_source.randint(0, 28))
        )

        assert _ordered_match_and_edit_counts(
            source,
            candidate,
        ) == ordered_match_and_edit_counts_python_reference(source, candidate)


def test_token_evidence_is_invariant_under_bijective_token_renaming() -> None:
    source = ("alpha", "beta", "alpha", "gamma")
    candidate = ("noise", "alpha", "gamma", "beta")
    vocabulary = sorted(set(source) | set(candidate))
    renamed = {token: f"token-{index}" for index, token in enumerate(vocabulary)}

    original = collect_token_evidence(source, candidate)
    transformed = collect_token_evidence(
        tuple(renamed[token] for token in source),
        tuple(renamed[token] for token in candidate),
    )

    assert transformed == original


def test_token_evidence_memo_reuses_equal_prepared_sequence_pairs() -> None:
    memo = TokenEvidenceMemo()
    source = ("alpha", "beta", "gamma")
    candidate = ("alpha", "extra", "gamma")

    first = memo.collect(source, candidate)
    second = memo.collect(tuple(list(source)), tuple(list(candidate)))

    assert second == first
    assert memo.computations == 1
    assert memo.cache_hits == 1


@pytest.mark.parametrize(
    (
        "source",
        "candidate",
        "expected_overlap",
        "expected_ordered",
        "expected_edits",
        "expected_recall",
        "expected_precision",
    ),
    [
        (
            ("alpha", "beta"),
            ("alpha", "extra", "beta"),
            2,
            2,
            (1, 0, 0),
            1.0,
            2 / 3,
        ),
        (
            ("alpha", "extra", "beta"),
            ("alpha", "beta"),
            2,
            2,
            (0, 1, 0),
            2 / 3,
            1.0,
        ),
        (
            ("alpha", "beta"),
            ("alpha", "gamma"),
            1,
            1,
            (0, 0, 1),
            1 / 2,
            1 / 2,
        ),
    ],
)
def test_collect_token_evidence_derives_unequal_sequence_facts(
    source: tuple[str, ...],
    candidate: tuple[str, ...],
    expected_overlap: int,
    expected_ordered: int,
    expected_edits: tuple[int, int, int],
    expected_recall: float,
    expected_precision: float,
) -> None:
    evidence = collect_token_evidence(source, candidate)

    assert evidence.multiset_overlap_count == expected_overlap
    assert evidence.ordered_match_count == expected_ordered
    assert (
        evidence.edits.insertions,
        evidence.edits.deletions,
        evidence.edits.substitutions,
    ) == expected_edits
    assert evidence.source_recall == pytest.approx(expected_recall)
    assert evidence.candidate_precision == pytest.approx(expected_precision)


def test_math_structure_is_separated_or_reported_as_lossy() -> None:
    assert StatementOffsetTokens.from_text("x+y").values != (
        StatementOffsetTokens.from_text("x-y").values
    )
    assert StatementOffsetTokens.from_text("x^2").values != (
        StatementOffsetTokens.from_text("x_2").values
    )

    fraction = RenderedAlignmentTokens.from_text(r"\frac{n}{k}")
    binomial = RenderedAlignmentTokens.from_text(r"\binom{n}{k}")
    assert fraction.values == binomial.values == ("n", "k")
    assert fraction.warnings == ("lossy_structure:fraction",)
    assert binomial.warnings == ("lossy_structure:binomial",)


def test_body_visible_name_and_source_label_profiles_have_distinct_contracts() -> None:
    body = analyze_statement_text(r"Theorem 4.5. \frac{n}{k}")
    visible = VisibleStatementNameKey.from_parts("Thm.", "4.5(a).")
    source_label = " Thm:Exact(a) "

    assert body.text == "n k"
    assert body.lossy_commands == ("fraction",)
    assert visible.canonical_type == "theorem"
    assert [(item.kind, item.value) for item in visible.locators] == [
        ("exact", "4.5(a)."),
        ("terminal_punctuation", "4.5(a)"),
        ("parent_subitem", "4.5"),
    ]
    assert normalize_source_label_key(source_label) == source_label
