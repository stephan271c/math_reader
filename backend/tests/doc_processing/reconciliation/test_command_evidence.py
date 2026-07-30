from __future__ import annotations

import pytest

from doc_processing.matching.content import PreparedStatementContent
from doc_processing.matching.command_evidence import (
    classify_command_evidence,
    has_conflicting_command_evidence,
)


def _prepared(text: str) -> PreparedStatementContent:
    return PreparedStatementContent.from_text(text)


def test_exact_and_one_sided_command_evidence_are_explicit_categories() -> None:
    exact = classify_command_evidence(
        _prepared(r"For $x \in A$ the claim holds."),
        _prepared(r"For $x \in A$ the claim holds."),
    )
    one_sided = classify_command_evidence(
        _prepared(r"The value is $\frac{n}{k}$ in every case."),
        _prepared("The value is n k in every case."),
    )

    assert exact.category == "exact_semantic_agreement"
    assert exact.resolved is True
    assert exact.conflicting is False
    assert one_sided.category == "one_sided_command_loss"
    assert one_sided.source_signature is not None
    assert one_sided.source_signature.lossy_commands == ("fraction",)
    assert one_sided.candidate_signature is not None
    assert one_sided.candidate_signature.empty is True
    assert one_sided.resolved is True


def test_audited_baseline_dots_alias_is_diagnostic_not_authoritative_equality() -> None:
    dots = _prepared(r"Let $x_1,\dots,x_n$ be distinct points.")
    ldots = _prepared(r"Let $x_1,\ldots,x_n$ be distinct points.")

    evidence = classify_command_evidence(dots, ldots)

    assert evidence.category == "audited_representational_alias"
    assert evidence.reason == "audited_baseline_dots_alias"
    assert evidence.source_signature is not None
    assert evidence.source_signature.unknown_commands == ("dots",)
    assert evidence.candidate_signature is not None
    assert evidence.candidate_signature.unknown_commands == ("ldots",)
    # Authoritative identity retains its pre-existing command-conflict behavior.
    assert has_conflicting_command_evidence(dots, ldots) is True


@pytest.mark.parametrize("other", ["cdots", "vdots", "ddots"])
def test_dots_alias_does_not_equate_other_ellipsis_geometry(other: str) -> None:
    evidence = classify_command_evidence(
        _prepared(r"Let $x_1,\dots,x_n$ be distinct points."),
        _prepared(rf"Let $x_1,\{other},x_n$ be distinct points."),
    )

    assert evidence.category == "unresolved_unknown_command_difference"
    assert evidence.conflicting is True


def test_dots_alias_cannot_hide_a_structural_command_conflict() -> None:
    evidence = classify_command_evidence(
        _prepared(r"Use $\dots$ and $\frac{n}{k}$ in the construction."),
        _prepared(r"Use $\ldots$ and $\binom{n}{k}$ in the construction."),
    )

    assert evidence.category == "structural_lossy_command_conflict"
    assert evidence.conflicting is True


def test_unknown_disjoint_macros_remain_unresolved() -> None:
    foo = _prepared(r"For $x \Foo y$ the claim holds.")
    bar = _prepared(r"For $x \Bar y$ the claim holds.")

    evidence = classify_command_evidence(foo, bar)

    assert evidence.category == "unresolved_unknown_command_difference"
    assert evidence.reason == "unknown_command_signatures_disagree"
    assert evidence.conflicting is True
    assert has_conflicting_command_evidence(foo, bar) is True


def test_fraction_and_binomial_remain_a_structural_lossy_conflict() -> None:
    fraction = _prepared(r"The coefficient is $\frac{n}{k}$.")
    binomial = _prepared(r"The coefficient is $\binom{n}{k}$.")

    evidence = classify_command_evidence(fraction, binomial)

    assert evidence.category == "structural_lossy_command_conflict"
    assert evidence.source_signature is not None
    assert evidence.source_signature.lossy_commands == ("fraction",)
    assert evidence.candidate_signature is not None
    assert evidence.candidate_signature.lossy_commands == ("binomial",)
    assert has_conflicting_command_evidence(fraction, binomial) is True


@pytest.mark.parametrize(
    ("source", "candidate"),
    [
        (r"$x \boxplus y$ is defined.", r"$x \boxtimes y$ is defined."),
        (r"$\Box_x P$ holds.", r"$\square_x P$ holds."),
        (r"$x \rightarrow y$ is allowed.", r"$x \nrightarrow y$ is allowed."),
        (r"$x \in A$ is required.", r"$x \notin A$ is required."),
        (r"$x \subset A$ is required.", r"$x \supset A$ is required."),
    ],
)
def test_identity_bearing_operator_differences_have_a_semantic_conflict_category(
    source: str,
    candidate: str,
) -> None:
    evidence = classify_command_evidence(_prepared(source), _prepared(candidate))

    assert evidence.category == "explicit_semantic_operator_conflict"
    assert evidence.reason == "identity_bearing_mathematical_operators_disagree"
    assert evidence.conflicting is True


@pytest.mark.parametrize(
    ("source", "candidate"),
    [
        (r"$x \in A$ and an additional omitted suffix", r"$x \notin A$"),
        (
            r"A missing prefix says $x \rightarrow y$ and a suffix follows",
            r"$x \nrightarrow y$",
        ),
        (
            r"Start with $x \subset A$, omit this middle clause, then conclude",
            r"Start with $x \supset A$, then conclude",
        ),
        (r"$x \boxplus y$ with an omitted suffix", r"$x \boxtimes y$"),
        (r"An omitted prefix gives $\Box P$ with a suffix", r"$\square P$"),
    ],
)
def test_corresponding_operator_substitution_survives_truncation(
    source: str,
    candidate: str,
) -> None:
    prepared_source = _prepared(source)
    prepared_candidate = _prepared(candidate)

    evidence = classify_command_evidence(prepared_source, prepared_candidate)

    assert evidence.category == "explicit_semantic_operator_conflict"
    assert evidence.conflicting is True
    assert evidence.resolved is False
    # The richer repair diagnostic must not broaden authoritative identity.
    if not (prepared_source.unknown_commands and prepared_candidate.unknown_commands):
        assert (
            has_conflicting_command_evidence(prepared_source, prepared_candidate)
            is False
        )


def test_relation_only_in_omitted_suffix_is_not_a_substitution() -> None:
    source = _prepared(
        r"For $x \in A$ the claim holds, and omitted $y \subset B$ is discussed."
    )
    candidate = _prepared(r"For $x \in A$ the claim holds.")

    evidence = classify_command_evidence(source, candidate)

    assert evidence.category == "exact_semantic_agreement"
    assert evidence.conflicting is False


def test_reordered_membership_operators_are_compared_by_local_occurrence() -> None:
    source = _prepared(r"For $x \in A$ and $y \subset B$ the claim holds.")
    candidate = _prepared(r"For $x \subset A$ and $y \in B$ the claim holds.")

    evidence = classify_command_evidence(source, candidate)

    assert evidence.category == "explicit_semantic_operator_conflict"
    assert evidence.conflicting is True


def test_rendered_projection_can_resolve_a_raw_source_macro_difference() -> None:
    raw_source = _prepared(r"For $x \member A$ the claim holds.")
    rendered_source = _prepared(r"For $x \in A$ the claim holds.")
    candidate = _prepared(r"For $x \in A$ the claim holds.")

    evidence = classify_command_evidence(
        rendered_source,
        candidate,
        raw_source=raw_source,
    )

    assert evidence.category == "rendered_projection_resolved"
    assert evidence.reason == (
        "strict_rendered_projection_resolved_source_command_difference"
    )
    assert evidence.raw_source_signature is not None
    assert evidence.raw_source_signature.unknown_commands == ("member",)
    assert evidence.resolved is True


def test_unavailable_rendered_evidence_fails_closed_with_signatures() -> None:
    raw_source = _prepared(r"For $x \member A$ the claim holds.")
    candidate = _prepared(r"For $x \in A$ the claim holds.")

    evidence = classify_command_evidence(
        None,
        candidate,
        raw_source=raw_source,
    )

    assert evidence.category == "unavailable_or_unrenderable"
    assert evidence.resolved is False
    assert evidence.conflicting is False
    assert evidence.source_signature is None
    assert evidence.candidate_signature is not None
    assert evidence.raw_source_signature is not None


def test_authoritative_boolean_preserves_one_sided_loss_behavior() -> None:
    source = _prepared(r"For $x \mysteryrel y$ the claim holds.")
    candidate = _prepared("For x y the claim holds.")

    assert has_conflicting_command_evidence(source, candidate) is False
    assert classify_command_evidence(source, candidate).category == (
        "one_sided_command_loss"
    )


@pytest.mark.parametrize(
    ("source", "candidate"),
    [
        (r"$x_1$ is selected.", r"$x_2$ is selected."),
        (r"$x^1$ is selected.", r"$x^2$ is selected."),
        (r"$\mathbb{R}$ is the domain.", r"$\mathbb{C}$ is the domain."),
    ],
)
def test_identity_bearing_tokens_remain_distinct_outside_command_signatures(
    source: str,
    candidate: str,
) -> None:
    prepared_source = _prepared(source)
    prepared_candidate = _prepared(candidate)
    evidence = classify_command_evidence(prepared_source, prepared_candidate)

    assert evidence.category == "exact_semantic_agreement"
    assert prepared_source.tokens != prepared_candidate.tokens
    assert prepared_source.exact_key != prepared_candidate.exact_key
