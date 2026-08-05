from __future__ import annotations

from dataclasses import replace
import json

import pytest

from doc_processing.matching.content import PreparedStatementContent
from doc_processing.matching.statement_identity import collect_statement_pair_evidence
from doc_processing.matching.statement_alignment import (
    DEFINITIVE_STATEMENT_ALIGNMENT_POLICY,
    STATEMENT_ALIGNMENT_ALGORITHM_VERSION,
    InputOrderContract,
    OrderedStatementRow,
    StatementAlignmentPolicy,
    StatementAlignmentResult,
)
from doc_processing.reconciliation import statement_linker as linker_module
from doc_processing.reconciliation.statement_linker import (
    MAX_LINK_COMMAND_OBSERVATIONS,
    STATEMENT_LINKER_VERSION,
    StatementLinkDecision,
    StatementLinkLlmRow,
    StatementLinkTexRow,
    construct_accepted_statement_link,
    link_statements as _link_statements,
)
from doc_processing.tex_source.contracts import (
    TexSourceSpan,
    TexStatementNumberAuthority,
)
from doc_processing.latex_utils.references.normalization import SourceLabelKey


def _tex(tex_id: str, text: str) -> StatementLinkTexRow:
    return StatementLinkTexRow(tex_id, PreparedStatementContent.from_text(text))


def _llm(llm_id: str, text: str) -> StatementLinkLlmRow:
    return StatementLinkLlmRow(llm_id, PreparedStatementContent.from_text(text))


def _authoritative_number(number: str) -> TexStatementNumberAuthority:
    return TexStatementNumberAuthority(
        authoritative=True,
        reason="authoritative",
        label_role="primary",
        source_label=SourceLabelKey("thm:test"),
        source_span=TexSourceSpan("paper.tex", 0, 10, 1, 1),
        display_number=number,
        canonical_display_number=number,
        active_definition_count=1,
        mapping_origin="fresh_success",
        aux_file="paper.aux",
        compile_target="paper.tex",
        engine="pdflatex",
        attempt_ordinal=1,
        selected_root="paper.tex",
    )


def link_statements(
    tex_rows: list[StatementLinkTexRow],
    llm_rows: list[StatementLinkLlmRow],
    *,
    order_contract: InputOrderContract = "trusted",
) -> tuple[StatementLinkDecision, ...]:
    """Keep decision-focused assertions concise without a production wrapper."""

    return _link_statements(
        tex_rows,
        llm_rows,
        order_contract=order_contract,
    ).decisions


def _linked_pairs(
    decisions: tuple[StatementLinkDecision, ...],
) -> set[tuple[str, str]]:
    return {
        (decision.tex_id, decision.llm_stable_id)
        for decision in decisions
        if decision.outcome == "linked" and decision.llm_stable_id is not None
    }


def test_exact_unique_statement_links_without_a_second_match_class() -> None:
    body = "Every compact alpha space admits one finite beta cover."

    [decision] = link_statements([_tex("tex-a", body)], [_llm("part-1#0", body)])

    assert decision.outcome == "linked"
    assert decision.exact_safe is True
    assert decision.scores is not None
    assert decision.scores.ordered_similarity == 1.0
    assert decision.tie_break_id == "tex-a|part-1#0"
    assert decision.linker_version == STATEMENT_LINKER_VERSION


def test_all_accepted_link_methods_share_canonical_bounded_policy() -> None:
    body = "alpha beta gamma delta epsilon zeta eta theta"
    commands = tuple(f"unknown-{index:02d}" for index in range(24))
    source = PreparedStatementContent(body, (), commands)
    candidate = PreparedStatementContent(body, (), commands)
    raw_source = PreparedStatementContent(body, (), tuple(reversed(commands)))
    evidence = collect_statement_pair_evidence(
        source,
        candidate,
        raw_command_source=raw_source,
    )
    authority = _authoritative_number("4.2")

    accepted = (
        construct_accepted_statement_link(
            tex_id="tex-a",
            llm_stable_id="part-1#0",
            evidence=evidence,
            link_method="definitive_alignment",
            assignment_method="exact_anchor",
            order_disposition="trusted_monotonic",
            correction_margin=1.0,
            number_authority=authority,
            tex_canonical_type="theorem",
            ocr_heading_type="Theorem",
            ocr_heading_label="4.2",
        ),
        construct_accepted_statement_link(
            tex_id="tex-a",
            llm_stable_id="part-1#0",
            evidence=evidence,
            link_method="merged_row_recovery",
            number_authority=authority,
            tex_canonical_type="theorem",
            ocr_heading_type="Theorem",
            ocr_heading_label="4.2",
        ),
        construct_accepted_statement_link(
            tex_id="tex-a",
            llm_stable_id="part-1#0",
            evidence=evidence,
            link_method="reference_recovery",
            number_authority=authority,
            tex_canonical_type="theorem",
            ocr_heading_type="Theorem",
            ocr_heading_label="4.2",
        ),
    )

    for result in accepted:
        decision = result.decision
        command_evidence = decision.command_evidence
        assert decision.exact_safe == evidence.exact_safe_equal
        assert decision.scores == evidence.scores
        assert decision.tie_break_id == "tex-a|part-1#0"
        assert command_evidence is not None
        assert command_evidence.category == evidence.command_evidence.category
        for signature in (
            command_evidence.source_signature,
            command_evidence.candidate_signature,
            command_evidence.raw_source_signature,
        ):
            assert signature is not None
            assert len(signature.unknown_commands) == MAX_LINK_COMMAND_OBSERVATIONS
        assert result.ocr_heading_type == "theorem"
        assert result.ocr_heading_label == "4.2"
        assert result.correction_eligibility.type_correction_eligible is True
        assert result.correction_eligibility.label_correction_eligible is True

    with pytest.raises(ValueError, match="command evidence must be bounded"):
        replace(
            accepted[0].decision,
            command_evidence=evidence.command_evidence,
        )


def test_unique_exact_identity_can_link_despite_unequal_author_labels() -> None:
    body = "Every compact alpha space admits one finite beta cover."
    content = PreparedStatementContent.from_text(body)

    [decision] = link_statements(
        [
            StatementLinkTexRow(
                "tex-7.8",
                content,
                author_label="7.8",
                canonical_type="example",
                number_authority=_authoritative_number("7.8"),
            )
        ],
        [
            StatementLinkLlmRow(
                "part.json#77",
                content,
                author_label="7.7",
                canonical_type="remark",
                start_offset=100,
                end_offset=200,
            )
        ],
    )

    assert decision.outcome == "linked"
    assert decision.reason is None
    assert decision.identity_conflict is None
    assert decision.assignment_method == "exact_anchor"
    assert decision.correction_eligibility is not None
    assert decision.correction_eligibility.correction_margin == 1.0


@pytest.mark.parametrize(
    ("tex_label", "llm_label", "tex_type", "llm_type"),
    [
        ("7.8", "(7.8)", "example", "remark"),
        (None, "7.7", "example", "remark"),
        (r"0.1{section}.1", "7.7", "example", "remark"),
    ],
)
def test_label_veto_preserves_equal_missing_and_noncanonical_label_pairs(
    tex_label: str | None,
    llm_label: str,
    tex_type: str,
    llm_type: str,
) -> None:
    body = "Every compact alpha space admits one finite beta cover."
    content = PreparedStatementContent.from_text(body)

    [decision] = link_statements(
        [
            StatementLinkTexRow(
                "tex-a",
                content,
                author_label=tex_label,
                canonical_type=tex_type,
            )
        ],
        [
            StatementLinkLlmRow(
                "part.json#0",
                content,
                author_label=llm_label,
                canonical_type=llm_type,
            )
        ],
    )

    assert decision.outcome == "linked"
    assert decision.identity_conflict is None


def test_unique_exact_identity_owns_link_over_weaker_equal_label_alternative() -> None:
    complete = PreparedStatementContent.from_text(
        "Every compact alpha space admits one finite beta cover with stable data."
    )
    valid_alternative = PreparedStatementContent.from_text(
        "Every compact alpha space admits one finite beta cover with stable."
    )

    run = _link_statements(
        [
            StatementLinkTexRow(
                "tex-7.8",
                complete,
                author_label="7.8",
                canonical_type="example",
                number_authority=_authoritative_number("7.8"),
            )
        ],
        [
            StatementLinkLlmRow(
                "part.json#bad",
                complete,
                sequence_index=0,
                author_label="7.7",
                canonical_type="remark",
            ),
            StatementLinkLlmRow(
                "part.json#valid",
                valid_alternative,
                sequence_index=1,
                author_label="7.8",
                canonical_type="example",
            ),
        ],
    )

    [decision] = run.decisions
    assert decision.outcome == "linked"
    assert decision.llm_stable_id == "part.json#bad"
    assert decision.identity_conflict is None
    assert run.identity_conflicts == ()


def test_unique_near_identity_passes_the_label_correction_gate() -> None:
    tex_body = " ".join(f"token{index}" for index in range(30))
    llm_body = tex_body.replace("token29", "replacement29")

    [decision] = link_statements(
        [
            StatementLinkTexRow(
                "tex-near",
                PreparedStatementContent.from_text(tex_body),
                author_label="4.5",
                number_authority=_authoritative_number("4.5"),
            )
        ],
        [
            StatementLinkLlmRow(
                "part#near",
                PreparedStatementContent.from_text(llm_body),
                author_label="4.6",
            )
        ],
    )

    assert decision.outcome == "linked"
    assert decision.exact_safe is False
    assert decision.assignment_method == "monotonic_assignment"
    assert decision.correction_eligibility is not None
    assert decision.correction_eligibility.correction_margin is not None
    assert decision.correction_eligibility.correction_margin >= 0.08


def test_untrusted_number_keeps_the_unequal_label_veto() -> None:
    body = "Every compact alpha space admits one finite beta cover."
    content = PreparedStatementContent.from_text(body)

    [decision] = link_statements(
        [StatementLinkTexRow("tex", content, author_label="4.5")],
        [StatementLinkLlmRow("llm", content, author_label="4.6")],
    )

    assert decision.outcome == "unlinked"
    assert decision.reason == "label_identity_conflict"


def test_duplicate_equal_bodies_have_no_safe_label_correction_margin() -> None:
    body = "Every compact alpha space admits one finite beta cover."
    content = PreparedStatementContent.from_text(body)

    decisions = link_statements(
        [
            StatementLinkTexRow("tex-a", content, author_label="4.5"),
            StatementLinkTexRow("tex-b", content, author_label="4.7"),
        ],
        [StatementLinkLlmRow("part#0", content, author_label="4.6")],
    )

    assert all(decision.outcome == "unlinked" for decision in decisions)
    assert all(decision.reason == "label_identity_conflict" for decision in decisions)


def test_production_diagnostics_expose_bounded_work_and_order_disposition() -> None:
    alpha = "alpha unique statement body with several stable tokens"
    beta = "beta distinct statement body with several stable tokens"

    run = _link_statements(
        [_tex("tex-a", alpha), _tex("tex-b", beta)],
        [_llm("part#0", beta), _llm("part#1", alpha)],
        diagnostics_enabled=True,
    )

    assert len(run.decisions) == 2
    assert run.diagnostics is not None
    assert run.diagnostics.order_disposition == ("crossing_anchors_order_independent")
    assert run.diagnostics.source_row_count == 2
    assert run.diagnostics.candidate_row_count == 2
    assert run.diagnostics.elapsed_seconds >= 0.0
    assert run.diagnostics.unordered_component_count == 2
    assert set(run.diagnostics.to_payload()) == {
        "elapsed_ms",
        "algorithm_version",
        "input_order_contract",
        "order_disposition",
        "source_row_count",
        "candidate_row_count",
        "retrieved_pair_count",
        "admissible_edge_count",
        "unordered_component_count",
        "abstained_component_count",
        "largest_work_unit_pair_count",
    }
    untrusted = _link_statements(
        [_tex("tex-a", alpha), _tex("tex-b", beta)],
        [_llm("part#0", beta), _llm("part#1", alpha)],
        order_contract="untrusted",
        diagnostics_enabled=True,
    )
    assert untrusted.diagnostics is not None
    assert run.decisions == untrusted.decisions


def test_production_adapter_invokes_the_definitive_core_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = PreparedStatementContent.from_text(
        "Every compact alpha space admits one finite beta cover."
    )
    command_content = PreparedStatementContent.from_text(
        r"Every compact $\alpha$ space admits one finite $\beta$ cover."
    )
    raw_command_content = PreparedStatementContent.from_text(
        r"Every \textbf{compact} $\alpha$ space admits one finite $\beta$ cover."
    )
    calls: list[
        tuple[
            tuple[OrderedStatementRow, ...],
            tuple[OrderedStatementRow, ...],
            StatementAlignmentPolicy,
        ]
    ] = []
    real_align = linker_module.align_statements

    def unexpected_measurement(*_: object, **__: object) -> object:
        pytest.fail("disabled matcher diagnostics performed measurement work")

    monkeypatch.setattr(linker_module, "perf_counter", unexpected_measurement)

    def observed_align(
        source_rows: tuple[OrderedStatementRow, ...],
        candidate_rows: tuple[OrderedStatementRow, ...],
        *,
        order_contract: InputOrderContract,
        policy: StatementAlignmentPolicy,
        collect_diagnostics: bool,
    ) -> StatementAlignmentResult:
        calls.append((source_rows, candidate_rows, policy))
        assert order_contract == "trusted"
        assert collect_diagnostics is False
        return real_align(
            source_rows,
            candidate_rows,
            order_contract="trusted",
            policy=policy,
            collect_diagnostics=collect_diagnostics,
        )

    monkeypatch.setattr(linker_module, "align_statements", observed_align)

    run = _link_statements(
        [
            StatementLinkTexRow(
                "tex-a",
                content,
                command_content=command_content,
                raw_command_content=raw_command_content,
                sequence_index=5,
            )
        ],
        [StatementLinkLlmRow("part-1#0", content, sequence_index=7)],
    )

    assert run.diagnostics is None
    [decision] = run.decisions
    assert decision.outcome == "linked"
    assert len(calls) == 1
    sources, candidates, policy = calls[0]
    assert policy is DEFINITIVE_STATEMENT_ALIGNMENT_POLICY
    assert sources[0] == OrderedStatementRow(
        "tex-a",
        5,
        content,
        command_content=command_content,
        raw_command_content=raw_command_content,
    )
    assert candidates[0] == OrderedStatementRow("part-1#0", 7, content)


def test_untrusted_order_uses_order_independent_assignment() -> None:
    body = "Every compact alpha space admits one finite beta cover."

    run = _link_statements(
        [_tex("tex-a", body)],
        [_llm("part-1#0", body)],
        order_contract="untrusted",
        diagnostics_enabled=True,
    )

    assert _linked_pairs(run.decisions) == {("tex-a", "part-1#0")}
    assert run.diagnostics is not None
    assert run.diagnostics.order_disposition == "untrusted_order_independent"
    assert run.diagnostics.algorithm_version == STATEMENT_ALIGNMENT_ALGORITHM_VERSION
    assert run.diagnostics.input_order_contract == "untrusted"


def test_trusted_and_untrusted_contracts_use_the_same_definitive_policy() -> None:
    tex_rows = [
        _tex(
            f"tex-{index}",
            (
                f"alpha{index} beta{index} gamma{index} delta{index} "
                f"epsilon{index} theorem"
            ),
        )
        for index in range(10)
    ]
    llm_rows = [
        _llm(
            f"part#{index}",
            (
                f"alpha{index} beta{index} gamma{index} delta{index} "
                f"epsilon{index} theorem appendix"
            ),
        )
        for index in range(10)
    ]

    trusted = _link_statements(tex_rows, llm_rows, diagnostics_enabled=True)
    untrusted = _link_statements(
        tex_rows,
        llm_rows,
        order_contract="untrusted",
        diagnostics_enabled=True,
    )

    assert trusted.decisions == untrusted.decisions
    assert trusted.diagnostics is not None
    assert untrusted.diagnostics is not None
    assert trusted.diagnostics.order_disposition == "trusted_monotonic"
    assert trusted.diagnostics.retrieved_pair_count == 10
    assert untrusted.diagnostics.order_disposition == "untrusted_order_independent"
    assert untrusted.diagnostics.retrieved_pair_count == 10


def test_retrieved_reordered_candidates_without_admitted_edges_are_no_pair() -> None:
    source = _tex(
        "tex-a",
        (
            "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu "
            "nu xi omicron pi rho sigma tau upsilon"
        ),
    )
    rejected = (
        "epsilon gamma mu beta kappa zeta sigma rho eta nu tau pi xi upsilon "
        "alpha lambda delta theta iota omicron"
    )
    candidates = [_llm(f"part#{index:02d}", rejected) for index in range(65)]

    run = _link_statements(
        [source],
        candidates,
        order_contract="untrusted",
        diagnostics_enabled=True,
    )

    [decision] = run.decisions
    assert decision.outcome == "unlinked"
    assert decision.reason == "no_admissible_pair"
    assert run.diagnostics is not None
    assert run.diagnostics.retrieved_pair_count == len(candidates)
    assert run.diagnostics.admissible_edge_count == 0


@pytest.mark.parametrize(
    ("case_id", "complete", "incomplete"),
    [
        (
            "checked-prefix",
            "For every bounded sequence the selected subsequence converges under the compactness assumption",
            "bounded sequence the selected subsequence converges under the compactness assumption",
        ),
        (
            "checked-middle",
            "The induced operator preserves each measurable section over the chosen finite partition",
            "The induced operator preserves each section over the chosen finite partition",
        ),
        (
            "checked-suffix",
            "This canonical morphism is uniquely determined by the compatible local restrictions",
            "This canonical morphism is uniquely determined by the compatible local",
        ),
    ],
    ids=["missing-prefix", "missing-middle", "missing-suffix"],
)
def test_checked_incomplete_body_shapes_link_to_exact_stable_pairs(
    case_id: str,
    complete: str,
    incomplete: str,
) -> None:
    [decision] = link_statements(
        [_tex(f"tex-{case_id}", complete)],
        [_llm(f"part-reviewed.json#{case_id}", incomplete)],
    )

    assert decision.outcome == "linked"
    assert (decision.tex_id, decision.llm_stable_id) == (
        f"tex-{case_id}",
        f"part-reviewed.json#{case_id}",
    )
    assert decision.exact_safe is False
    assert decision.scores is not None
    assert decision.scores.multiset_precision == 1.0


def test_checked_incomplete_and_near_duplicate_pairs_are_permutation_stable() -> None:
    tex_rows = [
        _tex(
            "tex-prefix",
            "For every bounded sequence the selected subsequence converges under the compactness assumption",
        ),
        _tex(
            "tex-sibling-a",
            "The comparison map sends every marked vertex into the first closed component",
        ),
        _tex(
            "tex-sibling-b",
            "The comparison map sends every marked vertex into the second closed component",
        ),
    ]
    llm_rows = [
        _llm(
            "reviewed.json#0",
            "bounded sequence the selected subsequence converges under the compactness assumption",
        ),
        _llm(
            "reviewed.json#1",
            "comparison map sends every marked vertex into the first closed component",
        ),
        _llm(
            "reviewed.json#2",
            "comparison map sends every marked vertex into the second closed component",
        ),
    ]
    expected = {
        ("tex-prefix", "reviewed.json#0"),
        ("tex-sibling-a", "reviewed.json#1"),
        ("tex-sibling-b", "reviewed.json#2"),
    }

    forward = link_statements(tex_rows, llm_rows)
    permuted = link_statements(list(reversed(tex_rows)), list(reversed(llm_rows)))

    assert _linked_pairs(forward) == expected
    assert forward == permuted


def test_two_tex_rows_competing_for_one_llm_row_remain_one_to_one() -> None:
    body = "alpha beta gamma delta epsilon zeta eta theta"
    decisions = link_statements(
        [_tex("tex-a", body), _tex("tex-b", body)],
        [_llm("part-1#0", body)],
    )

    assert len(_linked_pairs(decisions)) == 1
    assert sum(decision.outcome == "unlinked" for decision in decisions) == 1
    unlinked = next(row for row in decisions if row.outcome == "unlinked")
    assert unlinked.reason == "admissible_pair_assigned_elsewhere"


def test_two_llm_rows_competing_for_one_tex_row_emit_only_one_link() -> None:
    body = "alpha beta gamma delta epsilon zeta eta theta"

    [decision] = link_statements(
        [_tex("tex-a", body)],
        [_llm("part-1#1", body), _llm("part-1#0", body)],
    )

    assert decision.outcome == "linked"
    assert decision.llm_stable_id == "part-1#0"


def test_repeated_sibling_statements_are_resolved_once_in_each_direction() -> None:
    body = "A repeated sibling statement has the same complete normalized body."
    decisions = link_statements(
        [_tex("tex-b", body), _tex("tex-a", body)],
        [_llm("part-1#1", body), _llm("part-1#0", body)],
    )

    pairs = _linked_pairs(decisions)
    assert len(pairs) == 2
    assert len({tex_id for tex_id, _ in pairs}) == 2
    assert len({llm_id for _, llm_id in pairs}) == 2


def test_tex_and_llm_input_permutations_do_not_change_stable_links() -> None:
    first = "First alpha statement has complete unique omega content."
    second = "Second beta statement has complete unique sigma content."
    tex_rows = [_tex("tex-b", second), _tex("tex-a", first)]
    llm_rows = [_llm("part-1#1", second), _llm("part-1#0", first)]

    forward = link_statements(tex_rows, llm_rows)
    permuted = link_statements(list(reversed(tex_rows)), list(reversed(llm_rows)))

    assert forward == permuted
    assert _linked_pairs(forward) == {
        ("tex-a", "part-1#0"),
        ("tex-b", "part-1#1"),
    }


def test_equal_evidence_uses_stable_llm_identity_as_the_tie_break() -> None:
    body = "alpha beta gamma delta epsilon zeta eta theta"
    rows = [_llm("stable-z", body), _llm("stable-a", body)]

    [forward] = link_statements([_tex("tex-a", body)], rows)
    [reverse] = link_statements([_tex("tex-a", body)], list(reversed(rows)))

    assert forward == reverse
    assert forward.llm_stable_id == "stable-a"
    assert forward.tie_break_id == "tex-a|stable-a"


def test_command_conflict_is_retained_as_evidence_but_does_not_gate_identity() -> None:
    tex = _tex(
        "tex-a",
        r"Assume alpha beta and $x \in A$ then gamma delta epsilon follows.",
    )
    llm = _llm(
        "part-1#0",
        r"Assume alpha beta and $x \notin A$ then gamma delta epsilon follows.",
    )

    [decision] = link_statements([tex], [llm])

    assert decision.outcome == "linked"
    assert decision.command_evidence is not None
    assert decision.command_evidence.conflicting is True
    assert decision.command_evidence.category == "explicit_semantic_operator_conflict"


def test_production_payload_contains_no_research_classification_vocabulary() -> None:
    body = "alpha beta gamma delta epsilon zeta eta theta"
    decisions = link_statements(
        [_tex("tex-a", body), _tex("tex-b", "unrelated source statement")],
        [_llm("part-1#0", body)],
    )
    serialized = json.dumps(
        [decision.to_payload() for decision in decisions],
        sort_keys=True,
    )

    for forbidden in (
        "confirmed",
        "selected",
        "retained",
        "tier",
        "family",
        "disposition",
        "candidate_rank",
        "top_k",
    ):
        assert forbidden not in serialized


def test_explicit_sequence_indices_route_crossing_exact_links_independently() -> None:
    alpha = "A complete alpha theorem with enough unique stable content tokens."
    beta = "A complete beta lemma with enough different stable content tokens."
    tex_rows = [
        StatementLinkTexRow(
            "tex-alpha", PreparedStatementContent.from_text(alpha), sequence_index=0
        ),
        StatementLinkTexRow(
            "tex-beta", PreparedStatementContent.from_text(beta), sequence_index=1
        ),
    ]
    llm_rows = [
        StatementLinkLlmRow(
            "part#beta", PreparedStatementContent.from_text(beta), sequence_index=0
        ),
        StatementLinkLlmRow(
            "part#alpha", PreparedStatementContent.from_text(alpha), sequence_index=1
        ),
    ]

    run = _link_statements(tex_rows, llm_rows, diagnostics_enabled=True)
    pairs = _linked_pairs(run.decisions)

    assert pairs == {
        ("tex-alpha", "part#alpha"),
        ("tex-beta", "part#beta"),
    }
    assert run.diagnostics is not None
    assert run.diagnostics.order_disposition == ("crossing_anchors_order_independent")


def test_monotone_partial_gate_links_a_large_llm_truncation() -> None:
    complete = (
        "Every compact metric space admits a finite epsilon net and every "
        "sequence has a convergent subsequence with its limit in the space."
    )
    partial = "Every compact metric space admits a finite epsilon net"

    [decision] = link_statements(
        [
            StatementLinkTexRow(
                "tex-a", PreparedStatementContent.from_text(complete), sequence_index=0
            )
        ],
        [
            StatementLinkLlmRow(
                "part#0", PreparedStatementContent.from_text(partial), sequence_index=0
            )
        ],
    )

    assert decision.outcome == "linked"
    assert decision.exact_safe is False
    assert decision.scores is not None
    assert decision.scores.multiset_recall < 0.8
    assert decision.scores.multiset_precision == 1.0
