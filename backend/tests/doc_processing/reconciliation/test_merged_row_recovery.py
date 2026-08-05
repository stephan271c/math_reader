from __future__ import annotations

from dataclasses import replace

import pytest

from doc_processing.reconciliation import reconciler as reconciler_module
from doc_processing.references.tex_overlay import (
    project_reconciled_tex_statement_reference_edges,
)
from doc_processing.reconciliation import ReconciliationPolicy, reconcile_statements
from doc_processing.text_spans import TextSpan
from doc_processing.tex_source.contracts import (
    TexReferenceMention,
    TexReferenceTarget,
)
from tests.doc_processing.reconciliation.scenarios import (
    llm_statement,
    reconcile_with_part_scope,
    source_span,
    tex_result,
    tex_statement,
)


REMARK_BODY = (
    "The preceding construction is independent of every chosen affine cover and "
    "therefore determines the same comparison morphism."
)
EXAMPLE_BODY = (
    "For a smooth projective curve the displayed filtration has two consecutive "
    "nonzero pieces and the comparison morphism exchanges their generators."
)
PROPOSITION_BODY = (
    "The comparison morphism commutes with specialization along every geometric "
    "point of the connected parameter space."
)
LATER_BODY = (
    "Applying the construction from the earlier example gives the required "
    "factorization through the canonical quotient."
)
SHORT_OWNER_BODY = "This observation fixes the chosen convention."


def _fixture(
    *,
    example_occurrences: int = 1,
    merged_proof: str | None = None,
    reverse_bodies: bool = False,
    example_label: str | None = "7.8",
):
    merged_parts = (
        [EXAMPLE_BODY, REMARK_BODY]
        if reverse_bodies
        else [REMARK_BODY, *([EXAMPLE_BODY] * example_occurrences)]
    )
    merged = "\n\n".join(merged_parts)
    merged_heading = "# Remark 7.7\n"
    markdown = (
        f"{merged_heading}{merged}\n\n# Proposition 7.9\n{PROPOSITION_BODY}"
        f"\n\n# Example 7.12\n{LATER_BODY}"
    )
    merged_start = len(merged_heading)
    proposition_start = markdown.index(PROPOSITION_BODY)
    later_start = markdown.index(LATER_BODY)
    llm_rows = [
        llm_statement(
            merged,
            0,
            statement_type="Remark",
            author_label="7.7",
            proof=merged_proof,
        ),
        llm_statement(
            PROPOSITION_BODY,
            1,
            statement_type="Proposition",
            author_label="7.9",
        ),
        llm_statement(
            LATER_BODY,
            2,
            statement_type="Example",
            author_label="7.12",
        ),
    ]
    tex_rows = (
        tex_statement(0, REMARK_BODY, statement_type="remark", display_number="7.7"),
        replace(
            tex_statement(
                1,
                EXAMPLE_BODY,
                statement_type="example",
                display_number=example_label,
            ),
            latex_label="wmex",
        ),
        tex_statement(
            2,
            PROPOSITION_BODY,
            statement_type="proposition",
            display_number="7.9",
        ),
        tex_statement(3, LATER_BODY, statement_type="example", display_number="7.12"),
    )
    target = TexReferenceTarget(
        target_id="target-wmex",
        target_kind="statement",
        latex_label="wmex",
        display_number="7.8",
        statement_id=tex_rows[1].tex_id,
    )
    mention = TexReferenceMention(
        mention_id="mention-later-wmex",
        owner_kind="statement",
        owner_id=tex_rows[3].tex_id,
        raw_tex=r"\ref{wmex}",
        command="ref",
        labels=("wmex",),
        span=source_span(50),
        resolution_status="linked",
        target_ids=(target.target_id,),
    )
    source = replace(
        tex_result(tex_rows),
        reference_mentions=(mention,),
        reference_targets=(target,),
    )
    spans = {
        0: (merged_start, merged_start + len(merged)),
        1: (proposition_start, proposition_start + len(PROPOSITION_BODY)),
        2: (later_start, later_start + len(LATER_BODY)),
    }
    return markdown, llm_rows, source, spans


def test_weil_moore_shape_recovers_ordered_nonoverlapping_example_and_reference() -> (
    None
):
    markdown, llm_rows, source, spans = _fixture()

    result = reconcile_statements(
        llm_rows,
        markdown_text=markdown,
        tex_result=source,
        llm_spans=spans,
    )
    projection = project_reconciled_tex_statement_reference_edges(
        result.statements,
        tex_result=source,
        reconciliation=result,
    )

    assert [row["author_label"] for row in result.statements] == [
        "7.7",
        "7.8",
        "7.9",
        "7.12",
    ]
    assert [row["type"] for row in result.statements[:2]] == ["Remark", "Example"]
    assert [row["statement"] for row in result.statements[:2]] == [
        REMARK_BODY,
        EXAMPLE_BODY,
    ]
    locations = dict(result.statement_locations)
    remark_start = markdown.index(REMARK_BODY)
    assert locations[0].span == TextSpan(remark_start, remark_start + len(REMARK_BODY))
    assert locations[1].span == TextSpan(
        markdown.index(EXAMPLE_BODY),
        markdown.index(EXAMPLE_BODY) + len(EXAMPLE_BODY),
    )
    assert locations[0].span.end <= locations[1].span.start
    assert result.tex_to_final_index == ((0, 0), (1, 1), (2, 2), (3, 3))
    [decision] = result.merged_row_recovery_decisions
    assert decision.action == "split_recovered"
    assert decision.reason == "unique_ordered_partition"
    assert [row.role for row in decision.segments] == ["owner", "recovered"]
    assert result.link_decisions[0].link_method == "merged_row_recovery"
    projected_reference = projection.statements[3]["references"][0]
    assert projected_reference["resolved_index"] == 1


def test_merged_owner_cannot_borrow_heading_outside_its_prepared_scope() -> None:
    markdown, llm_rows, source, _ = _fixture()
    part_start = len("# Remark 7.7\n")

    result = reconcile_with_part_scope(
        llm_rows,
        markdown_text=markdown,
        tex_result=source,
        part_start=part_start,
    )

    [recovery] = result.merged_row_recovery_decisions
    owner_link = result.link_decisions[0]
    owner_identity = next(
        identity
        for identity in result.statement_identity_decisions
        if identity.tex_id == "s0"
    )
    assert recovery.action == "split_recovered"
    assert owner_link.link_method == "merged_row_recovery"
    assert owner_link.correction_eligibility is not None
    assert owner_link.correction_eligibility.ocr_heading_type is None
    assert owner_link.correction_eligibility.ocr_heading_label is None
    assert owner_identity.ocr_heading_type is None
    assert owner_identity.ocr_heading_label is None


def test_disabled_recovery_preserves_the_original_multi_segment_llm_row() -> None:
    markdown, llm_rows, source, spans = _fixture()
    original_payload = llm_rows[0].to_payload()

    result = reconcile_statements(
        llm_rows,
        markdown_text=markdown,
        tex_result=source,
        llm_spans=spans,
        policy=ReconciliationPolicy(automatic_recovery_enabled=False),
    )

    assert result.statements[0] == original_payload
    assert [row["author_label"] for row in result.statements] == [
        "7.7",
        "7.9",
        "7.12",
    ]
    assert [row["statement"] for row in result.statements[1:]] == [
        PROPOSITION_BODY,
        LATER_BODY,
    ]
    assert result.tex_to_final_index == ((2, 1), (3, 2))
    assert result.merged_row_recovery_decisions == ()
    assert all(
        decision.link_method != "merged_row_recovery"
        for decision in result.link_decisions
    )
    example_link = result.link_decisions[1]
    assert example_link.outcome == "unlinked"


def test_unique_owner_suffix_preserves_document_order() -> None:
    merged = f"{EXAMPLE_BODY}\n\n{REMARK_BODY}"
    source = tex_result(
        (
            tex_statement(
                0,
                EXAMPLE_BODY,
                statement_type="example",
                display_number="7.8",
            ),
            tex_statement(
                1,
                REMARK_BODY,
                statement_type="remark",
                display_number="7.7",
            ),
        )
    )

    result = reconcile_statements(
        [
            llm_statement(
                merged,
                0,
                statement_type="Remark",
                author_label="7.7",
            )
        ],
        markdown_text=merged,
        tex_result=source,
        llm_spans={0: (0, len(merged))},
    )

    assert [row["author_label"] for row in result.statements] == ["7.8", "7.7"]
    assert [row["statement"] for row in result.statements] == [
        EXAMPLE_BODY,
        REMARK_BODY,
    ]
    assert result.merged_row_recovery_decisions[0].action == "split_recovered"
    assert [row.role for row in result.merged_row_recovery_decisions[0].segments] == [
        "recovered",
        "owner",
    ]


@pytest.mark.parametrize(
    "recovered_at_start", [False, True], ids=["owner-prefix", "owner-suffix"]
)
def test_single_differently_labeled_strict_subspan_recovers_with_contiguous_owner(
    recovered_at_start: bool,
) -> None:
    parts = (
        [EXAMPLE_BODY, SHORT_OWNER_BODY]
        if recovered_at_start
        else [SHORT_OWNER_BODY, EXAMPLE_BODY]
    )
    merged = "\n\n".join(parts)
    source = tex_result(
        (
            tex_statement(
                0,
                EXAMPLE_BODY,
                statement_type="example",
                display_number="7.8",
            ),
        )
    )

    result = reconcile_statements(
        [
            llm_statement(
                merged,
                0,
                statement_type="Remark",
                author_label="7.7",
            )
        ],
        markdown_text=merged,
        tex_result=source,
        llm_spans={0: (0, len(merged))},
    )

    expected_labels = ["7.8", "7.7"] if recovered_at_start else ["7.7", "7.8"]
    assert [row["author_label"] for row in result.statements] == expected_labels
    assert [row["statement"] for row in result.statements] == parts
    [decision] = result.merged_row_recovery_decisions
    assert decision.action == "split_recovered"
    assert decision.evidence == "strict_differently_labeled_subspan"
    assert decision.reason == "unique_contiguous_owner_remainder"
    assert decision.owner_start_offset is not None
    assert decision.owner_end_offset is not None


def _eligible_single_subspan_fixture():
    merged = f"{SHORT_OWNER_BODY}\n\n{EXAMPLE_BODY}"
    markdown = f"{merged}\n\n# Proposition 7.9\n{PROPOSITION_BODY}"
    proposition_start = markdown.index(PROPOSITION_BODY)
    original = llm_statement(
        merged,
        0,
        statement_type="Remark",
        author_label="7.7",
    )
    source = tex_result(
        (
            tex_statement(
                0,
                EXAMPLE_BODY,
                statement_type="example",
                display_number="7.8",
            ),
            tex_statement(
                1,
                PROPOSITION_BODY,
                statement_type="proposition",
                display_number="7.9",
            ),
        )
    )
    return (
        markdown,
        [
            original,
            llm_statement(
                PROPOSITION_BODY,
                1,
                statement_type="Proposition",
                author_label="7.9",
            ),
        ],
        source,
        {
            0: (0, len(merged)),
            1: (proposition_start, proposition_start + len(PROPOSITION_BODY)),
        },
    )


def test_enabled_recovery_applies_eligible_single_subspan_split() -> None:
    markdown, llm_rows, source, spans = _eligible_single_subspan_fixture()

    result = reconcile_statements(
        llm_rows,
        markdown_text=markdown,
        tex_result=source,
        llm_spans=spans,
        policy=ReconciliationPolicy(automatic_recovery_enabled=True),
    )

    assert [row["author_label"] for row in result.statements] == ["7.7", "7.8", "7.9"]
    assert [row["statement"] for row in result.statements] == [
        SHORT_OWNER_BODY,
        EXAMPLE_BODY,
        PROPOSITION_BODY,
    ]
    assert result.statement_text_origins == ("llm", "ocr", "llm")
    assert result.tex_to_final_index == ((0, 1), (1, 2))
    assert result.statements[1]["part_file"] == "__tex_reconciliation__.json"
    [decision] = result.merged_row_recovery_decisions
    assert decision.action == "split_recovered"
    assert decision.evidence == "strict_differently_labeled_subspan"
    assert decision.reason == "unique_contiguous_owner_remainder"
    assert [segment.role for segment in decision.segments] == ["recovered"]
    assert (decision.owner_start_offset, decision.owner_end_offset) == (
        0,
        len(SHORT_OWNER_BODY),
    )
    assert result.link_decisions[1].llm_stable_id == "part.json#1"


def test_disabled_recovery_preserves_the_original_single_subspan_llm_row() -> None:
    markdown, llm_rows, source, spans = _eligible_single_subspan_fixture()
    original_payload = llm_rows[0].to_payload()

    result = reconcile_statements(
        llm_rows,
        markdown_text=markdown,
        tex_result=source,
        llm_spans=spans,
        policy=ReconciliationPolicy(automatic_recovery_enabled=False),
    )

    assert result.statements[0] == original_payload
    assert [row["author_label"] for row in result.statements] == ["7.7", "7.9"]
    assert [row["statement"] for row in result.statements] == [
        original_payload["statement"],
        PROPOSITION_BODY,
    ]
    assert result.statement_text_origins == ("llm", "llm")
    assert result.tex_to_final_index == ((1, 1),)
    assert all(
        row["part_file"] != "__tex_reconciliation__.json" for row in result.statements
    )
    assert result.merged_row_recovery_decisions == ()
    example_link = result.link_decisions[0]
    assert example_link.outcome == "unlinked"
    assert example_link.reason == "label_identity_conflict"
    assert example_link.identity_conflict is not None
    assert example_link.identity_conflict.llm_stable_id == "part.json#0"
    assert result.link_decisions[1].llm_stable_id == "part.json#1"


def test_single_subspan_auxiliary_payload_abstains_without_mutation() -> None:
    merged = f"{SHORT_OWNER_BODY}\n\n{EXAMPLE_BODY}"
    original = llm_statement(
        merged,
        0,
        statement_type="Remark",
        author_label="7.7",
        proof="The original proof remains attached.",
        equations=["x = y"],
        references=[
            {
                "raw": "Theorem 7.6",
                "kind": "absolute",
                "citation": None,
                "target": None,
            }
        ],
    )
    source = tex_result(
        (
            tex_statement(
                0,
                EXAMPLE_BODY,
                statement_type="example",
                display_number="7.8",
            ),
        )
    )

    result = reconcile_statements(
        [original],
        markdown_text=merged,
        tex_result=source,
        llm_spans={0: (0, len(merged))},
        policy=ReconciliationPolicy(automatic_recovery_enabled=True),
    )

    assert result.statements == (original.to_payload(),)
    assert result.tex_to_final_index == ()
    [decision] = result.merged_row_recovery_decisions
    assert decision.action == "abstained"
    assert decision.reason == "ambiguous_auxiliary_payload"


def test_single_internal_subspan_abstains_when_owner_would_be_discontiguous() -> None:
    owner_prefix = "This observation fixes the"
    owner_suffix = "chosen convention without ambiguity."
    merged = f"{owner_prefix}\n\n{EXAMPLE_BODY}\n\n{owner_suffix}"
    source = tex_result(
        (
            tex_statement(
                0,
                EXAMPLE_BODY,
                statement_type="example",
                display_number="7.8",
            ),
        )
    )

    result = reconcile_statements(
        [
            llm_statement(
                merged,
                0,
                statement_type="Remark",
                author_label="7.7",
            )
        ],
        markdown_text=merged,
        tex_result=source,
        llm_spans={0: (0, len(merged))},
    )

    assert result.statements[0]["statement"] == merged
    [decision] = result.merged_row_recovery_decisions
    assert decision.action == "abstained"
    assert decision.reason == "owner_remainder_discontiguous"


def test_owner_linked_to_another_llm_row_abstains_atomically() -> None:
    merged = f"{REMARK_BODY}\n\n{EXAMPLE_BODY}"
    source = tex_result(
        (
            tex_statement(
                0,
                REMARK_BODY,
                statement_type="remark",
                display_number="7.7",
            ),
            tex_statement(
                1,
                EXAMPLE_BODY,
                statement_type="example",
                display_number="7.8",
            ),
        )
    )
    llm_rows = [
        llm_statement(
            merged,
            0,
            statement_type="Remark",
            author_label="7.7",
        ),
        llm_statement(
            REMARK_BODY,
            1,
            statement_type="Remark",
            author_label="7.7",
        ),
    ]

    result = reconcile_statements(
        llm_rows,
        markdown_text=merged,
        tex_result=source,
        llm_spans={0: (0, len(merged)), 1: None},
    )

    assert result.statements[0]["statement"] == merged
    assert result.merged_row_recovery_decisions[0].action == "abstained"
    assert result.merged_row_recovery_decisions[0].reason == "existing_link_conflict"
    assert result.link_decisions[0].llm_stable_id == "part.json#1"


def test_proof_overlap_abstains_without_splitting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    markdown, llm_rows, source, spans = _fixture()
    example_start = markdown.index(EXAMPLE_BODY)
    monkeypatch.setattr(
        reconciler_module,
        "repair_proof_hazards",
        lambda **_: [TextSpan(example_start, example_start + len(EXAMPLE_BODY))],
    )

    result = reconcile_statements(
        llm_rows,
        markdown_text=markdown,
        tex_result=source,
        llm_spans=spans,
    )

    assert result.statements[0]["statement"] == llm_rows[0].statement
    assert result.merged_row_recovery_decisions[0].action == "abstained"
    assert result.merged_row_recovery_decisions[0].reason == "proof_overlap"


@pytest.mark.parametrize(
    ("fixture_kwargs", "reason"),
    [
        ({"example_occurrences": 2}, "ambiguous_segment_boundary"),
        ({"reverse_bodies": True}, "crossing_tex_order"),
        (
            {"merged_proof": "A proof attached to an unknown merged segment."},
            "ambiguous_auxiliary_payload",
        ),
        ({"example_label": r"0.1{section}.1"}, "noncanonical_recovered_label"),
    ],
    ids=["repeated-body", "crossing-order", "proof-ownership", "noisy-label"],
)
def test_merged_row_candidate_abstains_without_mutating_the_base_llm_row(
    fixture_kwargs: dict[str, object],
    reason: str,
) -> None:
    markdown, llm_rows, source, spans = _fixture(**fixture_kwargs)
    original = llm_rows[0].statement

    result = reconcile_statements(
        llm_rows,
        markdown_text=markdown,
        tex_result=source,
        llm_spans=spans,
    )

    assert result.statements[0]["statement"] == original
    assert all(row["author_label"] != "7.8" for row in result.statements)
    [decision] = result.merged_row_recovery_decisions
    assert decision.action == "abstained"
    assert decision.reason == reason
