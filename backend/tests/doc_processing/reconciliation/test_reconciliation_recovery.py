from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

from doc_processing.extraction.parts import FlattenedStatement
from doc_processing.latex_utils.references.normalization import SourceLabelKey
from doc_processing.matching.content import (
    ContentGateThresholds,
)
from doc_processing.references.tex_overlay import (
    project_reconciled_tex_statement_reference_edges,
)
from doc_processing.reconciliation import (
    ReconciliationPolicy,
    reconcile_statements,
)
from doc_processing.reconciliation.location import (
    build_ocr_location_index,
    structured_location_candidates,
)
from doc_processing.statement_span_validation import (
    classify_statement_span_offsets,
)
from doc_processing.text_spans import TextSpan
from doc_processing.tex_source.contracts import (
    AuxCompilationResult,
    ProofOwnershipResolution,
    TexReferenceMention,
    TexReferenceTarget,
    TexDisplayDiagnostic,
    TexStatementDisplayProjection,
)
from doc_processing.tex_source.extraction import extract_tex_directory
from tests.doc_processing.reconciliation.scenarios import (
    llm_statement as _llm,
    source_span as _span,
    tex_proof as _proof,
    tex_result as _tex,
    tex_statement as _statement,
)


def test_safe_recovery_changes_only_union_admission() -> None:
    body = "Every continuous function on a compact set is uniformly continuous."
    markdown = f"# Theorem 1\n{body}"
    tex_result = _tex((_statement(0, body, display_number="1"),))
    disabled = reconcile_statements(
        [],
        markdown_text=markdown,
        tex_result=tex_result,
        policy=ReconciliationPolicy(automatic_recovery_enabled=False),
    )
    enabled = reconcile_statements([], markdown_text=markdown, tex_result=tex_result)
    assert disabled.link_decisions[0].outcome == "unlinked"
    assert enabled.link_decisions[0].outcome == "unlinked"
    assert disabled.body_repair_decisions == ()
    assert enabled.body_repair_decisions == ()
    assert disabled.statements == ()
    assert disabled.statement_locations == ()
    assert len(enabled.statements) == 1
    assert dict(enabled.statement_locations)[0].span == TextSpan(
        markdown.index(body), len(markdown)
    )


def test_recovery_classifies_the_final_ocr_payload() -> None:
    tex_body = "Every continuous function on a compact set is uniformly continuous."
    ocr_body = "Every continuous function on a compact set is\nuniformly continuous."
    markdown = f"# Theorem 1\n{ocr_body}"

    result = reconcile_statements(
        [],
        markdown_text=markdown,
        tex_result=_tex((_statement(0, tex_body, display_number="1"),)),
        policy=ReconciliationPolicy(automatic_recovery_enabled=True),
    )

    assert result.link_decisions[0].outcome == "unlinked"
    assert result.body_repair_decisions == ()
    assert result.statements[0]["statement"] == ocr_body
    assert result.statement_text_origins == ("ocr",)
    assert dict(result.statement_locations)[0].validation.kind == "exact"


def test_default_recovery_projects_resolved_tex_references() -> None:
    first = _statement(
        0,
        "Every compact metric space is complete.",
        display_number="1",
    )
    second = _statement(
        1,
        "Every finite metric space is compact.",
        display_number="2",
    )
    target = TexReferenceTarget(
        target_id="target-first",
        target_kind="statement",
        latex_label=first.latex_label,
        display_number=first.display_number,
        statement_id=first.tex_id,
    )
    mention = TexReferenceMention(
        mention_id="mention-second-to-first",
        owner_kind="statement",
        owner_id=second.tex_id,
        raw_tex=r"\ref{thm:0}",
        command="ref",
        labels=("thm:0",),
        span=_span(40),
        resolution_status="linked",
        target_ids=(target.target_id,),
    )
    tex_result = replace(
        _tex((first, second)),
        reference_mentions=(mention,),
        reference_targets=(target,),
    )
    markdown = f"# Theorem 1\n{first.raw_tex}\n# Theorem 2\n{second.raw_tex}"

    reconciliation = reconcile_statements(
        [],
        markdown_text=markdown,
        tex_result=tex_result,
    )
    projection = project_reconciled_tex_statement_reference_edges(
        reconciliation.statements,
        tex_result=tex_result,
        reconciliation=reconciliation,
    )

    assert reconciliation.tex_to_final_index == ((0, 0), (1, 1))
    assert [row.outcome for row in reconciliation.link_decisions] == [
        "unlinked",
        "unlinked",
    ]
    assert reconciliation.body_repair_decisions == ()
    assert [row["statement"] for row in projection.statements] == [
        first.raw_tex,
        second.raw_tex,
    ]
    assert projection.decisions[0].decision == "projected"
    assert projection.statements[1]["references"][0]["resolved_index"] == 0
    assert projection.statements[0]["used_by"][0]["statement_index"] == 1


def test_recovery_rejects_template_provenance() -> None:
    body = "Every continuous function on a compact set is uniformly continuous."
    result = reconcile_statements(
        [],
        markdown_text=f"# Theorem 1\n{body}",
        tex_result=_tex((_statement(0, body, source_file="template/paper.tex"),)),
        policy=ReconciliationPolicy(automatic_recovery_enabled=True),
    )
    assert result.link_decisions[0].outcome == "unlinked"
    assert result.statements == ()
    assert result.tex_to_final_index == ()
    assert result.statement_locations == ()


@pytest.mark.parametrize("source_file", ["template.tex", "sample-paper.tex"])
def test_recovery_rejects_template_like_filenames(source_file: str) -> None:
    body = "Every continuous function on a compact set is uniformly continuous."
    result = reconcile_statements(
        [],
        markdown_text=f"# Theorem 1\n{body}",
        tex_result=_tex((_statement(0, body, source_file=source_file),)),
        policy=ReconciliationPolicy(automatic_recovery_enabled=True),
    )
    assert result.link_decisions[0].outcome == "unlinked"
    assert result.statements == ()


def test_recovery_rejects_body_beneath_incompatible_heading() -> None:
    body = "Every continuous function on a compact set is uniformly continuous."
    result = reconcile_statements(
        [],
        markdown_text=f"# Lemma 1\n{body}",
        tex_result=_tex((_statement(0, body, statement_type="theorem"),)),
        policy=ReconciliationPolicy(automatic_recovery_enabled=True),
    )
    assert result.link_decisions[0].outcome == "unlinked"
    assert result.statements == ()
    assert result.statement_locations == ()


def test_proof_heading_never_publishes_shared_recovery_evidence() -> None:
    body = "Every continuous function on a compact set is uniformly continuous."

    result = reconcile_statements(
        [],
        markdown_text=f"# Proof\n{body}",
        tex_result=_tex((_statement(0, body),)),
        policy=ReconciliationPolicy(automatic_recovery_enabled=True),
    )

    [decision] = result.link_decisions
    assert decision.outcome == "unlinked"
    assert result.statements == ()
    assert result.statement_text_origins == ()
    assert result.tex_to_final_index == ()
    assert result.statement_locations == ()


def test_recovery_rejects_truncated_ocr_body() -> None:
    body = (
        "Every continuous function on a compact metric space is uniformly continuous "
        "with a modulus that works simultaneously for every point in the domain."
    )
    truncated = body[: body.index(" with a modulus")]
    result = reconcile_statements(
        [],
        markdown_text=f"# Theorem 1\n{truncated}",
        tex_result=_tex((_statement(0, body),)),
        policy=ReconciliationPolicy(automatic_recovery_enabled=True),
    )
    assert result.link_decisions[0].outcome == "unlinked"
    assert result.statements == ()


def test_partial_llm_body_uses_tex_text_and_keeps_approximate_geometry() -> None:
    complete = (
        "Every compact metric space admits a finite epsilon net and every "
        "sequence has a convergent subsequence with its limit in the space."
    )
    partial = "Every compact metric space admits a finite epsilon net"
    statement = _statement(0, complete, display_number="1")
    markdown = f"Context before. {partial} Context after."
    partial_start = markdown.index(partial)
    partial_end = partial_start + len(partial)

    result = reconcile_statements(
        [_llm(partial, 0)],
        markdown_text=markdown,
        tex_result=replace(
            _tex((statement,)),
            statement_display_projections={
                statement.tex_id: TexStatementDisplayProjection("rendered", complete)
            },
        ),
        llm_spans={0: (partial_start, partial_end)},
    )

    assert result.body_repair_decisions[0].action == "replace_from_tex"
    assert result.statements[0]["statement"] == complete
    assert result.statement_text_origins == ("tex",)
    repair = result.body_repair_decisions[0]
    assert (repair.geometry_start_offset, repair.geometry_end_offset) == (
        partial_start,
        partial_end,
    )
    location = dict(result.statement_locations)[0]
    assert location.span == TextSpan(partial_start, partial_end)
    assert "approximate_tex_ocr_geometry" in location.location.anomalies


def test_best_effort_tex_repair_preserves_non_body_authority_and_marks_geometry() -> (
    None
):
    authored = (
        "Every compact metric space admits a finite epsilon net and every "
        "sequence has a convergent subsequence with its limit in the space."
    )
    source_tex = authored.replace("epsilon net and", r"epsilon net \unknown{} and")
    projected = source_tex
    partial = "Every compact metric space admits a finite epsilon net"
    proof = "This separate proof remains owned by the selected LLM statement."
    statement = _statement(0, source_tex, statement_type="lemma", display_number="A")
    markdown = f"{partial}\n{proof}"

    result = reconcile_statements(
        [
            _llm(
                partial,
                0,
                statement_type="Lemma",
                author_label="A",
                proof=proof,
                equations=["x = y"],
                references=[
                    {
                        "raw": "Theorem B",
                        "kind": "absolute",
                        "citation": None,
                        "target": None,
                    }
                ],
            )
        ],
        markdown_text=markdown,
        tex_result=replace(
            _tex((statement,)),
            statement_display_projections={
                statement.tex_id: TexStatementDisplayProjection(
                    "best_effort",
                    projected,
                    diagnostics=(
                        TexDisplayDiagnostic(
                            "unsupported_command",
                            r"unsupported text command \unknown",
                        ),
                    ),
                )
            },
        ),
        llm_spans={0: (0, len(partial))},
    )

    [repair] = result.body_repair_decisions
    [final] = result.statements
    assert repair.action == "replace_from_tex"
    assert repair.tex_projection_status == "best_effort"
    assert final["statement"] == projected
    assert result.statement_text_origins == ("tex",)
    assert final["type"] == "Lemma"
    assert final["author_label"] == "A"
    assert final["system_number"] == "1"
    assert final["proof"] == proof
    assert final["equations"] == ["x = y"]
    assert final["references"][0]["raw"] == "Theorem B"
    assert final["part_file"] == "part.json"
    assert final["part_statement_index"] == 0
    assert result.tex_to_final_index == ((0, 0),)
    location = dict(result.statement_locations)[0]
    assert location.span == TextSpan(0, len(partial))
    assert markdown[location.span.start : location.span.end] == partial
    assert markdown[location.span.start : location.span.end] != projected
    assert "approximate_tex_ocr_geometry" in location.location.anomalies


@pytest.mark.parametrize(
    ("source_body", "diagnostic", "expected_projection"),
    [
        (
            r"Every compact metric space admits one finite epsilon net \unknown{} "
            "and every sequence has a convergent subsequence in the space.",
            "unsupported_command",
            r"Every compact metric space admits one finite epsilon net \unknown{} "
            "and every sequence has a convergent subsequence in the space.",
        ),
        (
            "Every compact metric space admits one finite epsilon net and "
            r"\begin{eqnarray}x&=&x\end{eqnarray} every sequence has a "
            "convergent subsequence in the space.",
            "unsupported_environment",
            "Every compact metric space admits one finite epsilon net and\n"
            "x&=&x\n every sequence has a convergent subsequence in the space.",
        ),
        (
            "Every compact metric space admits one finite epsilon net and "
            r"$x=\begin{cases}y\end{matrix}$ every sequence has a "
            "convergent subsequence in the space.",
            "malformed_environment",
            "Every compact metric space admits one finite epsilon net and "
            r"$x=\begin{cases}y\end{matrix}$ every sequence has a "
            "convergent subsequence in the space.",
        ),
    ],
    ids=("unsupported-command", "unsupported-environment", "malformed-environment"),
)
def test_real_best_effort_projection_can_replace_a_selected_partial_body(
    tmp_path: Path,
    source_body: str,
    diagnostic: str,
    expected_projection: str,
) -> None:
    (tmp_path / "paper.tex").write_text(
        "\\documentclass{article}\n"
        "\\newtheorem{lemma}{Lemma}\n"
        "\\begin{document}\n"
        f"\\begin{{lemma}}{source_body}\\end{{lemma}}\n"
        "\\end{document}\n",
        encoding="utf-8",
    )
    tex_result = extract_tex_directory(tmp_path)
    [statement] = tex_result.statements
    projection = tex_result.statement_display_projections[statement.tex_id]

    assert projection.status == "best_effort"
    assert projection.markdown == expected_projection
    assert diagnostic in {item.code for item in projection.diagnostics}

    partial = "Every compact metric space admits one finite epsilon net"
    result = reconcile_statements(
        [_llm(partial, 0, statement_type="Lemma")],
        markdown_text=partial,
        tex_result=tex_result,
        llm_spans={0: (0, len(partial))},
    )

    [repair] = result.body_repair_decisions
    assert repair.action == "replace_from_tex"
    assert repair.tex_projection_status == "best_effort"
    assert repair.final_tex_body == expected_projection
    assert result.statements[0]["statement"] == expected_projection
    assert result.statement_text_origins == ("tex",)


def test_linked_tex_repair_uses_internal_ocr_fragment_for_geometry() -> None:
    complete = (
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu "
        "nu xi omicron pi rho sigma tau upsilon"
    )
    fragment = "epsilon zeta eta theta iota kappa lambda mu nu"
    statement = _statement(0, complete, display_number="1")

    result = reconcile_statements(
        [_llm(fragment, 0)],
        markdown_text=fragment,
        tex_result=replace(
            _tex((statement,)),
            statement_display_projections={
                statement.tex_id: TexStatementDisplayProjection("rendered", complete)
            },
        ),
    )

    [repair] = result.body_repair_decisions
    assert repair.action == "replace_from_tex"
    assert result.statements[0]["statement"] == complete
    assert (repair.geometry_start_offset, repair.geometry_end_offset) == (
        0,
        len(fragment),
    )
    location = dict(result.statement_locations)[0]
    assert location.span == TextSpan(0, len(fragment))
    assert "approximate_tex_ocr_geometry" in location.location.anomalies


def test_partial_heading_recovers_missing_tex_statement_with_loose_geometry() -> None:
    complete = (
        "Every compact metric space admits a finite epsilon net and every "
        "sequence has a convergent subsequence with its limit in the space."
    )
    partial = "Every compact metric space admits a finite epsilon net"
    statement = _statement(0, complete, display_number="1")
    markdown = f"# Theorem 1\n{partial}"

    result = reconcile_statements(
        [],
        markdown_text=markdown,
        tex_result=replace(
            _tex((statement,)),
            statement_display_projections={
                statement.tex_id: TexStatementDisplayProjection("rendered", complete)
            },
        ),
    )

    assert result.statements[0]["statement"] == complete
    assert result.statement_text_origins == ("tex",)
    assert result.link_decisions[0].outcome == "unlinked"
    assert result.tex_to_final_index == ((0, 0),)
    location = dict(result.statement_locations)[0]
    assert location.span == TextSpan(markdown.index(partial), len(markdown))
    assert "approximate_tex_ocr_geometry" in location.location.anomalies


def test_missing_tex_statement_recovers_from_monotone_internal_fragment() -> None:
    first_body = "Every finite metric space is compact and complete."
    middle_body = (
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu "
        "nu xi omicron pi rho sigma tau upsilon"
    )
    middle_fragment = "epsilon zeta eta theta iota kappa lambda mu nu"
    last_body = "Every continuous image of a compact space is compact."
    first = _statement(0, first_body, display_number="1")
    middle = _statement(1, middle_body, display_number="2")
    last = _statement(2, last_body, display_number="3")
    markdown = f"{first_body}\n\n{middle_fragment}\n\n{last_body}"
    first_start = markdown.index(first_body)
    last_start = markdown.index(last_body)

    result = reconcile_statements(
        [_llm(first_body, 0), _llm(last_body, 1)],
        markdown_text=markdown,
        tex_result=replace(
            _tex((first, middle, last)),
            statement_display_projections={
                first.tex_id: TexStatementDisplayProjection("rendered", first_body),
                middle.tex_id: TexStatementDisplayProjection("rendered", middle_body),
                last.tex_id: TexStatementDisplayProjection("rendered", last_body),
            },
        ),
        llm_spans={
            0: (first_start, first_start + len(first_body)),
            1: (last_start, last_start + len(last_body)),
        },
    )

    assert [row["statement"] for row in result.statements] == [
        first_body,
        middle_body,
        last_body,
    ]
    assert result.statement_text_origins == ("llm", "tex", "llm")
    middle_location = dict(result.statement_locations)[1]
    fragment_start = markdown.index(middle_fragment)
    assert middle_location.span == TextSpan(
        fragment_start, fragment_start + len(middle_fragment)
    )
    assert "approximate_tex_ocr_geometry" in middle_location.location.anomalies


def test_fuzzy_proof_body_resolves_owner_after_structural_checks_fail() -> None:
    statement = _statement(0, "Every compact metric space is complete.")
    proof_text = (
        "Choose a Cauchy sequence and pass to a convergent subsequence. "
        "The Cauchy property forces the original sequence to converge to the "
        "same limit, which belongs to the metric space and proves completeness."
    )
    proof = _proof(0, proof_text, owner_id=None, status="unassociated")
    markdown = f"{statement.raw_tex}\n{proof_text}"

    result = reconcile_statements(
        [_llm(statement.raw_tex, 0, proof=proof_text)],
        markdown_text=markdown,
        tex_result=_tex((statement,), (proof,)),
        llm_spans={0: (0, len(statement.raw_tex))},
    )

    [decision] = result.proof_decisions
    assert decision.owner_tex_index == 0
    assert decision.ownership.claim_kind == "fuzzy_body"
    assert decision.ownership.method == "fuzzy_llm_proof_monotonic"
    assert decision.decision in {"attached", "already_complete"}


def test_fuzzy_proof_body_can_recover_an_unresolved_visible_owner_claim() -> None:
    statement = _statement(0, "Every compact metric space is complete.")
    proof_text = (
        "Choose a Cauchy sequence and pass to a convergent subsequence. "
        "The Cauchy property forces the entire sequence to share that limit, "
        "which lies in the metric space and establishes completeness."
    )
    proof = replace(
        _proof(0, proof_text, owner_id=None, status="unassociated"),
        ownership=ProofOwnershipResolution(
            status="failed",
            claim_kind="visible",
            failure="unresolved",
            raw_claim="Theorem 4.5",
            claim_type="theorem",
            claim_number="4.5",
        ),
    )
    markdown = f"{statement.raw_tex}\n{proof_text}"

    result = reconcile_statements(
        [_llm(statement.raw_tex, 0, proof=proof_text)],
        markdown_text=markdown,
        tex_result=_tex((statement,), (proof,)),
        llm_spans={0: (0, len(statement.raw_tex))},
    )

    [decision] = result.proof_decisions
    assert decision.owner_tex_index == 0
    assert decision.ownership.claim_kind == "visible"
    assert decision.ownership.claim_number == "4.5"
    assert decision.ownership.method == "fuzzy_llm_proof_monotonic"


def test_recovery_rejects_repeated_and_unanchored_tex_content() -> None:
    repeated = "Every finite-dimensional normed vector space is complete."
    repeated_result = reconcile_statements(
        [],
        markdown_text=f"# Theorem 1\n{repeated}",
        tex_result=_tex((_statement(0, repeated), _statement(1, repeated))),
        policy=ReconciliationPolicy(automatic_recovery_enabled=True),
    )
    assert [row.outcome for row in repeated_result.link_decisions] == [
        "unlinked",
        "unlinked",
    ]
    assert repeated_result.statements == ()

    absent = "Every compact Hausdorff space is normal."
    absent_result = reconcile_statements(
        [],
        markdown_text="# Introduction\nNo theorem statement appears here.",
        tex_result=_tex((_statement(0, absent),)),
        policy=ReconciliationPolicy(automatic_recovery_enabled=True),
    )
    assert absent_result.link_decisions[0].outcome == "unlinked"
    assert absent_result.statements == ()


def test_overlapping_recovery_claims_all_abstain() -> None:
    body = "Every continuous function on a compact set is uniformly continuous."
    similar = "Each continuous function on a compact set is uniformly continuous."
    policy = replace(
        ReconciliationPolicy(automatic_recovery_enabled=True),
        statement_location_gate=ContentGateThresholds(1, 0.70, 0.70, 0.70),
    )
    result = reconcile_statements(
        [],
        markdown_text=f"# Theorem 1\n{body}",
        tex_result=_tex((_statement(0, body), _statement(1, similar))),
        policy=policy,
    )
    assert [row.outcome for row in result.link_decisions] == [
        "unlinked",
        "unlinked",
    ]
    assert result.statements == ()


def test_prefix_span_is_not_used_as_canonical_safety_interval() -> None:
    text = "Every finite group of prime order is cyclic and has no nontrivial subgroup."
    prefix_end = text.index(" is cyclic")
    result = reconcile_statements(
        [_llm(text, 0)],
        markdown_text=text,
        tex_result=_tex((_statement(0, text),)),
        llm_spans={0: (0, prefix_end)},
    )
    assert result.link_decisions[0].outcome == "linked"
    assert result.statement_locations == ()
    assert any("not complete" in item for item in result.diagnostics)


def test_public_reconciler_uses_canonical_statement_span_validation() -> None:
    common = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen"
    statement = f"{common} abcdefghijklmnopqrstuvwxyz conclusion"
    ocr = f"{common} zyxwvutsrqponmlkjihgfedcba conclusion"
    validation = classify_statement_span_offsets(
        document_markdown=ocr,
        statement_text=statement,
        start=0,
        end=len(ocr),
    )
    assert validation.accepted is False

    result = reconcile_statements(
        [_llm(statement, 0)],
        markdown_text=ocr,
        tex_result=_tex((_statement(0, statement),)),
        llm_spans={0: (0, len(ocr))},
    )
    assert result.link_decisions[0].outcome == "linked"
    assert result.statement_locations == ()


def test_explicit_unresolved_proof_does_not_fall_back() -> None:
    statement = _statement(0, "Every compact metric space is complete.")
    proof = replace(
        _proof(
            0,
            "This follows from sequential compactness.",
            owner_id=None,
            title="Theorem 9",
            status="unassociated",
        ),
        ownership=ProofOwnershipResolution(
            status="failed",
            claim_kind="visible",
            failure="unresolved",
            raw_claim="Theorem 9",
            claim_type="theorem",
            claim_number="9",
        ),
    )
    result = reconcile_statements(
        [_llm(statement.raw_tex, 0)],
        markdown_text=statement.raw_tex,
        tex_result=_tex((statement,), (proof,)),
        llm_spans={0: (0, len(statement.raw_tex))},
    )
    assert result.proof_decisions[0].decision == "ambiguous"
    assert result.proof_decisions[0].owner_tex_index is None
    assert result.proof_decisions[0].ownership.failure == "unresolved"


@pytest.mark.parametrize("recovery_enabled", [False, True])
def test_2101_10467_unlabeled_number_pattern_resolves_from_matched_author_label(
    tmp_path: Path, recovery_enabled: bool
) -> None:
    (tmp_path / "paper.tex").write_text(
        r"""
\documentclass{article}
\newtheorem{thm}{Theorem}
\begin{document}
\begin{thm}The named earlier theorem.\end{thm}
\begin{thm}The adjacent theorem.\end{thm}
\begin{proof}[Proof of Theorem 3]
This proof explicitly names an unavailable visible number.
\end{proof}
\end{document}
""",
        encoding="utf-8",
    )
    tex_result = extract_tex_directory(tmp_path)
    proof = tex_result.proof_candidates[0]
    first, adjacent = tex_result.statements

    assert proof.ownership.raw_claim == "Theorem 3"
    assert proof.ownership.status == "failed"
    assert proof.ownership.claim_kind == "visible"
    assert proof.ownership.failure == "unresolved"
    assert proof.ownership.claim_type == "theorem"
    assert proof.ownership.claim_number == "3"
    assert proof.ownership.owner_statement_id is None
    assert proof.ownership.owner_statement_id != adjacent.tex_id

    markdown = f"{first.raw_tex}\n{adjacent.raw_tex}\n{proof.raw_tex}"
    adjacent_start = markdown.index(adjacent.raw_tex)
    result = reconcile_statements(
        [
            _llm(first.raw_tex, 0, author_label="3"),
            _llm(adjacent.raw_tex, 1, author_label="8"),
        ],
        markdown_text=markdown,
        tex_result=tex_result,
        llm_spans={
            0: (0, len(first.raw_tex)),
            1: (adjacent_start, adjacent_start + len(adjacent.raw_tex)),
        },
        policy=ReconciliationPolicy(automatic_recovery_enabled=recovery_enabled),
    )

    assert result.proof_decisions[0].decision == "attached"
    assert result.proof_decisions[0].owner_tex_index == 0
    assert result.proof_decisions[0].ownership.method == "matched_llm_author_label"


@pytest.mark.parametrize("recovery_enabled", [False, True])
def test_synthetic_proof_source_resolves_fixed_pdf_proof_end_to_end(
    recovery_enabled: bool,
) -> None:
    fixture_root = Path(__file__).parents[2] / "fixtures" / "reconciliation"
    fixture = json.loads(
        (fixture_root / "synthetic_proof_ownership_theorem3.json").read_text(
            encoding="utf-8"
        )
    )
    source_root = (
        Path(__file__).parents[2]
        / "fixtures"
        / "research_statement_compatibility"
        / "proof-ownership"
        / "source"
    )
    tex_result = extract_tex_directory(source_root)
    owner_tex_index = fixture["owner_tex_index"]
    owner = tex_result.statements[owner_tex_index]
    proof = next(
        candidate
        for candidate in tex_result.proof_candidates
        if candidate.title == "Proof of Theorem 3"
    )
    assert "prime tray $P$" in owner.raw_tex
    assert proof.ownership.status == "failed"
    assert proof.ownership.claim_kind == "visible"
    assert proof.ownership.claim_number == "3"

    markdown = fixture["markdown"]
    llm_span = tuple(fixture["llm_span"])
    proof_span = tuple(fixture["proof_span"])

    result = reconcile_statements(
        [FlattenedStatement.from_payload(fixture["llm_statement"])],
        markdown_text=markdown,
        tex_result=tex_result,
        llm_spans={0: llm_span},
        policy=ReconciliationPolicy(automatic_recovery_enabled=recovery_enabled),
    )

    decision = next(
        item for item in result.proof_decisions if item.proof_id == proof.proof_id
    )
    assert decision.decision == "attached"
    assert decision.owner_tex_index == owner_tex_index
    assert decision.ownership.status == "resolved"
    assert decision.ownership.method == "matched_llm_author_label"
    assert decision.ownership.claim_type == "theorem"
    assert decision.ownership.claim_number == "3"
    assert (decision.markdown_start_offset, decision.markdown_end_offset) == proof_span
    assert result.statements[0]["proof"] == markdown[slice(*proof_span)]
    assert sum(item.decision == "attached" for item in result.proof_decisions) == 1


@pytest.mark.parametrize("distinct_key", ["thm.owner", "Thm-Owner"])
def test_synthetic_proof_fixture_distinct_source_key_cannot_redirect_ownership(
    tmp_path: Path, distinct_key: str
) -> None:
    fixture_root = Path(__file__).parents[2] / "fixtures"
    fixture = json.loads(
        (
            fixture_root / "reconciliation" / "synthetic_proof_ownership_theorem3.json"
        ).read_text(encoding="utf-8")
    )
    source_path = (
        fixture_root
        / "research_statement_compatibility"
        / "proof-ownership"
        / "source"
        / "synthetic-proof-ownership.tex"
    )
    source = source_path.read_text(encoding="utf-8")
    statement_marker = "\\begin{thm}\nIf a violet token has a prime tray $P$, then $P$ has the mirror property."
    assert source.count(statement_marker) == 1
    source = source.replace(
        statement_marker,
        "\\begin{thm}\\label{Thm.Owner}\n"
        "If a violet token has a prime tray $P$, then $P$ has the mirror property.",
    )
    assert source.count("[Proof of Theorem 3]") == 1
    source = source.replace(
        "[Proof of Theorem 3]",
        rf"[Proof of Theorem~\ref{{{distinct_key}}}]",
    )
    (tmp_path / "synthetic-proof-ownership.tex").write_text(source, encoding="utf-8")

    tex_result = extract_tex_directory(tmp_path)
    owner = tex_result.statements[fixture["owner_tex_index"]]
    proof = next(
        candidate
        for candidate in tex_result.proof_candidates
        if candidate.title is not None and distinct_key in candidate.title
    )
    assert owner.source_labels == (SourceLabelKey("Thm.Owner"),)
    assert proof.ownership.status == "failed"
    assert proof.ownership.failure == "unresolved"
    assert proof.ownership.claim_labels == (SourceLabelKey(distinct_key),)

    result = reconcile_statements(
        [FlattenedStatement.from_payload(fixture["llm_statement"])],
        markdown_text=fixture["markdown"],
        tex_result=tex_result,
        llm_spans={0: tuple(fixture["llm_span"])},
    )
    decision = next(
        item for item in result.proof_decisions if item.proof_id == proof.proof_id
    )
    assert decision.decision == "ambiguous"
    assert decision.owner_tex_index is None
    assert sum(item.decision == "attached" for item in result.proof_decisions) == 0


def test_recovered_latex_label_is_not_visible_owner_evidence() -> None:
    statement = replace(
        _statement(0, "A recoverable theorem with no display number."),
        latex_label="3",
    )
    proof = replace(
        _proof(1, "An independently unavailable proof.", owner_id=None),
        ownership=ProofOwnershipResolution(
            status="failed",
            claim_kind="visible",
            failure="unresolved",
            raw_claim="Theorem 3",
            claim_type="theorem",
            claim_number="3",
        ),
    )
    markdown = statement.raw_tex

    disabled = reconcile_statements(
        [],
        markdown_text=markdown,
        tex_result=_tex((statement,), (proof,)),
        policy=ReconciliationPolicy(automatic_recovery_enabled=False),
    )
    enabled = reconcile_statements(
        [],
        markdown_text=markdown,
        tex_result=_tex((statement,), (proof,)),
        policy=ReconciliationPolicy(automatic_recovery_enabled=True),
    )

    assert disabled.proof_decisions[0].ownership.failure == "unresolved"
    assert enabled.proof_decisions[0].ownership.failure == "unresolved"
    assert disabled.proof_decisions[0].owner_tex_index is None
    assert enabled.proof_decisions[0].owner_tex_index is None
    assert enabled.statements[0]["author_label"] is None


def test_linked_tex_display_number_does_not_fill_missing_llm_author_label() -> None:
    statement = _statement(
        0,
        "An algorithm whose explicit caption number is two.",
        statement_type="algorithm",
        display_number="2",
    )

    result = reconcile_statements(
        [_llm(statement.raw_tex, 0, statement_type="Algorithm")],
        markdown_text=statement.raw_tex,
        tex_result=_tex((statement,)),
        llm_spans={0: (0, len(statement.raw_tex))},
    )

    assert result.statements[0]["type"] == "Algorithm"
    # Link identity cannot enrich non-body LLM metadata.
    assert result.statements[0]["author_label"] is None
    assert result.statements[0]["system_number"] == "1"


def test_structural_ocr_lead_in_does_not_fill_missing_llm_author_label() -> None:
    body = "Input: Execute the following explicitly captioned procedure."
    markdown = f"This procedure is formalized in Algorithm 2.\n\n{body}"
    start = markdown.index(body)

    result = reconcile_statements(
        [_llm(body, 0, statement_type="Algorithm")],
        markdown_text=markdown,
        tex_result=None,
        llm_spans={0: (start, len(markdown))},
    )

    # OCR evidence can repair a body, but cannot enrich non-body LLM metadata.
    assert result.statements[0]["author_label"] is None
    assert result.statements[0]["system_number"] == "1"


def test_structural_ocr_heading_does_not_fill_missing_llm_author_label() -> None:
    body = "Input: Execute the captioned procedure."
    markdown = f"**Algorithm 4 Identification procedure**\n\n{body}"
    start = markdown.index(body)

    result = reconcile_statements(
        [_llm(body, 0, statement_type="Algorithm")],
        markdown_text=markdown,
        tex_result=None,
        llm_spans={0: (start, len(markdown))},
    )

    # OCR evidence can repair a body, but cannot enrich non-body LLM metadata.
    assert result.statements[0]["author_label"] is None
    assert result.statements[0]["system_number"] == "1"


def test_bold_inline_body_does_not_fill_missing_llm_author_label() -> None:
    body = "Every input has a unique output."
    markdown = f"**Theorem 2. {body}**"
    start = markdown.index(body)

    result = reconcile_statements(
        [_llm(body, 0)],
        markdown_text=markdown,
        tex_result=None,
        llm_spans={0: (start, start + len(body))},
    )

    # OCR evidence can repair a body, but cannot enrich non-body LLM metadata.
    assert result.statements[0]["author_label"] is None
    assert result.statements[0]["system_number"] == "1"


def test_bold_heading_cannot_publish_a_partial_author_label() -> None:
    body = "Input: Execute the procedure without a declared number."
    markdown = f"**Algorithm 1st.** {body}"
    start = markdown.index(body)

    result = reconcile_statements(
        [_llm(body, 0, statement_type="Algorithm")],
        markdown_text=markdown,
        tex_result=None,
        llm_spans={0: (start, len(markdown))},
    )

    assert result.statements[0]["author_label"] is None


def test_rendered_heading_parse_does_not_fill_missing_llm_author_label() -> None:
    body = "Input: Execute the case-labeled procedure."
    markdown = f"# Algorithm a1\n{body}"
    start = markdown.index(body)
    location_index = build_ocr_location_index(markdown)
    candidates = structured_location_candidates(
        markdown,
        start=0,
        end=len(markdown),
        kind="statement",
        canonical_type="algorithm",
        display_number="A1",
        location_index=location_index,
    )

    result = reconcile_statements(
        [_llm(body, 0, statement_type="Algorithm")],
        markdown_text=markdown,
        tex_result=None,
        llm_spans={0: (start, len(markdown))},
    )

    assert len(candidates) == 1
    assert candidates[0].heading_label == "a1"
    # Location parsing is evidence only; body repair cannot enrich LLM metadata.
    assert result.statements[0]["author_label"] is None


def test_incidental_ocr_mention_does_not_infer_an_author_label() -> None:
    body = "Input: Execute an otherwise unlabeled procedure."
    markdown = f"We compare this with Algorithm 2.\n\n{body}"
    start = markdown.index(body)

    result = reconcile_statements(
        [_llm(body, 0, statement_type="Algorithm")],
        markdown_text=markdown,
        tex_result=None,
        llm_spans={0: (start, len(markdown))},
    )

    assert result.statements[0]["author_label"] is None
    assert result.statements[0]["system_number"] == "1"


def test_matched_llm_number_cannot_override_conflicting_tex_display_number() -> None:
    statement = _statement(
        0,
        "A theorem whose canonical display number is four.",
        display_number="4",
    )
    proof = replace(
        _proof(1, "A proof explicitly naming theorem three.", owner_id=None),
        ownership=ProofOwnershipResolution(
            status="failed",
            claim_kind="visible",
            failure="unresolved",
            raw_claim="Theorem 3",
            claim_type="theorem",
            claim_number="3",
        ),
    )
    markdown = f"{statement.raw_tex}\n{proof.raw_tex}"

    result = reconcile_statements(
        [_llm(statement.raw_tex, 0, author_label="3")],
        markdown_text=markdown,
        tex_result=_tex((statement,), (proof,)),
        llm_spans={0: (0, len(statement.raw_tex))},
    )

    decision = result.proof_decisions[0]
    assert decision.decision == "ambiguous"
    assert decision.owner_tex_index is None
    assert decision.ownership.status == "failed"
    assert decision.ownership.failure == "conflicting"
    assert decision.ownership.claim_number == "3"
    assert result.statements[0]["author_label"] == "3"
    assert result.statements[0]["system_number"] == "1"


@pytest.mark.parametrize(
    ("title", "expected_failure"),
    [
        (r"Proof of Theorem \cref{known,missing}", "conflicting"),
        (r"Proof of Theorem \ref{lemma:known}", "wrong_type"),
    ],
)
def test_partial_or_type_conflicting_explicit_claim_abstains(
    tmp_path: Path, title: str, expected_failure: str
) -> None:
    (tmp_path / "paper.tex").write_text(
        "\\documentclass{article}\n"
        "\\begin{document}\n"
        "\\begin{lemma}\\label{lemma:known}Known lemma.\\end{lemma}\n"
        f"\\begin{{proof}}[{title}]Claimed proof.\\end{{proof}}\n"
        "\\end{document}\n",
        encoding="utf-8",
    )

    tex_result = extract_tex_directory(tmp_path)
    proof = tex_result.proof_candidates[0]

    assert proof.ownership.raw_claim is not None
    assert proof.ownership.status == "failed"
    assert proof.ownership.failure == expected_failure
    assert proof.ownership.owner_statement_id is None


def test_extracted_visible_aux_number_resolves_across_intervening_statement(
    tmp_path: Path,
) -> None:
    (tmp_path / "paper.tex").write_text(
        r"""
\documentclass{article}
\newtheorem{thm}{Theorem}
\begin{document}
\begin{thm}\label{named}The named earlier theorem.\end{thm}
\begin{thm}\label{adjacent}The adjacent theorem.\end{thm}
\begin{proof}[Proof of Theorem 3]
This proof belongs to the named earlier theorem despite the intervening theorem.
\end{proof}
\end{document}
""",
        encoding="utf-8",
    )

    def compile_aux(_source_root: Path) -> AuxCompilationResult:
        return AuxCompilationResult(
            status="available",
            attempt_count=1,
            engine="fixture",
            label_to_display_number={"named": "3", "adjacent": "4"},
        )

    tex_result = extract_tex_directory(tmp_path, aux_compiler=compile_aux)
    proof = tex_result.proof_candidates[0]
    first, adjacent = tex_result.statements

    assert proof.ownership.owner_statement_id == first.tex_id
    assert proof.ownership.status == "resolved"
    assert proof.ownership.claim_kind == "visible"
    assert proof.ownership.method == "tex_visible"
    assert proof.ownership.claim_number == "3"

    markdown = f"{first.raw_tex}\n{adjacent.raw_tex}\n{proof.raw_tex}"
    adjacent_start = markdown.index(adjacent.raw_tex)
    result = reconcile_statements(
        [_llm(first.raw_tex, 0), _llm(adjacent.raw_tex, 1)],
        markdown_text=markdown,
        tex_result=tex_result,
        llm_spans={
            0: (0, len(first.raw_tex)),
            1: (adjacent_start, adjacent_start + len(adjacent.raw_tex)),
        },
    )

    assert result.proof_decisions[0].owner_tex_index == 0
    assert result.proof_decisions[0].decision == "attached"
