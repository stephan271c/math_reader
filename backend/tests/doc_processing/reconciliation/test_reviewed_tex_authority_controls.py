from __future__ import annotations

from pathlib import Path

import pytest

from doc_processing.reconciliation import reconcile_statements
from doc_processing.references.tex_overlay import (
    project_reconciled_tex_statement_reference_edges,
)
from doc_processing.tex_source import (
    AuxCompilationResult,
    AuxLabelMappingEvidence,
    extract_tex_directory,
)
from doc_processing.tex_source.rendered_text import (
    build_rendered_tex_matching_projection,
)
from tests.doc_processing.reconciliation.scenarios import (
    llm_statement,
    reconcile_with_part_scope,
)


def _aux(labels: dict[str, str]) -> AuxCompilationResult:
    return AuxCompilationResult(
        status="available",
        attempt_count=1,
        engine="pdflatex",
        label_to_display_number=labels,
        label_mapping_evidence={
            label: AuxLabelMappingEvidence(
                source_label=label,
                display_number=number,
                origin="fresh_success",
                aux_file="paper.aux",
                compile_target="paper.tex",
                engine="pdflatex",
                attempt_ordinal=1,
                internally_consistent=True,
            )
            for label, number in labels.items()
        },
    )


def _extract(tmp_path: Path, tex: str, labels: dict[str, str]):
    (tmp_path / "paper.tex").write_text(tex, encoding="utf-8")
    return extract_tex_directory(tmp_path, aux_compiler=lambda _root: _aux(labels))


@pytest.mark.parametrize(
    (
        "reviewed_id",
        "canonical_type",
        "source_environment",
        "display_type",
        "source_label",
        "aux_number",
        "ocr_number",
    ),
    [
        (
            "2012.40030:countexam5",
            "other",
            "counterexample",
            "Counterexample",
            "countexam5",
            "4.3",
            "4.6",
        ),
        (
            "2012.40035:prop4b.6",
            "proposition",
            "proposition",
            "Proposition",
            "prop4b.6",
            "3.6",
            "3.7",
        ),
    ],
    ids=["countexam5-keeps-counterexample-4.6", "prop4b.6-keeps-proposition-3.7"],
)
def test_reviewed_duplicate_aux_controls_retain_ocr_number(
    tmp_path: Path,
    reviewed_id: str,
    canonical_type: str,
    source_environment: str,
    display_type: str,
    source_label: str,
    aux_number: str,
    ocr_number: str,
) -> None:
    body = f"Reviewed identity control {reviewed_id} has stable unique matching tokens."
    duplicate_body = f"A second {reviewed_id} row makes the source key duplicate."
    source = _extract(
        tmp_path,
        rf"\newtheorem{{{source_environment}}}{{{display_type}}}"
        rf"\begin{{{source_environment}}}\label{{{source_label}}}{body}"
        rf"\end{{{source_environment}}}"
        rf"\begin{{{source_environment}}}\label{{{source_label}}}{duplicate_body}"
        rf"\end{{{source_environment}}}",
        {source_label: aux_number},
    )

    result = reconcile_statements(
        [
            llm_statement(
                body,
                0,
                statement_type=(
                    "Example" if canonical_type == "other" else display_type
                ),
                author_label=ocr_number,
            ),
            llm_statement(
                duplicate_body,
                1,
                statement_type=(
                    "Example" if canonical_type == "other" else display_type
                ),
                author_label="99",
            ),
        ],
        markdown_text=(
            f"{display_type} {ocr_number}. {body}\n{display_type} 99. {duplicate_body}"
        ),
        tex_result=source,
    )

    assert all(
        statement.number_authority.reason == "duplicate_or_colliding_label"
        for statement in source.statements
    )
    assert source.statements[0].number_authority.display_number == aux_number
    assert len(result.statements) == 2
    assert result.statements[0]["author_label"] == ocr_number
    assert result.tex_to_final_index == ()
    identity = result.statement_identity_decisions[0]
    assert identity.reason == "llm_only"
    assert identity.original_llm_author_label == ocr_number
    assert identity.tex_display_number is None


@pytest.mark.parametrize(
    ("source_label", "canonical_type", "display_type", "ocr_number"),
    [
        ("thm:666666", "theorem", "Theorem", "6.6"),
        (
            "exa:totally-dual-image-homomorphic",
            "example",
            "Example",
            "7.7",
        ),
        (
            "defn:weak-graceful-total-colorings",
            "definition",
            "Definition",
            "8.8",
        ),
    ],
    ids=["2012.40049-thm", "2012.40049-example", "2012.40049-definition"],
)
def test_2106_15254_exact_safe_duplicate_keys_remain_untrusted(
    tmp_path: Path,
    source_label: str,
    canonical_type: str,
    display_type: str,
    ocr_number: str,
) -> None:
    body = f"Reviewed duplicate key {source_label} has stable unique matching tokens."
    second = f"A second reviewed duplicate {source_label} has separate stable tokens."
    source = _extract(
        tmp_path,
        rf"\begin{{{canonical_type}}}\label{{{source_label}}}{body}"
        rf"\end{{{canonical_type}}}"
        rf"\begin{{{canonical_type}}}\label{{{source_label}}}{second}"
        rf"\end{{{canonical_type}}}",
        {source_label: "3.6"},
    )

    result = reconcile_statements(
        [
            llm_statement(
                body,
                0,
                statement_type=display_type,
                author_label=ocr_number,
            ),
            llm_statement(second, 1, statement_type=display_type, author_label="99"),
        ],
        markdown_text=f"{display_type} {ocr_number}. {body}\n{display_type} 99. {second}",
        tex_result=source,
    )

    assert all(
        row.number_authority.reason == "duplicate_or_colliding_label"
        for row in source.statements
    )
    assert result.statements[0]["author_label"] == ocr_number
    assert result.statement_identity_decisions[0].reason == "llm_only"


def test_2407_07701_reviewed_theorem_48_correction_has_one_final_row(
    tmp_path: Path,
) -> None:
    body = "Reviewed theorem forty eight has enough stable tokens for exact matching."
    source = _extract(
        tmp_path,
        rf"\begin{{theorem}}\label{{reviewed:48}}{body}\end{{theorem}}",
        {"reviewed:48": "48"},
    )

    result = reconcile_statements(
        [llm_statement(body, 0, statement_type="Theorem", author_label="46")],
        markdown_text=f"# Theorem 48\n{body}",
        tex_result=source,
    )

    assert len(result.statements) == 1
    assert result.statements[0]["type"] == "Theorem"
    assert result.statements[0]["author_label"] == "48"
    assert result.statements[0]["system_number"] == "1"
    assert result.tex_to_final_index == ((0, 0),)
    [identity] = result.statement_identity_decisions
    assert identity.action == "corrected_label"
    assert identity.original_llm_author_label == "46"
    assert identity.ocr_heading_label == "48"


@pytest.mark.parametrize("number", ["2.6", "2.7"])
def test_reviewed_ocr_punctuation_does_not_fuse_body_opening_one(
    tmp_path: Path,
    number: str,
) -> None:
    body = "1 is a body-opening numeral and not part of the author label."
    source = _extract(
        tmp_path,
        rf"\begin{{theorem}}\label{{reviewed:number}}{body}\end{{theorem}}",
        {"reviewed:number": number},
    )

    result = reconcile_statements(
        [llm_statement(body, 0, statement_type="Theorem", author_label=number)],
        markdown_text=f"Theorem {number}. {body}",
        tex_result=source,
    )

    [identity] = result.statement_identity_decisions
    assert identity.ocr_heading_label == number
    assert result.statements[0]["author_label"] == number


def test_corrected_identity_keeps_exact_proof_and_reference_coherent(
    tmp_path: Path,
) -> None:
    owner_body = (
        "The reviewed owner has stable tokens for deterministic exact matching."
    )
    target_body = (
        "The reviewed dependency has separate stable tokens for exact matching."
    )
    proof_body = "Independent compactness supplies the complete reviewed proof body."
    source = _extract(
        tmp_path,
        rf"\begin{{theorem}}\label{{owner:48}}{owner_body}\end{{theorem}}"
        rf"\begin{{lemma}}\label{{target:12}}{target_body}\end{{lemma}}"
        rf"Detached source prose."
        rf"\begin{{proof}}[Proof of Theorem~\ref{{owner:48}}]"
        rf"{proof_body} By Lemma~\ref{{target:12}}.\end{{proof}}",
        {"owner:48": "48", "target:12": "12"},
    )
    owner, target = source.statements
    proof = source.proof_candidates[0]
    rendered_proof = build_rendered_tex_matching_projection(source).proof_text(proof)
    markdown = (
        f"# Theorem 48\n{owner_body}\n# Lemma 12\n{target_body}\n{rendered_proof}"
    )

    reconciliation = reconcile_with_part_scope(
        [
            llm_statement(owner_body, 0, statement_type="Lemma", author_label="46"),
            llm_statement(target_body, 1, statement_type="Lemma", author_label="12"),
        ],
        markdown_text=markdown,
        tex_result=source,
    )
    projection = project_reconciled_tex_statement_reference_edges(
        reconciliation.statements,
        tex_result=source,
        reconciliation=reconciliation,
    )

    assert len(reconciliation.statements) == 2
    assert reconciliation.tex_to_final_index == ((0, 0), (1, 1))
    assert reconciliation.statements[0]["type"] == "Theorem"
    assert reconciliation.statements[0]["author_label"] == "48"
    assert reconciliation.statement_identity_decisions[0].action == (
        "corrected_type_and_label"
    )
    [proof_decision] = reconciliation.proof_decisions
    assert proof_decision.owner_tex_index == 0
    assert proof_decision.decision == "attached"
    assert proof_decision.ownership_method == "exact_source_label"
    edge_decision = next(
        decision for decision in projection.decisions if decision.target_tex_index == 1
    )
    assert edge_decision.decision == "projected"
    assert edge_decision.source_final_index == 0
    assert edge_decision.target_final_index == 1
    [forward] = projection.statements[0]["references"]
    [inverse] = projection.statements[1]["used_by"]
    assert forward["tex_edge_identity"] == inverse["references"][0]["tex_edge_identity"]
