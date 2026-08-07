from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from doc_processing.reconciliation import reconcile_statements
from doc_processing.references.prepared_tex_references import prepare_tex_reference_view
from doc_processing.tex_source.contracts import (
    AuxCompilationResult,
    AuxLabelMappingEvidence,
    TexDisplayDiagnostic,
    TexSourceDiagnostic,
    TexStatementDisplayProjection,
    TexStatementNumberAuthority,
)
from doc_processing.tex_source.extraction import extract_tex_directory
from tests.doc_processing.reconciliation.scenarios import (
    llm_statement,
    source_span,
    tex_result,
    tex_statement,
)


BODY = "Every compact admissible source statement has enough distinct matching tokens."


@pytest.mark.parametrize(
    ("canonical_type", "environment", "mapping"),
    [
        ("theorem", "theorem", "exact"),
        ("proposition", "prop", "alias"),
        ("other", "counterexample", "neutral"),
    ],
)
def test_exact_alias_and_neutral_types_pass_one_render_gate(
    canonical_type: str,
    environment: str,
    mapping: str,
) -> None:
    statement = tex_statement(
        0,
        BODY,
        statement_type=canonical_type,
        source_environment=environment,
    )

    result = reconcile_statements(
        [],
        markdown_text=BODY,
        tex_result=tex_result((statement,)),
    )

    [admission] = result.render_admission_decisions
    assert admission.status == "usable"
    assert statement.type_mapping == mapping
    assert result.statements[0]["type"] == canonical_type.title()


@pytest.mark.parametrize(
    ("mutation", "reason"),
    [
        ("wrong_root", "untrusted_root"),
        ("unused_branch", "unexecuted_occurrence"),
        ("ambiguous_occurrence", "unexecuted_occurrence"),
        ("malformed_environment", "ambiguous_environment"),
        ("truncated", "untrusted_root"),
        ("best_effort", "projection_not_exact"),
        ("unrenderable", "projection_not_exact"),
    ],
)
def test_untrusted_or_inexact_tex_row_is_wholly_ignored(
    mutation: str,
    reason: str,
) -> None:
    statement = tex_statement(0, BODY)
    extraction = tex_result((statement,))
    if mutation in {"unused_branch", "ambiguous_occurrence"}:
        statement = replace(statement, document_position=None)
        extraction = tex_result((statement,))
    elif mutation == "malformed_environment":
        statement = replace(statement, environment_span=None)
        extraction = tex_result((statement,))
    elif mutation in {"wrong_root", "truncated"}:
        code = "root_fallback" if mutation == "wrong_root" else "diagnostics_truncated"
        extraction = replace(
            extraction,
            diagnostics=(TexSourceDiagnostic(code=code, message=mutation),),
        )
    elif mutation in {"best_effort", "unrenderable"}:
        projection = TexStatementDisplayProjection(
            status="best_effort" if mutation == "best_effort" else "abstained",
            markdown=BODY if mutation == "best_effort" else None,
            diagnostics=(TexDisplayDiagnostic(mutation, mutation),),
        )
        extraction = replace(
            extraction,
            statement_display_projections={statement.tex_id: projection},
        )

    result = reconcile_statements(
        [llm_statement(BODY, 0, statement_type="Observation", author_label="L")],
        markdown_text=BODY,
        tex_result=extraction,
        llm_spans={0: (0, len(BODY))},
    )

    [admission] = result.render_admission_decisions
    assert (admission.status, admission.reason) == ("ignored", reason)
    assert result.tex_to_final_index == ()
    assert result.statements[0]["type"] == "Observation"
    assert result.statements[0]["author_label"] == "L"


def _unknown_number_authority(reason: str) -> TexStatementNumberAuthority:
    label = "thm:0"
    span = source_span(0)
    common = {
        "authoritative": False,
        "reason": reason,
        "label_role": "primary",
        "source_label": label,
        "source_span": span,
        "active_definition_count": 1,
    }
    if reason == "duplicate_or_colliding_label":
        return TexStatementNumberAuthority(**common | {"active_definition_count": 2})
    if reason == "retained_source":
        return TexStatementNumberAuthority(
            **common,
            mapping_origin="retained_source",
            aux_file="paper.aux",
        )
    if reason == "degraded_compile":
        return TexStatementNumberAuthority(
            **common,
            mapping_origin="degraded_attempt",
            aux_file="paper.aux",
            compile_target="paper.tex",
            engine="fixture",
            attempt_ordinal=1,
        )
    if reason in {"noncanonical_number", "inconsistent_mapping"}:
        return TexStatementNumberAuthority(
            **common,
            display_number="1--2",
            mapping_origin="fresh_success",
            aux_file="paper.aux",
            compile_target="paper.tex",
            engine="fixture",
            attempt_ordinal=1,
        )
    return TexStatementNumberAuthority(**common)


@pytest.mark.parametrize(
    "reason",
    [
        "missing_mapping",
        "duplicate_or_colliding_label",
        "retained_source",
        "degraded_compile",
        "noncanonical_number",
        "inconsistent_mapping",
    ],
)
def test_number_defects_preserve_render_usable_row_as_unknown(reason: str) -> None:
    statement = replace(
        tex_statement(0, BODY),
        number_authority=_unknown_number_authority(reason),
    )

    result = reconcile_statements(
        [], markdown_text=BODY, tex_result=tex_result((statement,))
    )

    [admission] = result.render_admission_decisions
    assert admission.status == "usable"
    assert admission.author_number.state == "unknown"
    assert result.statements[0]["author_label"] is None


def test_number_states_publish_known_unnumbered_and_unknown_mechanically() -> None:
    known = tex_statement(0, BODY, display_number="4.2")
    known_result = reconcile_statements(
        [llm_statement(BODY, 0, author_label="LLM")],
        markdown_text=BODY,
        tex_result=tex_result((known,)),
        llm_spans={0: (0, len(BODY))},
    )
    assert known_result.render_admission_decisions[0].author_number.state == "known"
    assert known_result.statements[0]["author_label"] == "4.2"

    unnumbered = replace(
        tex_statement(0, BODY, source_numbering="unnumbered"),
        latex_label=None,
        number_authority=TexStatementNumberAuthority(
            authoritative=False,
            reason="unnumbered",
            label_role="none",
        ),
    )
    unnumbered_result = reconcile_statements(
        [llm_statement(BODY, 0, author_label="LLM")],
        markdown_text=BODY,
        tex_result=tex_result((unnumbered,)),
        llm_spans={0: (0, len(BODY))},
    )
    assert (
        unnumbered_result.render_admission_decisions[0].author_number.state
        == "unnumbered"
    )
    assert unnumbered_result.statements[0]["author_label"] is None

    unknown = replace(
        tex_statement(0, BODY),
        latex_label=None,
        number_authority=TexStatementNumberAuthority(
            authoritative=False,
            reason="unlabeled",
            label_role="none",
        ),
    )
    paired = reconcile_statements(
        [llm_statement(BODY, 0, author_label="LLM")],
        markdown_text=BODY,
        tex_result=tex_result((unknown,)),
        llm_spans={0: (0, len(BODY))},
    )
    standalone = reconcile_statements(
        [], markdown_text=BODY, tex_result=tex_result((unknown,))
    )
    assert paired.render_admission_decisions[0].author_number.state == "unknown"
    assert paired.statements[0]["author_label"] == "LLM"
    assert standalone.statements[0]["author_label"] is None


def test_good_tex_with_failed_markdown_alignment_retains_null_geometry() -> None:
    statement = tex_statement(0, BODY, statement_type="definition")

    result = reconcile_statements(
        [],
        markdown_text="A completely unrelated OCR document.",
        tex_result=tex_result((statement,)),
    )

    assert len(result.statements) == 1
    assert result.statements[0]["statement"] == BODY
    assert result.statement_text_origins == ("tex",)
    assert result.statement_locations == ()
    assert result.fragment_decisions[0].has_markdown is False


def test_real_starred_declaration_is_positively_unnumbered(tmp_path: Path) -> None:
    (tmp_path / "paper.tex").write_text(
        r"\documentclass{article}"
        r"\newtheorem*{note}{Note}"
        r"\begin{document}"
        rf"\begin{{note}}{BODY}\end{{note}}"
        r"\end{document}",
        encoding="utf-8",
    )

    extraction = extract_tex_directory(tmp_path)
    [statement] = extraction.statements
    result = reconcile_statements([], markdown_text=BODY, tex_result=extraction)

    assert statement.source_numbering == "unnumbered"
    assert statement.number_authority.reason == "unnumbered"
    assert result.render_admission_decisions[0].author_number.state == "unnumbered"
    assert result.statements[0]["author_label"] is None


def test_real_unlabeled_numbered_declaration_remains_unknown(tmp_path: Path) -> None:
    (tmp_path / "paper.tex").write_text(
        r"\documentclass{article}"
        r"\newtheorem{theorem}{Theorem}"
        r"\begin{document}"
        rf"\begin{{theorem}}{BODY}\end{{theorem}}"
        r"\end{document}",
        encoding="utf-8",
    )

    extraction = extract_tex_directory(tmp_path)
    [statement] = extraction.statements
    result = reconcile_statements([], markdown_text=BODY, tex_result=extraction)

    assert statement.source_numbering == "numbered"
    assert statement.number_authority.reason == "unlabeled"
    assert result.render_admission_decisions[0].author_number.state == "unknown"


def test_registry_name_without_executed_declaration_is_not_admissible(
    tmp_path: Path,
) -> None:
    (tmp_path / "paper.tex").write_text(
        r"\documentclass{article}"
        r"\begin{document}"
        rf"\begin{{theorem}}{BODY}\end{{theorem}}"
        r"\end{document}",
        encoding="utf-8",
    )

    extraction = extract_tex_directory(tmp_path)
    result = reconcile_statements([], markdown_text=BODY, tex_result=extraction)

    assert result.render_admission_decisions[0].status == "ignored"
    assert result.render_admission_decisions[0].reason == "unsupported_type_mapping"


def test_literal_true_and_false_branches_have_distinct_render_admission(
    tmp_path: Path,
) -> None:
    true_body = "The literal true branch is visibly executed in the selected document."
    false_body = "The literal false branch is not executed in the selected document."
    (tmp_path / "paper.tex").write_text(
        r"\documentclass{article}"
        r"\newtheorem{theorem}{Theorem}"
        r"\begin{document}"
        rf"\iftrue\begin{{theorem}}{true_body}\end{{theorem}}\fi"
        rf"\iffalse\begin{{theorem}}{false_body}\end{{theorem}}\fi"
        r"\end{document}",
        encoding="utf-8",
    )

    extraction = extract_tex_directory(tmp_path)
    assert len(extraction.statements) == 2
    result = reconcile_statements([], markdown_text=true_body, tex_result=extraction)

    assert [row.status for row in result.render_admission_decisions] == [
        "usable",
        "ignored",
    ]
    assert result.render_admission_decisions[1].reason == "projection_not_exact"
    assert len(result.statements) == 1
    assert result.statements[0]["statement"] == true_body


@pytest.mark.parametrize(
    "dependency",
    [r"\input{missing}", r"\input{\dynamic}", r"\input{../outside}"],
)
def test_unresolved_source_dependencies_reject_real_extraction(
    tmp_path: Path,
    dependency: str,
) -> None:
    (tmp_path / "paper.tex").write_text(
        r"\documentclass{article}"
        r"\newtheorem{theorem}{Theorem}"
        r"\begin{document}"
        + dependency
        + rf"\begin{{theorem}}{BODY}\end{{theorem}}"
        + r"\end{document}",
        encoding="utf-8",
    )

    extraction = extract_tex_directory(tmp_path)
    result = reconcile_statements([], markdown_text=BODY, tex_result=extraction)

    assert result.render_admission_decisions[0].status == "ignored"
    assert result.render_admission_decisions[0].reason == "untrusted_root"
    assert result.statements == ()


def test_external_system_package_does_not_make_source_root_ambiguous(
    tmp_path: Path,
) -> None:
    (tmp_path / "paper.tex").write_text(
        r"\documentclass{article}"
        r"\usepackage{amsmath}"
        r"\newtheorem{theorem}{Theorem}"
        r"\begin{document}"
        rf"\begin{{theorem}}{BODY}\end{{theorem}}"
        r"\end{document}",
        encoding="utf-8",
    )

    extraction = extract_tex_directory(tmp_path)
    result = reconcile_statements([], markdown_text=BODY, tex_result=extraction)

    assert any(
        diagnostic.code == "package_dependency_external"
        for diagnostic in extraction.diagnostics
    )
    assert result.render_admission_decisions[0].status == "usable"


def test_multiple_complete_document_roots_reject_real_extraction(
    tmp_path: Path,
) -> None:
    for name, body in (("alpha.tex", BODY), ("beta.tex", "A different theorem body.")):
        (tmp_path / name).write_text(
            r"\documentclass{article}"
            r"\newtheorem{theorem}{Theorem}"
            rf"\begin{{document}}\begin{{theorem}}{body}\end{{theorem}}\end{{document}}",
            encoding="utf-8",
        )

    extraction = extract_tex_directory(tmp_path)
    result = reconcile_statements([], markdown_text=BODY, tex_result=extraction)

    assert any(
        diagnostic.code == "ambiguous_document_root"
        for diagnostic in extraction.diagnostics
    )
    assert all(row.status == "ignored" for row in result.render_admission_decisions)
    assert result.statements == ()


def test_inactive_theorem_declaration_cannot_authorize_statement_type(
    tmp_path: Path,
) -> None:
    (tmp_path / "paper.tex").write_text(
        r"\documentclass{article}"
        r"\iffalse\newtheorem{ghost}{Definition}\fi"
        r"\begin{document}"
        rf"\begin{{ghost}}{BODY}\end{{ghost}}"
        r"\end{document}",
        encoding="utf-8",
    )

    extraction = extract_tex_directory(tmp_path)

    assert extraction.statements == ()


def test_inactive_conditional_include_cannot_authorize_statement_type(
    tmp_path: Path,
) -> None:
    (tmp_path / "defs.tex").write_text(
        r"\newtheorem{ghost}{Definition}", encoding="utf-8"
    )
    (tmp_path / "paper.tex").write_text(
        r"\documentclass{article}"
        r"\iffalse\input{defs}\fi"
        r"\begin{document}"
        rf"\begin{{ghost}}{BODY}\end{{ghost}}"
        r"\end{document}",
        encoding="utf-8",
    )

    extraction = extract_tex_directory(tmp_path)

    assert extraction.statements == ()
    assert any(
        diagnostic.code == "dependency_conditional_path"
        for diagnostic in extraction.diagnostics
    )


def test_inactive_conditional_include_does_not_poison_active_statement(
    tmp_path: Path,
) -> None:
    (tmp_path / "defs.tex").write_text(
        r"\newtheorem{ghost}{Definition}", encoding="utf-8"
    )
    (tmp_path / "paper.tex").write_text(
        r"\documentclass{article}"
        r"\newtheorem{theorem}{Theorem}"
        r"\iffalse\input{defs}\fi"
        r"\begin{document}"
        rf"\begin{{theorem}}{BODY}\end{{theorem}}"
        r"\end{document}",
        encoding="utf-8",
    )

    extraction = extract_tex_directory(tmp_path)
    result = reconcile_statements([], markdown_text=BODY, tex_result=extraction)

    assert result.render_admission_decisions[0].status == "usable"


def test_forward_theorem_declaration_cannot_authorize_prior_occurrence(
    tmp_path: Path,
) -> None:
    (tmp_path / "paper.tex").write_text(
        r"\documentclass{article}"
        r"\begin{document}"
        rf"\begin{{ghost}}{BODY}\end{{ghost}}"
        r"\newtheorem{ghost}{Definition}"
        r"\end{document}",
        encoding="utf-8",
    )

    extraction = extract_tex_directory(tmp_path)
    result = reconcile_statements([], markdown_text=BODY, tex_result=extraction)

    assert result.render_admission_decisions[0].status == "ignored"
    assert result.render_admission_decisions[0].reason == "unsupported_type_mapping"


def test_malformed_theorem_declaration_rejects_real_extraction_row(
    tmp_path: Path,
) -> None:
    (tmp_path / "paper.tex").write_text(
        r"\documentclass{article}"
        r"\newtheorem{theorem}"
        r"\begin{document}"
        rf"\begin{{theorem}}{BODY}\end{{theorem}}"
        r"\end{document}",
        encoding="utf-8",
    )

    extraction = extract_tex_directory(tmp_path)
    result = reconcile_statements([], markdown_text=BODY, tex_result=extraction)

    assert extraction.unsupported_statement_declaration_count == 1
    assert result.render_admission_decisions[0].status == "ignored"
    assert result.render_admission_decisions[0].reason == "unsupported_type_mapping"


def test_dynamic_theorem_title_cannot_authorize_real_extraction_row(
    tmp_path: Path,
) -> None:
    (tmp_path / "paper.tex").write_text(
        r"\documentclass{article}"
        r"\newcommand{\heading}{Theorem}"
        r"\newtheorem{theorem}{\heading}"
        r"\begin{document}"
        r"\begin{theorem}Dynamic declarations cannot grant TeX authority.\end{theorem}"
        r"\end{document}",
        encoding="utf-8",
    )

    extraction = extract_tex_directory(tmp_path)
    [statement] = extraction.statements
    result = reconcile_statements([], markdown_text="", tex_result=extraction)

    assert extraction.unsupported_statement_declaration_count == 1
    assert statement.type_declaration_origin == "registry"
    assert result.render_admission_decisions[0].status == "ignored"
    assert result.render_admission_decisions[0].reason == "unsupported_type_mapping"


def test_unsupported_declaration_does_not_poison_unrelated_exact_statement(
    tmp_path: Path,
) -> None:
    proof_body = "The exact proof follows from compactness and finite intersection."
    (tmp_path / "paper.tex").write_text(
        r"\documentclass{article}"
        r"\newtheorem{lemma}{Lemma}"
        r"\newtheorem{theorem}"
        r"\begin{document}"
        r"\begin{lemma}\label{lem:good}"
        r"Every compact source has a convergent subnet; see Lemma~\ref{lem:good}."
        r"\end{lemma}"
        rf"\begin{{proof}}{proof_body}\end{{proof}}"
        r"\begin{theorem}Malformed declaration cannot authorize this row.\end{theorem}"
        r"\end{document}",
        encoding="utf-8",
    )
    evidence = AuxLabelMappingEvidence(
        source_label="lem:good",
        display_number="1",
        origin="fresh_success",
        aux_file="paper.aux",
        compile_target="paper.tex",
        engine="fixture",
        attempt_ordinal=1,
    )

    extraction = extract_tex_directory(
        tmp_path,
        aux_compiler=lambda _root: AuxCompilationResult(
            status="available",
            attempt_count=1,
            engine="fixture",
            label_to_display_number={"lem:good": "1"},
            label_mapping_evidence={"lem:good": evidence},
        ),
    )
    good = next(
        statement
        for statement in extraction.statements
        if statement.environment_name == "lemma"
    )
    affected = next(
        statement
        for statement in extraction.statements
        if statement.environment_name == "theorem"
    )
    good_projection = extraction.statement_display_projections[good.tex_id].markdown
    [proof] = extraction.proof_candidates
    proof_projection = extraction.proof_display_projections[proof.proof_id].markdown
    assert good_projection is not None
    assert proof_projection is not None
    markdown = f"{good_projection}\n\n{proof_projection}"

    result = reconcile_statements([], markdown_text=markdown, tex_result=extraction)
    admissions = {row.tex_id: row for row in result.render_admission_decisions}

    assert extraction.unsupported_statement_declaration_count == 1
    assert any(
        diagnostic.code == "unsupported_statement_declaration_syntax"
        for diagnostic in extraction.diagnostics
    )
    assert good.type_declaration_origin == "explicit"
    assert affected.type_declaration_origin == "registry"
    assert admissions[good.tex_id].status == "usable"
    assert (admissions[affected.tex_id].status, admissions[affected.tex_id].reason) == (
        "ignored",
        "unsupported_type_mapping",
    )
    assert len(result.statements) == 1
    assert result.statements[0]["type"] == "Lemma"
    assert result.statements[0]["proof"] == proof_projection
    assert result.proof_admission_decisions[0].status == "usable"
    assert result.canonical_proof_decisions[0].origin == "ocr_from_tex"

    [mention] = extraction.reference_mentions
    assert mention.owner_id == good.tex_id
    assert mention.resolution_status == "linked"
    view = prepare_tex_reference_view(
        tex_result=extraction,
        reconciliation=result,
    )
    assert view.final_index_by_tex_index == {0: 0}


def test_unresolved_visible_occurrence_title_rejects_render_admission(
    tmp_path: Path,
) -> None:
    (tmp_path / "paper.tex").write_text(
        r"\documentclass{article}"
        r"\newtheorem{theorem}{Theorem}"
        r"\begin{document}"
        rf"\begin{{theorem}}[Key case]{BODY}\end{{theorem}}"
        r"\end{document}",
        encoding="utf-8",
    )

    extraction = extract_tex_directory(tmp_path)
    [statement] = extraction.statements
    result = reconcile_statements([], markdown_text=BODY, tex_result=extraction)

    assert statement.occurrence_title == "Key case"
    assert extraction.statement_display_projections[statement.tex_id].status == (
        "best_effort"
    )
    assert result.render_admission_decisions[0].status == "ignored"
    assert result.render_admission_decisions[0].reason == "projection_not_exact"


def test_retained_aux_reference_cannot_make_visible_projection_admissible(
    tmp_path: Path,
) -> None:
    (tmp_path / "paper.tex").write_text(
        r"\documentclass{article}"
        r"\newtheorem{theorem}{Theorem}"
        r"\begin{document}"
        r"\begin{equation}x=1\label{eq:key}\end{equation}"
        r"\begin{theorem}Use \ref{eq:key} in this exact visible statement.\end{theorem}"
        r"\end{document}",
        encoding="utf-8",
    )

    def retained_aux(_source_root: Path) -> AuxCompilationResult:
        evidence = AuxLabelMappingEvidence(
            source_label="eq:key",
            display_number="1",
            origin="retained_source",
            aux_file="paper.aux",
        )
        return AuxCompilationResult(
            status="available",
            attempt_count=1,
            label_to_display_number={"eq:key": "1"},
            label_mapping_evidence={"eq:key": evidence},
        )

    extraction = extract_tex_directory(tmp_path, aux_compiler=retained_aux)
    [statement] = extraction.statements
    assert extraction.statement_display_projections[statement.tex_id].status == (
        "rendered"
    )

    result = reconcile_statements(
        [],
        markdown_text="Use 1 in this exact visible statement.",
        tex_result=extraction,
    )

    assert result.render_admission_decisions[0].status == "ignored"
    assert result.render_admission_decisions[0].reason == "projection_not_exact"
