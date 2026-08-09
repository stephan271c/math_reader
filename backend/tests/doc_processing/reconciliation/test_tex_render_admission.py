from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from doc_processing.reconciliation import reconcile_statements
from doc_processing.references.prepared_tex_references import prepare_tex_reference_view
from doc_processing.tex_source.contracts import (
    TexCompilationArtifacts,
    TexDisplayDiagnostic,
    TexSourceDiagnostic,
    TexStatementDisplayProjection,
)
from doc_processing.tex_source.extraction import extract_tex_directory
from doc_processing.tex_source.source_graph import select_source_graph
from tests.doc_processing.reconciliation.scenarios import (
    llm_statement,
    tex_result,
    tex_statement,
)


BODY = "Every compact admissible source statement has enough distinct matching tokens."


def _trusted_extract(
    source_root: Path,
    *,
    compilation: TexCompilationArtifacts | None = None,
):
    static_graph = select_source_graph(source_root)
    assert static_graph is not None
    artifacts = replace(
        compilation or TexCompilationArtifacts(),
        traced_root=static_graph.selected_root,
        traced_inputs=static_graph.source_occurrences,
    )
    return extract_tex_directory(
        source_root,
        aux_compiler=lambda _root: artifacts,
    )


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
        ("unused_branch", "unexecuted_occurrence"),
        ("ambiguous_occurrence", "unexecuted_occurrence"),
        ("malformed_environment", "ambiguous_environment"),
        ("best_effort", "projection_not_exact"),
        ("unrenderable", "projection_not_exact"),
    ],
)
def test_inexact_tex_row_is_wholly_ignored(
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


@pytest.mark.parametrize(
    "diagnostic_code",
    ["root_fallback", "ambiguous_document_root", "diagnostics_truncated"],
)
def test_source_diagnostics_do_not_suppress_an_exact_positioned_row(
    diagnostic_code: str,
) -> None:
    statement = tex_statement(0, BODY)
    extraction = replace(
        tex_result((statement,)),
        diagnostics=(
            TexSourceDiagnostic(code=diagnostic_code, message="bounded diagnostic"),
        ),
    )

    result = reconcile_statements([], markdown_text=BODY, tex_result=extraction)

    [admission] = result.render_admission_decisions
    assert (admission.status, admission.reason) == ("usable", "usable")
    assert result.statements[0]["statement"] == BODY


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

    unsafe = tex_statement(0, BODY, display_number=r"\evil{payload}")
    unsafe_result = reconcile_statements(
        [llm_statement(BODY, 0, author_label="LLM")],
        markdown_text=BODY,
        tex_result=tex_result((unsafe,)),
        llm_spans={0: (0, len(BODY))},
    )
    assert unsafe_result.render_admission_decisions[0].author_number.state == "unknown"
    assert unsafe_result.statements[0]["author_label"] == "LLM"

    unnumbered = replace(
        tex_statement(0, BODY, source_numbering="unnumbered"),
        latex_label=None,
        source_labels=(),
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
        source_labels=(),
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

    extraction = _trusted_extract(tmp_path)
    [statement] = extraction.statements
    result = reconcile_statements([], markdown_text=BODY, tex_result=extraction)

    assert statement.source_numbering == "unnumbered"
    assert statement.display_number is None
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

    extraction = _trusted_extract(tmp_path)
    [statement] = extraction.statements
    result = reconcile_statements([], markdown_text=BODY, tex_result=extraction)

    assert statement.source_numbering == "numbered"
    assert statement.display_number is None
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

    extraction = _trusted_extract(tmp_path)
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

    extraction = _trusted_extract(tmp_path)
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
    ("dependency", "diagnostic_code"),
    [
        (r"\input{missing}", "dependency_missing"),
        (r"\input{\dynamic}", "dependency_dynamic_path"),
        (r"\input{../outside}", "dependency_unsafe_path"),
        (r"\InputIfFileExists{missing}{}{}", "dependency_command_unsupported"),
    ],
)
def test_unresolved_source_dependencies_do_not_poison_exact_statement(
    tmp_path: Path,
    dependency: str,
    diagnostic_code: str,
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

    extraction = _trusted_extract(tmp_path)
    result = reconcile_statements([], markdown_text=BODY, tex_result=extraction)

    assert any(item.code == diagnostic_code for item in extraction.diagnostics)
    assert result.render_admission_decisions[0].status == "usable"
    assert result.statements[0]["statement"] == BODY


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

    extraction = _trusted_extract(tmp_path)
    result = reconcile_statements([], markdown_text=BODY, tex_result=extraction)

    assert any(
        diagnostic.code == "package_dependency_external"
        for diagnostic in extraction.diagnostics
    )
    assert result.render_admission_decisions[0].status == "usable"


def test_compiler_trace_resolves_multiple_complete_document_roots(
    tmp_path: Path,
) -> None:
    for name, body in (("alpha.tex", BODY), ("beta.tex", "A different theorem body.")):
        (tmp_path / name).write_text(
            r"\documentclass{article}"
            r"\newtheorem{theorem}{Theorem}"
            rf"\begin{{document}}\begin{{theorem}}{body}\end{{theorem}}\end{{document}}",
            encoding="utf-8",
        )

    extraction = _trusted_extract(tmp_path)
    result = reconcile_statements([], markdown_text=BODY, tex_result=extraction)

    assert not any(
        diagnostic.code == "ambiguous_document_root"
        for diagnostic in extraction.diagnostics
    )
    assert extraction.reachable_files == ("alpha.tex",)
    assert result.render_admission_decisions[0].status == "usable"
    assert len(result.statements) == 1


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

    extraction = _trusted_extract(tmp_path)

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

    extraction = _trusted_extract(tmp_path)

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

    extraction = _trusted_extract(tmp_path)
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

    extraction = _trusted_extract(tmp_path)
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

    extraction = _trusted_extract(tmp_path)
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

    extraction = _trusted_extract(tmp_path)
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
    extraction = _trusted_extract(
        tmp_path,
        compilation=TexCompilationArtifacts(
            label_to_display_number={"lem:good": "1"},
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

    extraction = _trusted_extract(tmp_path)
    [statement] = extraction.statements
    result = reconcile_statements([], markdown_text=BODY, tex_result=extraction)

    assert statement.occurrence_title == "Key case"
    assert extraction.statement_display_projections[statement.tex_id].status == (
        "best_effort"
    )
    assert result.render_admission_decisions[0].status == "ignored"
    assert result.render_admission_decisions[0].reason == "projection_not_exact"


def test_compilation_mapping_makes_visible_reference_projection_admissible(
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

    extraction = _trusted_extract(
        tmp_path,
        compilation=TexCompilationArtifacts(
            label_to_display_number={"eq:key": "1"},
        ),
    )
    [statement] = extraction.statements
    assert extraction.statement_display_projections[statement.tex_id].status == (
        "rendered"
    )

    result = reconcile_statements(
        [],
        markdown_text="Use 1 in this exact visible statement.",
        tex_result=extraction,
    )

    assert result.render_admission_decisions[0].status == "usable"
    assert result.statements[0]["statement"] == "Use 1 in this exact visible statement."
