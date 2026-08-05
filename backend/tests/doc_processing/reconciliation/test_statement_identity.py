from __future__ import annotations

from dataclasses import replace

from doc_processing.reconciliation import reconcile_statements
from doc_processing.tex_source.contracts import (
    TexStatement,
    TexStatementNumberAuthority,
)
from tests.doc_processing.reconciliation.scenarios import (
    llm_statement,
    tex_result,
    tex_statement,
)


def _authoritative(statement: TexStatement, number: str) -> TexStatement:
    source = statement
    return replace(
        source,
        display_number=number,
        number_authority=TexStatementNumberAuthority(
            authoritative=True,
            reason="authoritative",
            label_role="primary",
            source_label=source.latex_label,
            source_span=source.span,
            display_number=number,
            canonical_display_number=number,
            active_definition_count=1,
            mapping_origin="fresh_success",
            aux_file="paper.aux",
            compile_target="paper.tex",
            engine="pdflatex",
            attempt_ordinal=1,
            selected_root="paper.tex",
        ),
    )


def test_exact_trusted_tex_identity_corrects_type_and_label_once() -> None:
    body = "Every compact metric space admits a finite epsilon net."
    statement = _authoritative(
        tex_statement(0, body, statement_type="theorem", display_number="4.5"),
        "4.5",
    )

    result = reconcile_statements(
        [llm_statement(body, 0, statement_type="Lemma", author_label="4.6")],
        markdown_text=f"# Theorem 4.5\n{body}",
        tex_result=tex_result((statement,)),
    )

    assert result.statements[0]["type"] == "Theorem"
    assert result.statements[0]["author_label"] == "4.5"
    assert result.statements[0]["system_number"] == "1"
    [identity] = result.statement_identity_decisions
    assert identity.action == "corrected_type_and_label"
    assert identity.original_llm_type == "Lemma"
    assert identity.original_llm_author_label == "4.6"
    assert identity.tex_number_authoritative is True


def test_credible_ocr_heading_contradiction_abstains_from_number_correction() -> None:
    body = "Every compact metric space admits a finite epsilon net."
    statement = _authoritative(
        tex_statement(0, body, statement_type="theorem", display_number="4.5"),
        "4.5",
    )
    markdown = f"# Theorem 4.6\n{body}"
    start = markdown.index(body)

    result = reconcile_statements(
        [llm_statement(body, 0, statement_type="Lemma", author_label="4.6")],
        markdown_text=markdown,
        tex_result=tex_result((statement,)),
        llm_spans={0: (start, start + len(body))},
    )

    assert result.statements[0]["type"] == "Theorem"
    assert result.statements[0]["author_label"] == "4.6"
    [identity] = result.statement_identity_decisions
    assert identity.reason == "ocr_contradiction"
    assert identity.ocr_heading_label == "4.6"


def test_untrusted_aux_preserves_ocr_visible_label_but_not_llm_type() -> None:
    body = "Every compact metric space admits a finite epsilon net."
    statement = tex_statement(0, body, statement_type="theorem", display_number="9.9")
    statement = replace(
        statement,
        number_authority=TexStatementNumberAuthority(
            authoritative=False,
            reason="missing_mapping",
            label_role="primary",
            source_label=statement.latex_label,
            source_span=statement.span,
            active_definition_count=1,
        ),
    )

    markdown = f"# Theorem 4.6\n{body}"
    start = markdown.index(body)
    result = reconcile_statements(
        [llm_statement(body, 0, statement_type="Lemma", author_label=None)],
        markdown_text=markdown,
        tex_result=tex_result((statement,)),
        llm_spans={0: (start, start + len(body))},
    )

    assert result.statements[0]["type"] == "Theorem"
    assert result.statements[0]["author_label"] == "4.6"
    assert result.statement_identity_decisions[0].reason == "untrusted_aux"


def test_missing_llm_label_receives_only_authoritative_tex_number() -> None:
    body = "Every compact metric space admits a finite epsilon net."
    trusted = _authoritative(tex_statement(0, body, display_number="7"), "7")

    result = reconcile_statements(
        [llm_statement(body, 0, author_label=None)],
        markdown_text=body,
        tex_result=tex_result((trusted,)),
        llm_spans={0: (0, len(body))},
    )

    assert result.statements[0]["author_label"] == "7"
    assert result.statement_identity_decisions[0].action == "corrected_label"


def test_heading_boundary_does_not_fuse_body_opening_number() -> None:
    body = "1 is the first body token and the conclusion follows."
    statement = _authoritative(
        tex_statement(0, body, statement_type="corollary", display_number="2.6"),
        "2.6",
    )
    markdown = f"Corollary 2.6. {body}"

    result = reconcile_statements(
        [llm_statement(body, 0, statement_type="Corollary", author_label="2.6")],
        markdown_text=markdown,
        tex_result=tex_result((statement,)),
    )

    [identity] = result.statement_identity_decisions
    assert identity.ocr_heading_label == "2.6"
    assert result.statements[0]["author_label"] == "2.6"


def test_source_type_mapping_owns_strong_identity_without_an_incoming_reference() -> (
    None
):
    body = "Choose the canonical cells and attach them in increasing order."
    statement = replace(
        tex_statement(0, body, statement_type="construction"),
        environment_name="construction",
        source_environment="construction",
        source_title="Construction",
        display_type="Construction",
        type_mapping="exact",
    )

    result = reconcile_statements(
        [llm_statement(body, 0, statement_type="Algorithm")],
        markdown_text=body,
        tex_result=tex_result((statement,)),
        llm_spans={0: (0, len(body))},
    )

    assert len(result.statements) == 1
    assert result.statements[0]["type"] == "Construction"
    assert result.statement_identity_decisions[0].original_llm_type == "Algorithm"
    assert result.reference_recovery_decisions == ()


def test_unknown_source_environment_stays_neutral_other_after_matching() -> None:
    body = "Choose the canonical cells and attach them in increasing order."
    statement = replace(
        tex_statement(0, body, statement_type="other"),
        environment_name="gadget",
        source_environment="gadget",
        source_title="Gadget",
        display_type="Gadget",
        type_mapping="neutral",
    )

    result = reconcile_statements(
        [llm_statement(body, 0, statement_type="Algorithm")],
        markdown_text=body,
        tex_result=tex_result((statement,)),
        llm_spans={0: (0, len(body))},
    )

    assert result.statements[0]["type"] == "Other"
    [identity] = result.statement_identity_decisions
    assert identity.tex_display_type == "Gadget"
    assert identity.tex_type_mapping == "neutral"
