from __future__ import annotations

from dataclasses import replace

import pytest

from doc_processing.matching.content import (
    ContentGateThresholds,
    PreparedStatementContent,
)
from doc_processing.reconciliation import reconcile_statements
from doc_processing.reconciliation import statement_linker as linker_module
from doc_processing.reconciliation.statement_identity import resolve_statement_identity
from doc_processing.reconciliation.statement_linker import (
    StatementLinkLlmRow,
    StatementLinkTexRow,
    link_statements,
)
from doc_processing.tex_source.contracts import (
    TexStatement,
    TexStatementNumberAuthority,
)
from tests.doc_processing.reconciliation.scenarios import (
    llm_statement,
    reconcile_with_part_scope,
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


def test_identity_requires_at_least_one_source_identity() -> None:
    body = "Every compact metric space admits a finite epsilon net."
    result = reconcile_statements(
        [llm_statement(body, 0)],
        markdown_text=body,
        tex_result=None,
    )

    with pytest.raises(ValueError, match="requires a TeX or LLM source"):
        replace(
            result.statement_identity_decisions[0],
            llm_stable_id=None,
        )


def test_locationless_unscoped_row_ignores_unrelated_ocr_heading_identity() -> None:
    body = "Every compact metric space admits a finite epsilon net."
    statement = _authoritative(
        tex_statement(0, body, statement_type="theorem", display_number="2"),
        "2",
    )

    result = reconcile_statements(
        [llm_statement(body, 0, statement_type="Remark", author_label="2")],
        markdown_text=f"# Lemma 99\n{body}",
        tex_result=tex_result((statement,)),
        llm_spans={},
    )

    [link] = result.link_decisions
    assert link.outcome == "linked"
    assert link.correction_eligibility is not None
    assert link.correction_eligibility.ocr_heading_type is None
    assert link.correction_eligibility.ocr_heading_label is None
    assert link.correction_eligibility.ocr_type_contradiction is False
    assert link.correction_eligibility.ocr_label_contradiction is False
    assert result.statements[0]["type"] == "Theorem"
    assert result.statements[0]["author_label"] == "2"
    [identity] = result.statement_identity_decisions
    assert identity.reason == "strong_tex_identity"
    assert identity.ocr_heading_type is None
    assert identity.ocr_heading_label is None


def test_locationless_part_recovers_local_ocr_heading_identity() -> None:
    body = (
        "Every compact metric space admits a finite epsilon net and every bounded "
        "sequence contains a convergent subsequence with a unique limit."
    )
    local_ocr_body = body.replace("compact", "different")
    statement = _authoritative(
        tex_statement(0, body, statement_type="theorem", display_number="4.5"),
        "4.5",
    )
    foreign_part = f"# Theorem 4.5\n{body}\n\n"
    markdown = f"{foreign_part}# Lemma 4.6\n{local_ocr_body}"

    result = reconcile_with_part_scope(
        [llm_statement(body, 0, statement_type="Lemma", author_label="4.6")],
        markdown_text=markdown,
        tex_result=tex_result((statement,)),
        part_start=len(foreign_part),
    )

    assert result.statement_locations == ()
    [link] = result.link_decisions
    assert link.outcome == "linked"
    eligibility = link.correction_eligibility
    assert eligibility is not None
    assert eligibility.ocr_heading_type == "lemma"
    assert eligibility.ocr_heading_label == "4.6"
    assert eligibility.ocr_type_contradiction is True
    assert eligibility.ocr_label_contradiction is True
    assert eligibility.type_correction_eligible is False
    assert eligibility.label_correction_eligible is False
    assert result.statements[0]["type"] == "Lemma"
    assert result.statements[0]["author_label"] == "4.6"
    [identity] = result.statement_identity_decisions
    assert identity.reason == "ocr_contradiction"
    assert identity.ocr_heading_type == "lemma"
    assert identity.ocr_heading_label == "4.6"


def test_locationless_part_cannot_borrow_foreign_ocr_heading_identity() -> None:
    body = "Every compact metric space admits a finite epsilon net."
    statement = _authoritative(
        tex_statement(0, body, statement_type="theorem", display_number="4.5"),
        "4.5",
    )
    foreign_part = f"# Theorem 4.6\n{body}\n\n"
    markdown = (
        foreign_part
        + "# Appendix\nThis extraction part contains no matching theorem body."
    )

    result = reconcile_with_part_scope(
        [llm_statement(body, 0, statement_type="Lemma", author_label="4.6")],
        markdown_text=markdown,
        tex_result=tex_result((statement,)),
        part_start=len(foreign_part),
    )

    assert result.link_decisions[0].outcome == "linked"
    eligibility = result.link_decisions[0].correction_eligibility
    assert eligibility is not None
    assert eligibility.ocr_heading_type is None
    assert eligibility.ocr_heading_label is None
    assert eligibility.ocr_type_contradiction is False
    assert eligibility.ocr_label_contradiction is False
    assert result.statements[0]["type"] == "Theorem"
    assert result.statements[0]["author_label"] == "4.5"
    [identity] = result.statement_identity_decisions
    assert identity.reason == "strong_tex_identity"
    assert identity.ocr_heading_type is None
    assert identity.ocr_heading_label is None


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


def test_duplicate_body_uses_linked_ocr_heading_to_veto_tex_number() -> None:
    body = "Every compact metric space admits a finite epsilon net."
    statement = _authoritative(
        tex_statement(0, body, statement_type="theorem", display_number="4.5"),
        "4.5",
    )
    markdown = f"# Theorem 1.1\n{body}\n\n# Theorem 4.6\n{body}"
    part_start = markdown.index("# Theorem 4.6")

    result = reconcile_with_part_scope(
        [llm_statement(body, 0, statement_type="Lemma", author_label="4.6")],
        markdown_text=markdown,
        tex_result=tex_result((statement,)),
        part_start=part_start,
    )

    assert result.link_decisions[0].outcome == "linked"
    assert result.statements[0]["type"] == "Theorem"
    assert result.statements[0]["author_label"] == "4.6"
    [identity] = result.statement_identity_decisions
    assert identity.reason == "ocr_contradiction"
    assert identity.ocr_heading_label == "4.6"
    assert identity.correction_eligibility is (
        result.link_decisions[0].correction_eligibility
    )
    assert identity.correction_eligibility is not None
    assert identity.correction_eligibility.label_correction_eligible is False


def test_duplicate_body_uses_linked_ocr_heading_to_accept_tex_number() -> None:
    body = "Every compact metric space admits a finite epsilon net."
    statement = _authoritative(
        tex_statement(0, body, statement_type="theorem", display_number="4.5"),
        "4.5",
    )
    markdown = f"# Theorem 1.1\n{body}\n\n# Theorem 4.5\n{body}"
    part_start = markdown.index("# Theorem 4.5")

    result = reconcile_with_part_scope(
        [llm_statement(body, 0, statement_type="Lemma", author_label="4.6")],
        markdown_text=markdown,
        tex_result=tex_result((statement,)),
        part_start=part_start,
    )

    assert result.statements[0]["author_label"] == "4.5"
    [identity] = result.statement_identity_decisions
    assert identity.reason == "strong_tex_identity"
    assert identity.ocr_heading_label == "4.5"
    assert identity.correction_eligibility is not None
    assert identity.correction_eligibility.label_correction_eligible is True


def test_linked_ocr_heading_type_vetoes_tex_type_correction() -> None:
    body = "Every compact metric space admits a finite epsilon net."
    statement = _authoritative(
        tex_statement(0, body, statement_type="theorem", display_number="4.5"),
        "4.5",
    )
    markdown = f"# Theorem 1.1\n{body}\n\n# Lemma 4.5\n{body}"
    part_start = markdown.index("# Lemma 4.5")

    result = reconcile_with_part_scope(
        [llm_statement(body, 0, statement_type="Lemma", author_label="4.5")],
        markdown_text=markdown,
        tex_result=tex_result((statement,)),
        part_start=part_start,
    )

    assert result.statements[0]["type"] == "Lemma"
    [identity] = result.statement_identity_decisions
    assert identity.reason == "ocr_contradiction"
    assert identity.correction_eligibility is not None
    assert identity.correction_eligibility.ocr_type_contradiction is True
    assert identity.correction_eligibility.type_correction_eligible is False


def test_unlinked_tex_row_uses_unique_secondary_body_location() -> None:
    body = "Every compact metric space admits a finite epsilon net."
    statement = _authoritative(
        tex_statement(0, body, statement_type="theorem", display_number="4.5"),
        "4.5",
    )

    result = reconcile_statements(
        [],
        markdown_text=f"# Theorem 4.5\n{body}",
        tex_result=tex_result((statement,)),
    )

    assert result.statements[0]["author_label"] == "4.5"
    assert result.statement_identity_decisions[0].ocr_heading_label == "4.5"


def test_unlinked_ambiguous_secondary_body_location_abstains() -> None:
    body = "Every compact metric space admits a finite epsilon net."
    statement = _authoritative(
        tex_statement(0, body, statement_type="theorem", display_number="4.5"),
        "4.5",
    )

    result = reconcile_statements(
        [],
        markdown_text=f"# Theorem 1.1\n{body}\n\n# Theorem 4.5\n{body}",
        tex_result=tex_result((statement,)),
    )

    assert result.statements == ()
    assert result.link_decisions[0].outcome == "unlinked"


def test_identity_consumes_linkers_stored_counterfactual_gate_decision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tex_body = " ".join(f"token{index}" for index in range(30))
    llm_body = tex_body.replace("token29", "replacement29")
    statement = _authoritative(
        tex_statement(0, tex_body, statement_type="theorem", display_number="4.5"),
        "4.5",
    )
    [link] = link_statements(
        (
            StatementLinkTexRow(
                statement.tex_id,
                PreparedStatementContent.from_text(tex_body),
                author_label="4.5",
                canonical_type="theorem",
                number_authority=statement.number_authority,
            ),
        ),
        (
            StatementLinkLlmRow(
                "part.json#0",
                PreparedStatementContent.from_text(llm_body),
                author_label="4.6",
                canonical_type="lemma",
            ),
        ),
    ).decisions
    assert link.correction_eligibility is not None
    assert link.correction_eligibility.content_eligible is True

    monkeypatch.setattr(
        linker_module,
        "STATEMENT_IDENTITY_CORRECTION_GATE",
        ContentGateThresholds(100, 1.0, 1.0, 1.0),
    )
    identity = resolve_statement_identity(
        statement=statement,
        correction_eligibility=link.correction_eligibility,
        llm_stable_id="part.json#0",
        original_llm_type="Lemma",
        original_llm_author_label="4.6",
    )

    assert identity.correction_eligibility is link.correction_eligibility
    assert identity.canonical_type == "theorem"
    assert identity.canonical_author_label == "4.5"

    with pytest.raises(
        ValueError, match="linked OCR heading must come from correction eligibility"
    ):
        resolve_statement_identity(
            statement=statement,
            correction_eligibility=link.correction_eligibility,
            llm_stable_id="part.json#0",
            original_llm_type="Lemma",
            original_llm_author_label="4.6",
            ocr_heading_type="Lemma",
        )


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

    result = reconcile_with_part_scope(
        [llm_statement(body, 0, statement_type="Corollary", author_label="2.6")],
        markdown_text=markdown,
        tex_result=tex_result((statement,)),
        part_start=0,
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
    assert identity.canonical_type == "other"
    assert identity.original_llm_type == "Algorithm"
    assert identity.tex_display_type == "Gadget"
    assert identity.tex_canonical_type == "other"
    assert identity.tex_type_mapping == "neutral"
