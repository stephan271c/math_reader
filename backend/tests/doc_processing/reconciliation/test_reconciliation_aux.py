from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from doc_processing.reconciliation import (
    reconcile_statements,
)
from doc_processing.tex_source.contracts import (
    AuxCompilationResult,
)
from doc_processing.tex_source.extraction import extract_tex_directory
from tests.doc_processing.reconciliation.scenarios import (
    extract_with_aux as _extract_with_aux,
    llm_statement as _llm,
)


def test_aux_rendered_ref_turns_dropped_reference_fuzzy_match_into_exact_match(
    tmp_path: Path,
) -> None:
    (tmp_path / "paper.tex").write_text(
        r"""
\documentclass{article}
\newtheorem{lemma}{Lemma}
\newtheorem{theorem}{Theorem}
\begin{document}
\begin{lemma}\label{[lemma]}The auxiliary lemma.\end{lemma}
\begin{theorem}\label{owner}By Lemma~\ref{[lemma]}, the conclusion follows.\end{theorem}
\end{document}
""",
        encoding="utf-8",
    )
    enriched = _extract_with_aux(
        tmp_path,
        {"[lemma]": "4.2", "owner": "4.3"},
    )
    fallback = extract_tex_directory(tmp_path)
    rendered = "By Lemma 4.2, the conclusion follows."

    enriched_result = reconcile_statements(
        [_llm(rendered, 0)],
        markdown_text=rendered,
        tex_result=enriched,
        llm_spans={0: (0, len(rendered))},
    )
    fallback_result = reconcile_statements(
        [_llm(rendered, 0)],
        markdown_text=rendered,
        tex_result=fallback,
        llm_spans={0: (0, len(rendered))},
    )
    theorem_index = next(
        index
        for index, row in enumerate(enriched.statements)
        if row.canonical_type == "theorem"
    )
    enriched_decision = enriched_result.link_decisions[theorem_index]
    fallback_decision = fallback_result.link_decisions[theorem_index]

    assert enriched_decision.outcome == "linked"
    assert enriched_decision.exact_safe is True
    assert fallback_decision.exact_safe is False
    assert enriched_decision.scores is not None
    assert enriched_decision.scores.ordered_similarity == 1.0


def test_aux_token_materially_improves_a_non_exact_fuzzy_match(
    tmp_path: Path,
) -> None:
    (tmp_path / "paper.tex").write_text(
        r"""
\documentclass{article}
\newtheorem{lemma}{Lemma}
\newtheorem{theorem}{Theorem}
\begin{document}
\begin{lemma}\label{[lemma]}The auxiliary lemma.\end{lemma}
\begin{theorem}By Lemma~\ref{[lemma]}, the selected conclusion follows immediately from the compactness argument given above.\end{theorem}
\end{document}
""",
        encoding="utf-8",
    )
    enriched = _extract_with_aux(tmp_path, {"[lemma]": "4.2"})
    fallback = extract_tex_directory(tmp_path)
    rendered = (
        "By Lemma 4.2, the carefully selected conclusion follows immediately "
        "from the compactness argument given above."
    )

    enriched_result = reconcile_statements(
        [_llm(rendered, 0)],
        markdown_text=rendered,
        tex_result=enriched,
        llm_spans={0: (0, len(rendered))},
    )
    fallback_result = reconcile_statements(
        [_llm(rendered, 0)],
        markdown_text=rendered,
        tex_result=fallback,
        llm_spans={0: (0, len(rendered))},
    )
    theorem_index = next(
        index
        for index, statement in enumerate(enriched.statements)
        if statement.canonical_type == "theorem"
    )
    enriched_decision = enriched_result.link_decisions[theorem_index]
    fallback_decision = fallback_result.link_decisions[theorem_index]

    assert enriched_decision.outcome == "linked"
    assert enriched_decision.exact_safe is False
    assert enriched_decision.scores is not None
    assert enriched_decision.scores.multiset_precision > 0.92
    assert fallback_decision.outcome == "linked"
    assert fallback_decision.exact_safe is False
    assert fallback_decision.scores is not None
    assert (
        enriched_decision.scores.ordered_similarity
        > fallback_decision.scores.ordered_similarity
    )


def test_secondary_source_label_alias_renders_primary_target_display(
    tmp_path: Path,
) -> None:
    (tmp_path / "paper.tex").write_text(
        r"""
\documentclass{article}
\newtheorem{lemma}{Lemma}
\newtheorem{theorem}{Theorem}
\begin{document}
\begin{lemma}\label{primary}\label{secondary}The auxiliary lemma.\end{lemma}
\begin{theorem}By Lemma~\ref{secondary}, the conclusion follows.\end{theorem}
\end{document}
""",
        encoding="utf-8",
    )
    tex_result = _extract_with_aux(tmp_path, {"primary": "8.1"})
    rendered = "By Lemma 8.1, the conclusion follows."
    theorem = next(
        statement
        for statement in tex_result.statements
        if statement.canonical_type == "theorem"
    )
    mention = next(
        mention
        for mention in tex_result.reference_mentions
        if mention.owner_id == theorem.tex_id and mention.labels == ("secondary",)
    )
    target = next(
        target
        for target in tex_result.reference_targets
        if target.target_id == mention.target_ids[0]
    )

    reconciliation = reconcile_statements(
        [_llm(rendered, 0)],
        markdown_text=rendered,
        tex_result=tex_result,
        llm_spans={0: (0, len(rendered))},
    )
    decision = reconciliation.link_decisions[tex_result.statements.index(theorem)]

    assert target.latex_label == "primary"
    assert target.latex_label != mention.labels[0]
    assert target.display_number == "8.1"
    assert decision.outcome == "linked"
    assert decision.exact_safe is True


@pytest.mark.parametrize(
    "aux",
    [
        AuxCompilationResult(status="unavailable"),
        AuxCompilationResult(status="failed", attempt_count=1, had_errors=True),
        AuxCompilationResult(status="timed_out", attempt_count=1, had_errors=True),
    ],
)
def test_incomplete_aux_statuses_never_guess_visible_reference_text(
    tmp_path: Path,
    aux: AuxCompilationResult,
) -> None:
    (tmp_path / "paper.tex").write_text(
        r"""
\documentclass{article}
\newtheorem{lemma}{Lemma}
\newtheorem{theorem}{Theorem}
\begin{document}
\begin{lemma}\label{[lemma]}The auxiliary lemma.\end{lemma}
\begin{theorem}By Lemma~\ref{[lemma]}, the conclusion follows.\end{theorem}
\end{document}
""",
        encoding="utf-8",
    )
    tex_result = replace(extract_tex_directory(tmp_path), aux=aux)
    rendered = "By Lemma 4.2, the conclusion follows."
    result = reconcile_statements(
        [_llm(rendered, 0)],
        markdown_text=rendered,
        tex_result=tex_result,
        llm_spans={0: (0, len(rendered))},
    )
    theorem_index = next(
        index
        for index, statement in enumerate(tex_result.statements)
        if statement.canonical_type == "theorem"
    )
    theorem_decision = result.link_decisions[theorem_index]

    assert theorem_decision.exact_safe is not True


def test_exact_source_keys_render_only_their_own_distinct_aux_numbers(
    tmp_path: Path,
) -> None:
    keys = ("[lemma]", "lemma", "(lemma)", "Lemma")
    numbers = ("1.1", "2.2", "3.3", "4.4")
    declarations = "\n".join(
        f"\\begin{{lemma}}\\label{{{key}}}Fact {index}.\\end{{lemma}}"
        for index, key in enumerate(keys)
    )
    commands = ", ".join(f"\\ref{{{key}}}" for key in keys)
    (tmp_path / "paper.tex").write_text(
        "\\documentclass{article}\n"
        "\\newtheorem{lemma}{Lemma}\n"
        "\\newtheorem{theorem}{Theorem}\n"
        "\\begin{document}\n"
        f"{declarations}\n"
        f"\\begin{{theorem}}Numbers are {commands}.\\end{{theorem}}\n"
        "\\end{document}\n",
        encoding="utf-8",
    )
    tex_result = _extract_with_aux(
        tmp_path,
        dict(zip(keys, numbers, strict=True)),
    )
    theorem = next(
        statement
        for statement in tex_result.statements
        if statement.canonical_type == "theorem"
    )
    target_by_id = {target.target_id: target for target in tex_result.reference_targets}
    theorem_mentions = [
        mention
        for mention in tex_result.reference_mentions
        if mention.owner_id == theorem.tex_id and mention.command == "ref"
    ]
    rendered = f"Numbers are {', '.join(numbers)}."
    reconciliation = reconcile_statements(
        [_llm(rendered, 0)],
        markdown_text=rendered,
        tex_result=tex_result,
        llm_spans={0: (0, len(rendered))},
    )
    theorem_decision = reconciliation.link_decisions[
        tex_result.statements.index(theorem)
    ]

    assert [mention.labels for mention in theorem_mentions] == [(key,) for key in keys]
    assert [
        target_by_id[mention.target_ids[0]].display_number
        for mention in theorem_mentions
    ] == list(numbers)
    assert theorem_decision.outcome == "linked"
    assert theorem_decision.exact_safe is True


def test_aux_rendered_eqref_and_partial_mapping_use_only_proven_display_facts(
    tmp_path: Path,
) -> None:
    (tmp_path / "paper.tex").write_text(
        r"""
\documentclass{article}
\newtheorem{theorem}{Theorem}
\begin{document}
\begin{equation}\label{eq:known}x=y\end{equation}
\begin{equation}\label{eq:missing}y=z\end{equation}
\begin{theorem}Use \eqref{eq:known}, then \ref{eq:missing}.\end{theorem}
\end{document}
""",
        encoding="utf-8",
    )
    tex_result = _extract_with_aux(tmp_path, {"eq:known": "3.1"})
    rendered = "Use (3.1), then."
    reconciliation = reconcile_statements(
        [_llm(rendered, 0)],
        markdown_text=rendered,
        tex_result=tex_result,
        llm_spans={0: (0, len(rendered))},
    )
    theorem_index = next(
        index
        for index, statement in enumerate(tex_result.statements)
        if statement.canonical_type == "theorem"
    )

    theorem_link = reconciliation.link_decisions[theorem_index]
    assert theorem_link.outcome == "linked"
    assert theorem_link.exact_safe is True


def test_aux_reference_suffix_disambiguates_recovery_edge_and_completeness(
    tmp_path: Path,
) -> None:
    (tmp_path / "paper.tex").write_text(
        r"""
\documentclass{article}
\newtheorem{lemma}{Lemma}
\newtheorem{theorem}{Theorem}
\begin{document}
\begin{lemma}\label{lemma:key}A supporting fact.\end{lemma}
\begin{theorem}The carefully chosen conclusion uses Lemma~\ref{lemma:key}.\end{theorem}
\end{document}
""",
        encoding="utf-8",
    )
    enriched = _extract_with_aux(tmp_path, {"lemma:key": "4.2"})
    fallback = extract_tex_directory(tmp_path)
    markdown = (
        "# Theorem\nThe carefully chosen conclusion uses Lemma 4.2.\n"
        "# Theorem\nThe carefully chosen conclusion uses Lemma 9.9.\n"
    )

    enriched_result = reconcile_statements(
        [], markdown_text=markdown, tex_result=enriched
    )
    fallback_result = reconcile_statements(
        [], markdown_text=markdown, tex_result=fallback
    )
    theorem_index = next(
        index
        for index, statement in enumerate(enriched.statements)
        if statement.canonical_type == "theorem"
    )
    enriched_theorem = enriched_result.link_decisions[theorem_index]
    fallback_theorem = fallback_result.link_decisions[theorem_index]

    assert enriched_theorem.outcome == "unlinked"
    assert fallback_theorem.outcome == "unlinked"
    assert [row["statement"] for row in enriched_result.statements] == [
        "The carefully chosen conclusion uses Lemma 4.2."
    ]
    assert len(enriched_result.statement_locations) == 1
    assert fallback_result.statements == ()
    assert fallback_result.statement_locations == ()


def test_aux_rendered_proof_references_select_unique_ocr_proof_without_reownership(
    tmp_path: Path,
) -> None:
    (tmp_path / "paper.tex").write_text(
        r"""
\documentclass{article}
\newtheorem{lemma}{Lemma}
\newtheorem{theorem}{Theorem}
\begin{document}
\begin{lemma}\label{lemma:key}A supporting fact.\end{lemma}
\begin{theorem}\label{owner}The owner statement.\end{theorem}
\begin{proof}By Lemma~\ref{lemma:key}, and again Lemma~\ref{lemma:key}, done.\end{proof}
\end{document}
""",
        encoding="utf-8",
    )
    enriched = _extract_with_aux(
        tmp_path,
        {"lemma:key": "4.2", "owner": "1"},
    )
    fallback = extract_tex_directory(tmp_path)
    owner = next(
        statement
        for statement in enriched.statements
        if statement.canonical_type == "theorem"
    )
    owner_text = "The owner statement."
    markdown = (
        f"# Theorem 1\n{owner_text}\n"
        "# Proof\nBy Lemma 4.2, and again Lemma 4.2, done.\n"
        "# Proof\nBy Lemma 9.9, and again Lemma 9.9, done.\n"
    )
    owner_start = markdown.index(owner_text)
    llm = [_llm(owner_text, 0, author_label="1")]
    spans = {0: (owner_start, owner_start + len(owner_text))}

    enriched_result = reconcile_statements(
        llm,
        markdown_text=markdown,
        tex_result=enriched,
        llm_spans=spans,
    )
    fallback_result = reconcile_statements(
        llm,
        markdown_text=markdown,
        tex_result=fallback,
        llm_spans=spans,
    )
    enriched_proof = enriched_result.proof_decisions[0]
    fallback_proof = fallback_result.proof_decisions[0]

    assert enriched.proof_candidates[0].ownership.owner_statement_id == owner.tex_id
    assert enriched_proof.ownership.owner_statement_id == owner.tex_id
    assert enriched_proof.decision == "attached"
    assert "Lemma 4.2" in (enriched_result.statements[0]["proof"] or "")
    assert fallback_proof.decision != "attached"


def test_aux_rendered_references_score_existing_proof_content(
    tmp_path: Path,
) -> None:
    (tmp_path / "paper.tex").write_text(
        r"""
\documentclass{article}
\newtheorem{lemma}{Lemma}
\newtheorem{theorem}{Theorem}
\begin{document}
\begin{lemma}\label{lemma:key}A supporting fact.\end{lemma}
\begin{theorem}\label{owner}The owner statement.\end{theorem}
\begin{proof}By Lemma~\ref{lemma:key}, and again Lemma~\ref{lemma:key}, done.\end{proof}
\end{document}
""",
        encoding="utf-8",
    )
    enriched = _extract_with_aux(
        tmp_path,
        {"lemma:key": "4.2", "owner": "1"},
    )
    fallback = extract_tex_directory(tmp_path)
    owner_text = "The owner statement."
    rendered_proof = "By Lemma 4.2, and again Lemma 4.2, done."

    enriched_result = reconcile_statements(
        [_llm(owner_text, 0, author_label="1", proof=rendered_proof)],
        markdown_text=owner_text,
        tex_result=enriched,
        llm_spans={0: (0, len(owner_text))},
    )
    fallback_result = reconcile_statements(
        [_llm(owner_text, 0, author_label="1", proof=rendered_proof)],
        markdown_text=owner_text,
        tex_result=fallback,
        llm_spans={0: (0, len(owner_text))},
    )
    enriched_proof = enriched_result.proof_decisions[0]
    fallback_proof = fallback_result.proof_decisions[0]

    assert enriched_proof.decision == "already_complete"
    assert enriched_proof.score == pytest.approx(1.0)
    assert fallback_proof.score is not None
    assert fallback_proof.score < enriched_proof.score
    assert (
        enriched_proof.ownership.owner_statement_id
        == fallback_proof.ownership.owner_statement_id
    )
