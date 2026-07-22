from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from doc_processing.tex_source import (
    AuxCompilationInput,
    AuxCompilationResult,
    extract_tex_directory,
    legacy_payload_from_result,
    select_source_graph,
)


@dataclass
class FakeAuxCompiler:
    result: AuxCompilationResult
    received: AuxCompilationInput | None = None

    def compile(self, compilation_input: AuxCompilationInput) -> AuxCompilationResult:
        self.received = compilation_input
        return self.result


def test_source_graph_follows_includes_and_excludes_unrelated_template(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}\input{sections/results}\begin{document}x\end{document}",
        encoding="utf-8",
    )
    (tmp_path / "sections").mkdir()
    (tmp_path / "sections" / "results.tex").write_text(
        r"\input{cycle}\begin{theorem}Result.\end{theorem}", encoding="utf-8"
    )
    (tmp_path / "sections" / "cycle.tex").write_text(
        r"\input{results}", encoding="utf-8"
    )
    (tmp_path / "aos_sample.tex").write_text(
        r"\documentclass{article}\begin{theorem}Template.\end{theorem}",
        encoding="utf-8",
    )

    graph = select_source_graph(tmp_path)

    assert graph is not None
    assert graph.selected_root == "main.tex"
    assert graph.reachable_files == (
        "main.tex",
        "sections/results.tex",
        "sections/cycle.tex",
    )
    assert "aos_sample.tex" not in graph.reachable_files
    assert any(item.code == "include_cycle" for item in graph.diagnostics)


def test_typed_extraction_retains_display_numbers_and_delayed_proof_ownership(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"""
\documentclass{article}
\newtheorem{claim}{Claim}
\begin{document}
\begin{claim}\label{main}Every bounded orbit converges.\end{claim}
\begin{lemma}\label{helper}The helper is finite.\end{lemma}
\begin{proof}[Proof of Theorem~\ref{main}]
Apply Lemma~\ref{helper} and conclude.
\end{proof}
\begin{proof}A delayed proof with no named owner.\end{proof}
\end{document}
""",
        encoding="utf-8",
    )
    compiler = FakeAuxCompiler(
        AuxCompilationResult(
            status="available",
            label_to_display_number={"main": "4.2", "helper": "4.3"},
        )
    )

    result = extract_tex_directory(tmp_path, aux_compiler=compiler)

    assert result.status == "available"
    assert [statement.canonical_type for statement in result.statements] == [
        "claim",
        "lemma",
    ]
    assert result.statements[0].environment_name == "claim"
    assert result.statements[0].latex_label == "main"
    assert result.statements[0].display_number == "4.2"
    assert compiler.received is not None
    assert compiler.received.selected_root == "main.tex"

    delayed = next(
        proof for proof in result.proof_candidates if proof.title is not None
    )
    assert delayed.ownership.association_status == "associated"
    assert delayed.ownership.association_method == "explicit_title_reference"
    assert delayed.ownership.owner_statement_id == result.statements[0].tex_id
    assert delayed.ownership.resolved_visible_number == "4.2"
    assert delayed.proof_id in result.statements[0].proof_candidate_ids
    unowned = next(
        proof for proof in result.proof_candidates if "no named owner" in proof.raw_tex
    )
    assert unowned.ownership.association_status == "unassociated"
    assert unowned.ownership.owner_statement_id is None
    assert any(
        mention.owner_id == delayed.proof_id and mention.target_ids
        for mention in result.reference_mentions
    )

    legacy = legacy_payload_from_result(result, paper_id="1234.56789")
    assert legacy["statements"][0]["display_number"] == "4.2"
    assert legacy["source_files_rel"] == ["main.tex"]


def test_explicit_proof_before_owner_is_ineligible(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(
        r"""
\documentclass{article}\begin{document}
\begin{proof}[Proof of Theorem~\ref{later}]Too early.\end{proof}
\begin{theorem}\label{later}Later theorem.\end{theorem}
\end{document}
""",
        encoding="utf-8",
    )

    result = extract_tex_directory(tmp_path)

    proof = result.proof_candidates[0]
    assert proof.ownership.association_status == "ineligible"
    assert proof.ownership.owner_statement_id is None
    assert proof.ownership.eligible_by_source_order is False
    assert result.statements[0].proof_candidate_ids == ()


def test_aux_failure_preserves_structural_statements(tmp_path: Path) -> None:
    (tmp_path / "paper.tex").write_text(
        r"\begin{theorem}Structural theorem.\end{theorem}", encoding="utf-8"
    )
    compiler = FakeAuxCompiler(AuxCompilationResult(status="timed_out"))

    first = extract_tex_directory(tmp_path, aux_compiler=compiler)
    second = extract_tex_directory(tmp_path, aux_compiler=compiler)

    assert len(first.statements) == 1
    assert first.statements == second.statements
    assert first.statements[0].display_number is None
