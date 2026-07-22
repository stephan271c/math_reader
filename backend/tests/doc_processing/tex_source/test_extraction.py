from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from doc_processing.latex_utils.references.policy import ReferencePolicy
from doc_processing.tex_source import (
    AuxCompilationInput,
    AuxCompilationResult,
    AuxRootCandidate,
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
    assert [candidate.root for candidate in graph.aux_root_candidates] == ["main.tex"]
    assert any(item.code == "include_cycle" for item in graph.diagnostics)


def test_source_graph_exposes_ordered_candidate_dependency_closures(
    tmp_path: Path,
) -> None:
    (tmp_path / "styles").mkdir()
    (tmp_path / "refs").mkdir()
    (tmp_path / "figures").mkdir()
    (tmp_path / "main.tex").write_text(
        (
            r"\documentclass{article}\usepackage{styles/local}"
            r"\input{main-part}\bibliography{refs/main}"
            r"\includegraphics{figures/chart}"
        ),
        encoding="utf-8",
    )
    (tmp_path / "main-part.tex").write_text("main", encoding="utf-8")
    (tmp_path / "styles" / "local.sty").write_text(
        r"\RequirePackage{styles/nested}", encoding="utf-8"
    )
    (tmp_path / "styles" / "nested.sty").write_text("nested", encoding="utf-8")
    (tmp_path / "refs" / "main.bib").write_text("@book{x}", encoding="utf-8")
    (tmp_path / "figures" / "chart.png").write_bytes(b"chart")
    (tmp_path / "supplement.tex").write_text(
        r"\documentclass{article}\usepackage{supplement}\input{supplement-part}",
        encoding="utf-8",
    )
    (tmp_path / "supplement-part.tex").write_text("supplement", encoding="utf-8")
    (tmp_path / "supplement.sty").write_text("style", encoding="utf-8")
    (tmp_path / "supplement.bbl").write_text("bibliography", encoding="utf-8")
    (tmp_path / "sample.tex").write_text(
        r"\documentclass{article}",
        encoding="utf-8",
    )
    (tmp_path / "unrelated.sty").write_text("unrelated", encoding="utf-8")
    (tmp_path / "unrelated.bib").write_text("unrelated", encoding="utf-8")
    (tmp_path / "figures" / "unrelated.png").write_bytes(b"unrelated")

    graph = select_source_graph(tmp_path)

    assert graph is not None
    assert graph.aux_root_candidates == (
        AuxRootCandidate(
            "main.tex",
            (
                "main.tex",
                "main-part.tex",
                "styles/local.sty",
                "refs/main.bib",
                "figures/chart.png",
                "styles/nested.sty",
            ),
        ),
        AuxRootCandidate(
            "supplement.tex",
            (
                "supplement.tex",
                "supplement-part.tex",
                "supplement.bbl",
                "supplement.sty",
            ),
        ),
    )
    all_candidate_inputs = {
        path
        for candidate in graph.aux_root_candidates
        for path in candidate.reachable_files
    }
    assert "sample.tex" not in all_candidate_inputs
    assert "unrelated.sty" not in all_candidate_inputs
    assert "unrelated.bib" not in all_candidate_inputs
    assert "figures/unrelated.png" not in all_candidate_inputs


def test_source_graph_deduplicates_repeated_ancillary_references_before_queueing(
    tmp_path: Path,
) -> None:
    (tmp_path / "styles").mkdir()
    (tmp_path / "styles" / "local.sty").write_text("style", encoding="utf-8")
    repeated_reference = r"\usepackage{styles/local}" * 1_000
    (tmp_path / "main.tex").write_text(
        rf"\documentclass{{article}}{repeated_reference}",
        encoding="utf-8",
    )

    graph = select_source_graph(tmp_path)

    assert graph is not None
    assert graph.aux_root_candidates == (
        AuxRootCandidate("main.tex", ("main.tex", "styles/local.sty")),
    )
    assert not any(
        diagnostic.code == "aux_local_dependency_limit"
        for diagnostic in graph.diagnostics
    )


def test_source_graph_bounds_distinct_ancillary_reference_resolution(
    tmp_path: Path,
) -> None:
    distinct_references = "".join(
        rf"\usepackage{{missing/package-{index}}}" for index in range(1_000)
    )
    (tmp_path / "main.tex").write_text(
        rf"\documentclass{{article}}{distinct_references}",
        encoding="utf-8",
    )

    graph = select_source_graph(tmp_path)

    assert graph is not None
    assert graph.aux_root_candidates == (AuxRootCandidate("main.tex", ("main.tex",)),)
    assert any(
        diagnostic.code == "aux_local_dependency_limit"
        for diagnostic in graph.diagnostics
    )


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


@pytest.mark.parametrize("status", ["unavailable", "failed", "timed_out"])
def test_every_aux_failure_preserves_structural_statements(
    tmp_path: Path,
    status: str,
) -> None:
    (tmp_path / "paper.tex").write_text(
        r"\begin{theorem}Structural theorem.\end{theorem}", encoding="utf-8"
    )
    compiler = FakeAuxCompiler(AuxCompilationResult(status=status))  # type: ignore[arg-type]

    first = extract_tex_directory(tmp_path, aux_compiler=compiler)
    second = extract_tex_directory(tmp_path, aux_compiler=compiler)

    assert len(first.statements) == 1
    assert first.statements == second.statements
    assert first.statements[0].display_number is None


def test_statements_follow_nested_and_repeated_include_expansion(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\n"
        "\\begin{theorem}A\\end{theorem}\n"
        "\\input{sub}\n"
        "\\begin{theorem}B\\end{theorem}\n"
        "\\input{sub}\n",
        encoding="utf-8",
    )
    (tmp_path / "sub.tex").write_text(
        "\\begin{lemma}C\\end{lemma}\n\\input{deep}\n\\begin{lemma}D\\end{lemma}\n",
        encoding="utf-8",
    )
    (tmp_path / "deep.tex").write_text(
        "\\begin{proposition}E\\end{proposition}\n", encoding="utf-8"
    )

    first = extract_tex_directory(tmp_path)
    second = extract_tex_directory(tmp_path)

    assert [item.raw_tex for item in first.statements] == [
        "A",
        "C",
        "E",
        "D",
        "B",
        "C",
        "E",
        "D",
    ]
    assert first == second
    assert [item.document_position for item in first.statements] == sorted(
        item.document_position for item in first.statements
    )


def test_included_proof_before_later_owner_is_ineligible(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\\input{early}"
        "\\begin{theorem}\\label{later}Later.\\end{theorem}",
        encoding="utf-8",
    )
    (tmp_path / "early.tex").write_text(
        "\\begin{proof}[Proof of Theorem~\\ref{later}]Early.\\end{proof}",
        encoding="utf-8",
    )

    result = extract_tex_directory(tmp_path)

    assert result.proof_candidates[0].ownership.association_status == "ineligible"


def test_alias_normalization_retains_exact_raw_spans(tmp_path: Path) -> None:
    raw = (
        "\\documentclass{article}\n"
        "\\newcommand{\\bt}{\\begin{theorem}}\n"
        "\\newcommand{\\etx}{\\end{theorem}}\n"
        "\\bt Raw body with \\ref{other}.\\etx\n"
        "\\begin{lemma}\\label{other}Other.\\end{lemma}\n"
        "\\begin{proof}Use \\ref{other}.\\end{proof}\n"
    )
    (tmp_path / "main.tex").write_text(raw, encoding="utf-8")

    result = extract_tex_directory(tmp_path)

    for statement in result.statements:
        assert (
            raw[statement.span.char_start : statement.span.char_end]
            == statement.raw_tex
        )
    for proof in result.proof_candidates:
        assert raw[proof.span.char_start : proof.span.char_end] == proof.raw_tex
    for mention in result.reference_mentions:
        assert raw[mention.span.char_start : mention.span.char_end] == mention.raw_tex


def test_independently_discovered_owned_proof_keeps_references(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\n"
        "\\begin{theorem}\\label{owner}Owner.\\end{theorem}\n"
        "Separating prose prevents structural adjacency.\n"
        "\\begin{lemma}\\label{helper}Helper.\\end{lemma}\n"
        "More separating prose.\n"
        "\\begin{proof}[Proof of Theorem~\\ref{owner}]"
        "Use \\ref{helper}.\\end{proof}\n",
        encoding="utf-8",
    )

    result = extract_tex_directory(tmp_path)
    proof = result.proof_candidates[0]
    proof_mentions = [
        mention
        for mention in result.reference_mentions
        if mention.owner_id == proof.proof_id
    ]

    assert proof.ownership.association_status == "associated"
    assert {mention.labels for mention in proof_mentions} == {("owner",), ("helper",)}
    assert all(mention.target_ids for mention in proof_mentions)


def test_statement_local_equation_retains_equation_kind_and_owner_metadata(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\n"
        "\\begin{theorem}Owner "
        "\\begin{equation}\\label{eq:inside}x=y\\end{equation}"
        "\\end{theorem}\n"
        "\\begin{remark}Use \\eqref{eq:inside}.\\end{remark}\n",
        encoding="utf-8",
    )

    result = extract_tex_directory(tmp_path)
    mention = next(
        row for row in result.reference_mentions if row.raw_tex == r"\eqref{eq:inside}"
    )
    target = next(
        row for row in result.reference_targets if row.target_id in mention.target_ids
    )

    assert target.target_kind == "equation"
    assert target.statement_id == result.statements[0].tex_id


def test_distinct_labels_survive_but_byte_identical_source_copy_is_removed(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}"
        "\\begin{theorem}\\label{one}Same.\\end{theorem}"
        "\\begin{theorem}\\label{two}Same.\\end{theorem}"
        "\\input{copy-a}\\input{copy-b}",
        encoding="utf-8",
    )
    copied = "\\begin{lemma}Copied.\\end{lemma}"
    (tmp_path / "copy-a.tex").write_text(copied, encoding="utf-8")
    (tmp_path / "copy-b.tex").write_text(copied, encoding="utf-8")

    result = extract_tex_directory(tmp_path)

    assert [item.latex_label for item in result.statements[:2]] == ["one", "two"]
    assert [item.raw_tex for item in result.statements].count("Copied.") == 1


def test_concrete_non_math_target_and_legacy_provenance_round_trip(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\n"
        "\\begin{figure}\\caption{Main}\\label{fig:main}\\end{figure}\n"
        "\\begin{remark}See \\ref{fig:main}.\\end{remark}\n",
        encoding="utf-8",
    )

    result = extract_tex_directory(
        tmp_path, reference_policy=ReferencePolicy(reference_scope="all")
    )
    target = next(
        target for target in result.reference_targets if target.target_kind == "figure"
    )
    legacy = legacy_payload_from_result(result, paper_id="test")
    projected = next(
        item for item in legacy["ref_objects"] if item["object_type"] == "figure"
    )

    assert target.provenance == "source_registry"
    assert target.source_file_rel == "main.tex"
    assert target.line_context is not None
    assert target.content_excerpt
    assert target.span is not None
    assert (
        target.raw_tex
        == (tmp_path / "main.tex").read_text(encoding="utf-8")[
            target.span.char_start : target.span.char_end
        ]
    )
    assert projected == target.legacy_payload


def test_1607_fixture_order_and_public_spans_are_raw_coordinates() -> None:
    source_root = (
        Path(__file__).resolve().parents[4]
        / "data"
        / "101-200"
        / "2012.40012"
        / "2012.40012_source"
    )
    result = extract_tex_directory(source_root)
    raw = (source_root / "2012.40012.tex").read_text(encoding="utf-8")

    assert len(result.statements) == 22
    assert [item.latex_label for item in result.statements[:5]] == [
        "def2",
        None,
        "def3",
        "asc",
        "prop",
    ]
    for statement in result.statements:
        assert (
            raw[statement.span.char_start : statement.span.char_end]
            == statement.raw_tex
        )
    for proof in result.proof_candidates:
        assert raw[proof.span.char_start : proof.span.char_end] == proof.raw_tex
    for mention in result.reference_mentions:
        assert raw[mention.span.char_start : mention.span.char_end] == mention.raw_tex
    for target in result.reference_targets:
        if target.span is not None:
            assert raw[target.span.char_start : target.span.char_end] == target.raw_tex
