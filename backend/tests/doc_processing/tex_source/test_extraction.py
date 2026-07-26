from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pytest

import doc_processing.tex_source.extraction as tex_extraction_module
from doc_processing.tex_source.latex_parser import equation_candidates
from doc_processing.tex_source.latex_parser import label_occurrences
from doc_processing.tex_source.latex_parser import statement_extraction
from doc_processing.tex_source.latex_utils.references import bibliography
import doc_processing.tex_source.source_graph as source_graph_module
from doc_processing.latex_utils.references.policy import ReferencePolicy
from doc_processing.latex_utils.statements.types import (
    CANONICAL_STATEMENT_TYPES,
    TYPE_ALIASES,
)
from doc_processing.tex_source import (
    AuxCompilationResult,
    TEX_EXTRACTION_SCHEMA_VERSION,
    TexExtractionResult,
    TexSourceDiagnostic,
    extract_tex_directory,
    select_source_graph,
)
from doc_processing.tex_source.extraction import _unavailable_result
from doc_processing.tex_source.contracts import proof_owner_type_is_compatible
from doc_processing.research_pipeline.s02_tex_extract.legacy_serialization import (
    legacy_payload_from_result,
)


@dataclass
class FakeAuxCompiler:
    result: AuxCompilationResult
    received: Path | None = None
    calls: list[Path] = field(default_factory=list)

    def __call__(self, source_root: Path) -> AuxCompilationResult:
        self.received = source_root
        self.calls.append(self.received)
        return self.result


@pytest.mark.parametrize("canonical_type", CANONICAL_STATEMENT_TYPES)
def test_visible_proof_owner_titles_accept_every_canonical_statement_type(
    tmp_path: Path,
    canonical_type: str,
) -> None:
    (tmp_path / "paper.tex").write_text(
        f"\\begin{{{canonical_type}}}\\label{{named}}Named."
        f"\\end{{{canonical_type}}}"
        f"\\begin{{{canonical_type}}}\\label{{adjacent}}Adjacent."
        f"\\end{{{canonical_type}}}"
        f"\\begin{{proof}}[Proof of {canonical_type.title()} 4.2]"
        "Proof body.\\end{proof}",
        encoding="utf-8",
    )
    compiler = FakeAuxCompiler(
        AuxCompilationResult(
            status="available",
            attempt_count=1,
            label_to_display_number={"named": "4.2", "adjacent": "4.3"},
        )
    )

    result = extract_tex_directory(tmp_path, aux_compiler=compiler)
    ownership = result.proof_candidates[0].ownership

    assert ownership.status == "resolved"
    assert ownership.claim_kind == "visible"
    assert ownership.claim_type == canonical_type
    assert ownership.owner_statement_id == result.statements[0].tex_id


@pytest.mark.parametrize(
    "alias",
    sorted(set(TYPE_ALIASES) - set(CANONICAL_STATEMENT_TYPES)),
)
def test_visible_proof_owner_titles_reject_statement_type_aliases(
    tmp_path: Path,
    alias: str,
) -> None:
    (tmp_path / "paper.tex").write_text(
        "\\begin{theorem}\\label{named}Named.\\end{theorem}"
        "\\begin{theorem}\\label{adjacent}Adjacent.\\end{theorem}"
        f"\\begin{{proof}}[Proof of {alias.title()} 4.2]"
        "Proof body.\\end{proof}",
        encoding="utf-8",
    )
    compiler = FakeAuxCompiler(
        AuxCompilationResult(
            status="available",
            attempt_count=1,
            label_to_display_number={"named": "4.2", "adjacent": "4.3"},
        )
    )

    ownership = (
        extract_tex_directory(tmp_path, aux_compiler=compiler)
        .proof_candidates[0]
        .ownership
    )

    assert ownership.claim_kind != "visible"
    assert ownership.raw_claim is None


def test_proof_owner_type_compatibility_is_exact_except_theorem_claim() -> None:
    assert all(
        proof_owner_type_is_compatible(
            claim_type=canonical_type,
            owner_type=canonical_type,
        )
        for canonical_type in CANONICAL_STATEMENT_TYPES
    )
    assert proof_owner_type_is_compatible(
        claim_type="theorem",
        owner_type="claim",
    )
    assert not proof_owner_type_is_compatible(
        claim_type="claim",
        owner_type="theorem",
    )
    assert not proof_owner_type_is_compatible(
        claim_type="lemma",
        owner_type="claim",
    )


def _tex_result(**overrides: object) -> TexExtractionResult:
    values: dict[str, object] = {
        "schema_version": TEX_EXTRACTION_SCHEMA_VERSION,
        "status": "available",
        "selected_root": "main.tex",
        "reachable_files": ("main.tex",),
        "alternative_roots": (),
        "source_tree_hash": "source-hash",
        "statements": (),
        "proof_candidates": (),
        "reference_mentions": (),
        "reference_targets": (),
        "aux": AuxCompilationResult(),
        "diagnostics": (),
    }
    values.update(overrides)
    return TexExtractionResult(**values)  # type: ignore[arg-type]


@pytest.mark.parametrize("schema_version", [True, 0, 2, "1"])
def test_extraction_result_rejects_unsupported_schema(schema_version: object) -> None:
    with pytest.raises(ValueError, match="schema version"):
        _tex_result(schema_version=schema_version)


@pytest.mark.parametrize("status", ["unknown", "", 1])
def test_extraction_result_rejects_unknown_status(status: object) -> None:
    with pytest.raises(ValueError, match="unknown TeX extraction status"):
        _tex_result(status=status)


@pytest.mark.parametrize("status", ["available", "partial"])
@pytest.mark.parametrize(
    "overrides",
    [
        {"selected_root": None},
        {"selected_root": "other.tex"},
        {"source_tree_hash": None},
        {"source_tree_hash": ""},
    ],
)
def test_available_extraction_requires_source_graph_identity(
    status: str, overrides: dict[str, object]
) -> None:
    with pytest.raises(ValueError, match="selected root|source tree hash"):
        _tex_result(status=status, **overrides)


@pytest.mark.parametrize(
    "path",
    ["", "/main.tex", "../main.tex", "./main.tex", "dir//main.tex", "dir\\main.tex"],
)
def test_extraction_result_rejects_noncanonical_graph_paths(path: str) -> None:
    with pytest.raises(ValueError, match="canonical"):
        _tex_result(reachable_files=(path,))


@pytest.mark.parametrize("status", ["unavailable", "invalid"])
@pytest.mark.parametrize(
    "field",
    ["statements", "proof_candidates", "reference_mentions", "reference_targets"],
)
def test_nonavailable_extraction_rejects_hidden_semantic_graph(
    status: str, field: str
) -> None:
    with pytest.raises(ValueError, match="semantic graph"):
        _tex_result(
            status=status,
            selected_root=None,
            reachable_files=(),
            source_tree_hash=None,
            **{field: (object(),)},
        )


@pytest.mark.parametrize("status", ["unavailable", "invalid"])
def test_nonavailable_extraction_rejects_source_identity_and_aux_mappings(
    status: str,
) -> None:
    with pytest.raises(ValueError, match="source identity"):
        _tex_result(status=status)

    with pytest.raises(ValueError, match="AUX mappings"):
        _tex_result(
            status=status,
            selected_root=None,
            reachable_files=(),
            source_tree_hash=None,
            aux=AuxCompilationResult(
                status="available",
                attempt_count=1,
                engine="fixture",
                label_to_display_number={"main": "1"},
            ),
        )


def test_nonavailable_extraction_keeps_empty_aux_mapping_snapshots() -> None:
    labels: dict[str, str] = {}
    bibliography: dict[str, str] = {}
    aux = AuxCompilationResult(
        label_to_display_number=labels,
        bibliography_key_to_marker=bibliography,
    )
    result = _tex_result(
        status="unavailable",
        selected_root=None,
        reachable_files=(),
        source_tree_hash=None,
        aux=aux,
    )

    labels["late"] = "1"
    bibliography["late"] = "2"

    assert result.aux.mappings_available is False
    assert dict(result.aux.label_to_display_number) == {}
    assert dict(result.aux.bibliography_key_to_marker) == {}


def test_valid_extraction_variants_allow_empty_statements() -> None:
    assert _tex_result().status == "available"
    partial = _tex_result(
        status="partial",
        diagnostics=(
            TexSourceDiagnostic(
                code="read_failed", message="bounded", severity="error"
            ),
        ),
    )
    assert partial.partial_failure is True
    for status in ("unavailable", "invalid"):
        result = _tex_result(
            status=status,
            selected_root=None,
            reachable_files=(),
            source_tree_hash=None,
        )
        assert result.status == status


def test_unavailable_helper_rejects_malformed_status() -> None:
    with pytest.raises(ValueError, match="unknown TeX extraction status"):
        _unavailable_result((), status="typo")  # type: ignore[arg-type]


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


def test_source_graph_only_expands_exact_include_control_words(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\n"
        "\\input first\n"
        "\\include{second}\n"
        "\\subfile third\n"
        "\\includegraphics{figure}\n"
        "\\includepdf{appendix}\n"
        "\\includesvg{diagram}\n"
        "\\inputwrapper{wrapper}\n"
        "\\subfilecustom{custom}\n",
        encoding="utf-8",
    )
    for name in ("first", "second", "third"):
        (tmp_path / f"{name}.tex").write_text(name, encoding="utf-8")
    for name in ("graphics", "pdf", "svg", "wrapper", "custom"):
        (tmp_path / f"{name}.tex").write_text("not included", encoding="utf-8")

    graph = select_source_graph(tmp_path)

    assert graph is not None
    assert graph.reachable_files == (
        "main.tex",
        "first.tex",
        "second.tex",
        "third.tex",
    )
    assert not any(
        item.code == "include_missing_or_unsafe" for item in graph.diagnostics
    )


def test_source_graph_retains_lf_only_comment_semantics(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(
        "% hidden through vertical tab\v\\input{hidden}\nvisible",
        encoding="utf-8",
    )
    (tmp_path / "hidden.tex").write_text("hidden", encoding="utf-8")

    graph = select_source_graph(tmp_path)

    assert graph is not None
    assert graph.selected_root == "main.tex"
    assert graph.reachable_files == ("main.tex",)


def test_source_graph_preserves_source_admission_diagnostics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\\begin{document}x\\end{document}",
        encoding="utf-8",
    )
    unreadable = tmp_path / "unreadable.tex"
    unreadable.write_text("unreadable", encoding="utf-8")
    oversized = tmp_path / "00README-oversized.tex"
    with oversized.open("wb") as stream:
        stream.truncate(64 * 1024 * 1024 + 1)
    (tmp_path / "linked.tex").symlink_to(tmp_path / "main.tex")
    original_read_text = Path.read_text

    def fail_unreadable(path: Path, *args, **kwargs):
        if path == unreadable:
            raise PermissionError("fixture")
        if path == oversized:
            pytest.fail("rejected TeX README re-entered through root hints")
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fail_unreadable)

    graph = select_source_graph(tmp_path)

    assert graph is not None
    diagnostics = {(item.code, item.source_file) for item in graph.diagnostics}
    assert ("source_file_unreadable", "unreadable.tex") in diagnostics
    assert ("source_file_too_large", "00README-oversized.tex") in diagnostics
    assert ("source_symlink_ignored", "linked.tex") in diagnostics


def test_extraction_reads_masks_and_builds_label_and_containment_indexes_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = {
        "main.tex": (
            "\\documentclass{article}\n"
            "% \\input{ignored}\n"
            "escaped \\% remains visible\n"
            "\\input{section}\n"
            "\\begin{document}x\\end{document}\n"
        ),
        "section.tex": "\\begin{theorem}Result.\\end{theorem}\n",
        "unrelated.tex": "fragment\n",
        "00README.tex": "Compile main.tex\n",
    }
    for relative, text in sources.items():
        (tmp_path / relative).write_text(text, encoding="utf-8")

    reads: dict[str, int] = {}
    masks: dict[str, int] = {}
    graph_masks: dict[str, int] = {}
    indexes: dict[str, int] = {}
    label_scans: dict[str, int] = {}
    containment_sweeps: dict[str, int] = {}
    original_read_text = Path.read_text
    original_mask = source_graph_module.mask_latex_comments
    original_graph_mask = source_graph_module._mask_source_graph_comments
    original_line_starts = source_graph_module._line_starts
    original_label_scan = label_occurrences._scan_file_label_occurrences
    original_containment_sweep = statement_extraction._associate_contained_equations

    def counted_read_text(path: Path, *args, **kwargs):
        if path.parent == tmp_path and path.suffix == ".tex":
            reads[path.name] = reads.get(path.name, 0) + 1
        return original_read_text(path, *args, **kwargs)

    def counted_mask(text: str) -> str:
        masks[text] = masks.get(text, 0) + 1
        return original_mask(text)

    def counted_graph_mask(text: str) -> str:
        graph_masks[text] = graph_masks.get(text, 0) + 1
        return original_graph_mask(text)

    def counted_line_starts(text: str) -> tuple[int, ...]:
        indexes[text] = indexes.get(text, 0) + 1
        return original_line_starts(text)

    def reject_reindex(*args, **kwargs):
        pytest.fail("an admitted TeX source rebuilt its line-position index")

    def counted_label_scan(source_file_rel: str, content: str, **kwargs):
        label_scans[source_file_rel] = label_scans.get(source_file_rel, 0) + 1
        return original_label_scan(source_file_rel, content, **kwargs)

    def counted_containment_sweep(statements, **kwargs):
        tex_content = kwargs["tex_content"]
        containment_sweeps[tex_content] = containment_sweeps.get(tex_content, 0) + 1
        return original_containment_sweep(statements, **kwargs)

    monkeypatch.setattr(Path, "read_text", counted_read_text)
    monkeypatch.setattr(source_graph_module, "mask_latex_comments", counted_mask)
    monkeypatch.setattr(
        source_graph_module, "_mask_source_graph_comments", counted_graph_mask
    )
    monkeypatch.setattr(source_graph_module, "_line_starts", counted_line_starts)
    monkeypatch.setattr(
        label_occurrences, "_scan_file_label_occurrences", counted_label_scan
    )
    monkeypatch.setattr(
        statement_extraction,
        "_associate_contained_equations",
        counted_containment_sweep,
    )
    for module in (equation_candidates, label_occurrences, statement_extraction):
        monkeypatch.setattr(module, "line_positions", reject_reindex)
    monkeypatch.setattr(bibliography, "mask_latex_comments", reject_reindex)

    result = extract_tex_directory(tmp_path)

    assert result.reachable_files == ("main.tex", "section.tex")
    assert reads == {relative: 1 for relative in sources}
    assert masks == {text: 1 for text in sources.values()}
    assert graph_masks == {text: 1 for text in sources.values()}
    assert indexes == {text: 1 for text in sources.values()}
    assert label_scans == {"main.tex": 1, "section.tex": 1}
    assert containment_sweeps == {
        sources["main.tex"]: 1,
        sources["section.tex"]: 1,
    }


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
    labels = {"main": "4.2", "helper": "4.3"}
    compiler = FakeAuxCompiler(
        AuxCompilationResult(
            status="available",
            attempt_count=1,
            engine="fixture",
            label_to_display_number=labels,
        )
    )
    labels["main"] = "wrong"
    labels["late"] = "9.9"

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
    assert compiler.received == tmp_path
    assert compiler.calls == [tmp_path]

    delayed = next(
        proof for proof in result.proof_candidates if proof.title is not None
    )
    assert delayed.ownership.status == "resolved"
    assert delayed.ownership.claim_kind == "source_label"
    assert delayed.ownership.method == "exact_source_label"
    assert delayed.ownership.owner_statement_id == result.statements[0].tex_id
    assert delayed.ownership.claim_labels == ("main",)
    assert delayed.ownership.owner_statement_id == result.statements[0].tex_id
    unowned = next(
        proof for proof in result.proof_candidates if "no named owner" in proof.raw_tex
    )
    assert unowned.ownership.status == "none"
    assert unowned.ownership.owner_statement_id is None
    assert any(
        mention.owner_id == delayed.proof_id and mention.target_ids
        for mention in result.reference_mentions
    )

    legacy = legacy_payload_from_result(result, paper_id="1234.56789")
    assert "display_number" not in legacy["statements"][0]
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
    assert proof.ownership.status == "failed"
    assert proof.ownership.failure == "forward_owner"
    assert proof.ownership.owner_statement_id is None
    assert not any(
        candidate.ownership.owner_statement_id == result.statements[0].tex_id
        for candidate in result.proof_candidates
    )


def test_proof_source_label_does_not_trim_a_subitem_locator(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(
        r"\begin{theorem}\label{thm}Base theorem.\end{theorem}"
        r"\begin{proof}[Proof of Theorem~\ref{thm(a)}]No owner.\end{proof}",
        encoding="utf-8",
    )

    result = extract_tex_directory(tmp_path)
    ownership = result.proof_candidates[0].ownership

    assert result.statements[0].latex_label == "thm"
    assert ownership.status == "failed"
    assert ownership.claim_kind == "source_label"
    assert ownership.claim_labels == ("thm(a)",)
    assert ownership.failure == "unresolved"
    assert ownership.owner_statement_id is None


def test_exact_punctuated_source_label_resolves_with_aux_metadata(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\begin{theorem}\label{Thm.A(a)}Exact theorem.\end{theorem}"
        r"\begin{proof}[Proof of Theorem~\ref{Thm.A(a)}]Exact proof.\end{proof}",
        encoding="utf-8",
    )
    compiler = FakeAuxCompiler(
        AuxCompilationResult(
            status="available",
            attempt_count=1,
            engine="fixture",
            label_to_display_number={"Thm.A(a)": "4.2"},
        )
    )

    result = extract_tex_directory(tmp_path, aux_compiler=compiler)
    statement = result.statements[0]
    ownership = result.proof_candidates[0].ownership

    assert statement.latex_label == "Thm.A(a)"
    assert statement.display_number == "4.2"
    assert ownership.status == "resolved"
    assert ownership.method == "exact_source_label"
    assert ownership.claim_labels == ("Thm.A(a)",)
    assert ownership.owner_statement_id == statement.tex_id


def test_statement_source_aliases_are_exact_and_ordered_deduplicated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    aliases = ("thm", "(thm)", "[thm]", "thm(a)", "Thm")
    declarations = "".join(
        [r"\label{thm}", r"\label{thm}"]
        + [rf"\label{{{label}}}" for label in aliases[1:]]
    )
    proofs = "".join(
        rf"\begin{{proof}}[Proof of Theorem~\ref{{{label}}}]Proof {index}.\end{{proof}}"
        for index, label in enumerate(aliases)
    )
    (tmp_path / "main.tex").write_text(
        rf"\begin{{theorem}}{declarations}Exact aliases.\end{{theorem}}{proofs}",
        encoding="utf-8",
    )
    owner_index_calls = {"labels": 0, "numbers": 0}
    original_label_index = tex_extraction_module._owner_label_index
    original_number_index = tex_extraction_module._owner_number_index

    def counting_label_index(*args: object, **kwargs: object) -> object:
        owner_index_calls["labels"] += 1
        return original_label_index(*args, **kwargs)  # type: ignore[arg-type]

    def counting_number_index(*args: object, **kwargs: object) -> object:
        owner_index_calls["numbers"] += 1
        return original_number_index(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(
        tex_extraction_module, "_owner_label_index", counting_label_index
    )
    monkeypatch.setattr(
        tex_extraction_module, "_owner_number_index", counting_number_index
    )

    result = extract_tex_directory(tmp_path)
    statement = result.statements[0]

    assert statement.source_labels == aliases
    assert all(
        proof.ownership.status == "resolved"
        and proof.ownership.owner_statement_id == statement.tex_id
        and proof.ownership.method == "exact_source_label"
        for proof in result.proof_candidates
    )
    command_mentions = [
        mention
        for mention in result.reference_mentions
        if mention.command == "ref" and mention.owner_kind == "proof"
    ]
    assert [mention.labels[0] for mention in command_mentions] == list(aliases)
    assert all(mention.resolution_status == "linked" for mention in command_mentions)
    assert owner_index_calls == {"labels": 1, "numbers": 1}


def test_case_distinct_source_labels_and_aux_entries_resolve_independently(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\begin{theorem}\label{x}Lower owner.\end{theorem}"
        r"\begin{theorem}\label{X}Upper owner.\end{theorem}"
        r"\begin{remark}Use \ref{x} and \ref{X}.\end{remark}",
        encoding="utf-8",
    )
    compiler = FakeAuxCompiler(
        AuxCompilationResult(
            status="available",
            attempt_count=1,
            engine="fixture",
            label_to_display_number={"x": "1", "X": "2"},
        )
    )

    result = extract_tex_directory(tmp_path, aux_compiler=compiler)
    mentions = [
        mention
        for mention in result.reference_mentions
        if mention.raw_tex in {r"\ref{x}", r"\ref{X}"}
    ]
    targets = {target.target_id: target for target in result.reference_targets}

    assert [statement.display_number for statement in result.statements[:2]] == [
        "1",
        "2",
    ]
    assert [mention.labels for mention in mentions] == [("x",), ("X",)]
    assert [mention.resolution_status for mention in mentions] == ["linked", "linked"]
    assert [targets[mention.target_ids[0]].statement_id for mention in mentions] == [
        statement.tex_id for statement in result.statements[:2]
    ]


@pytest.mark.parametrize("distinct_label", ["Thm", "(thm)", "[thm]", "thm(a)"])
def test_distinct_source_label_cannot_redirect_proof_ownership(
    tmp_path: Path, distinct_label: str
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\begin{theorem}\label{thm}Owner.\end{theorem}"
        rf"\begin{{proof}}[Proof of Theorem~\ref{{{distinct_label}}}]"
        r"Distinct key.\end{proof}",
        encoding="utf-8",
    )

    result = extract_tex_directory(tmp_path)
    ownership = result.proof_candidates[0].ownership

    assert ownership.status == "failed"
    assert ownership.failure == "unresolved"
    assert ownership.claim_labels == (distinct_label,)


def test_duplicate_exact_source_label_preserves_typed_failure(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(
        r"\begin{theorem}\label{same}First.\end{theorem}"
        r"\begin{theorem}\label{same}Second.\end{theorem}"
        r"\begin{proof}[Proof of Theorem~\ref{same}]Duplicate.\end{proof}",
        encoding="utf-8",
    )

    ownership = extract_tex_directory(tmp_path).proof_candidates[0].ownership

    assert ownership.status == "failed"
    assert ownership.claim_kind == "source_label"
    assert ownership.claim_labels == ("same",)
    assert ownership.failure == "duplicate"


def test_secondary_direct_statement_label_can_own_a_proof(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(
        r"\begin{theorem}\label{primary}\label{alias(a)}Exact theorem.\end{theorem}"
        r"\begin{proof}[Proof of Theorem~\ref{alias(a)}]Alias proof.\end{proof}",
        encoding="utf-8",
    )

    result = extract_tex_directory(tmp_path)
    ownership = result.proof_candidates[0].ownership

    assert result.statements[0].latex_label == "primary"
    assert ownership.status == "resolved"
    assert ownership.method == "exact_source_label"
    assert ownership.claim_labels == ("alias(a)",)
    assert ownership.owner_statement_id == result.statements[0].tex_id


def test_multiple_explicit_owner_clauses_preserve_conflicting_claims(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\begin{theorem}\label{first}First.\end{theorem}"
        r"\begin{theorem}\label{second}Second.\end{theorem}"
        r"\begin{proof}[Proof of Theorem~\ref{first} and Theorem~\ref{second}]"
        r"Conflicting proof.\end{proof}",
        encoding="utf-8",
    )

    ownership = extract_tex_directory(tmp_path).proof_candidates[0].ownership

    assert ownership.status == "failed"
    assert ownership.claim_kind == "source_label"
    assert ownership.claim_labels == ("first", "second")
    assert ownership.failure == "conflicting"
    assert ownership.owner_statement_id is None


@pytest.mark.parametrize("aux_status", ["unavailable", "failed", "timed_out"])
def test_aux_failure_preserves_structural_statements(
    tmp_path: Path,
    aux_status: str,
) -> None:
    (tmp_path / "paper.tex").write_text(
        r"\begin{theorem}Structural theorem.\end{theorem}", encoding="utf-8"
    )
    compiler = FakeAuxCompiler(AuxCompilationResult(status=aux_status))  # type: ignore[arg-type]

    first = extract_tex_directory(tmp_path, aux_compiler=compiler)
    second = extract_tex_directory(tmp_path, aux_compiler=compiler)

    assert len(first.statements) == 1
    assert first.statements == second.statements
    assert first.statements[0].display_number is None


def test_unexpected_aux_adapter_failure_is_coarse_and_nonfatal(
    tmp_path: Path,
) -> None:
    (tmp_path / "paper.tex").write_text(
        r"\begin{theorem}Structural theorem.\end{theorem}", encoding="utf-8"
    )

    def crashing_compiler(_source_root: Path) -> AuxCompilationResult:
        raise RuntimeError("private compiler detail")

    result = extract_tex_directory(tmp_path, aux_compiler=crashing_compiler)

    assert len(result.statements) == 1
    assert result.statements[0].raw_tex == "Structural theorem."
    assert result.aux.status == "failed"
    assert result.aux.attempt_count == 0
    assert result.aux.had_errors is True
    assert result.aux.diagnostics == (
        TexSourceDiagnostic(
            code="aux_compiler_contract_failure",
            message="AUX compiler adapter failed: RuntimeError",
        ),
    )


def test_prepared_finalization_reuses_parsed_facts_and_matches_one_shot_enrichment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}"
        r"\begin{theorem}\label{owner}Owner.\end{theorem}"
        r"\begin{equation}\label{eq:one}x=y\end{equation}"
        r"\begin{proof}[Proof of Theorem 4.2]Use \eqref{eq:one}.\end{proof}"
        r"\begin{thebibliography}{9}\bibitem{key}Reference\end{thebibliography}",
        encoding="utf-8",
    )
    aux = AuxCompilationResult(
        status="available",
        attempt_count=1,
        engine="fixture",
        label_to_display_number={"owner": "4.2", "eq:one": "5.1"},
        bibliography_key_to_marker={"key": "7"},
    )
    expected = extract_tex_directory(tmp_path, aux_compiler=lambda _root: aux)
    prepared = tex_extraction_module.prepare_tex_directory(tmp_path)
    assert prepared is not None
    assert prepared.coordinates is not None
    assert all(
        not Path(fact.source_file_path).is_absolute()
        for fact in prepared.statement_facts
    )

    def reject_stable_reparse(*args, **kwargs):
        pytest.fail("prepared finalization repeated stable TeX parsing")

    monkeypatch.setattr(
        tex_extraction_module,
        "extract_reference_mentions_from_text",
        reject_stable_reparse,
    )
    monkeypatch.setattr(
        tex_extraction_module, "_proof_contracts", reject_stable_reparse
    )
    monkeypatch.setattr(
        tex_extraction_module,
        "_statement_reference_facts",
        reject_stable_reparse,
    )

    result = tex_extraction_module.finalize_tex_analysis(prepared, aux)

    assert result == expected
    assert result.statements[0].display_number == "4.2"
    assert result.proof_candidates[0].ownership.status == "resolved"
    assert any(
        target.latex_label == "eq:one" and target.display_number == "5.1"
        for target in result.reference_targets
    )
    assert any(
        target.bibliography_key == "key" and target.citation_marker == "7"
        for target in result.reference_targets
    )


def test_root_fallback_invokes_aux_once_and_uses_partial_mappings(
    tmp_path: Path,
) -> None:
    (tmp_path / "fragment.tex").write_text(
        r"\begin{theorem}\label{fragment}Fragment theorem.\end{theorem}",
        encoding="utf-8",
    )
    compiler = FakeAuxCompiler(
        AuxCompilationResult(
            status="available",
            attempt_count=1,
            engine="fixture",
            label_to_display_number={"fragment": "7"},
            had_errors=True,
        )
    )

    result = extract_tex_directory(tmp_path, aux_compiler=compiler)

    assert len(result.statements) == 1
    assert result.statements[0].display_number == "7"
    assert compiler.calls == [tmp_path]
    assert result.aux.status == "available"
    assert result.aux.had_errors is True
    assert {item.code for item in result.diagnostics} >= {"root_fallback"}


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

    assert result.proof_candidates[0].ownership.failure == "forward_owner"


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

    assert proof.ownership.status == "resolved"
    assert proof.ownership.claim_kind == "source_label"
    assert {mention.labels for mention in proof_mentions} == {("owner",), ("helper",)}
    assert all(mention.target_ids for mention in proof_mentions)


def test_prepared_containment_distinguishes_statement_proof_and_outside_equations(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\n"
        "\\begin{equation}\\label{eq:before}a=0\\end{equation}\n"
        "\\begin{theorem}\\label{thm:one}One "
        "\\begin{equation}\\label{eq:statement}a=1\\end{equation}"
        "\\end{theorem}\n"
        "\\begin{proof}Proof "
        "\\begin{equation}\\label{eq:proof}a=2\\end{equation}"
        "\\end{proof}\n"
        "\\begin{equation}\\label{eq:between}a=3\\end{equation}\n"
        "\\begin{lemma}\\label{lem:two}Two.\\end{lemma}\n"
        "\\begin{equation}\\label{eq:after}a=4\\end{equation}\n",
        encoding="utf-8",
    )

    prepared = tex_extraction_module.prepare_tex_directory(tmp_path)

    assert prepared is not None
    assert [fact.latex_label for fact in prepared.statement_facts] == [
        "thm:one",
        "lem:two",
    ]
    assert [
        (equation.owner_region, equation.labels)
        for equation in prepared.statement_facts[0].contained_equations
    ] == [
        ("statement", ("eq:statement",)),
        ("proof", ("eq:proof",)),
    ]
    assert prepared.statement_facts[1].contained_equations == ()
    assert prepared.statement_reference_facts[0].equation_labels == (
        "eq:statement",
        "eq:proof",
    )
    assert prepared.statement_reference_facts[1].equation_labels == ()
    assert [
        fact.latex_labels
        for fact in prepared.reference_facts
        if fact.target_kind == "equation"
    ] == [("eq:before",), ("eq:between",), ("eq:after",)]


def test_nested_statement_containment_is_shared_and_half_open(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\n"
        "\\begin{theorem}\\label{outer}Outer "
        "\\begin{lemma}\\label{inner}Inner "
        "\\begin{equation}\\label{eq:nested}x=1\\end{equation}"
        "\\end{lemma}"
        "\\end{theorem}"
        "\\begin{equation}\\label{eq:boundary}x=2\\end{equation}\n",
        encoding="utf-8",
    )

    prepared = tex_extraction_module.prepare_tex_directory(tmp_path)

    assert prepared is not None
    outer, inner = prepared.statement_facts
    assert outer.latex_label == "outer"
    assert inner.latex_label == "inner"
    assert [equation.labels for equation in outer.contained_equations] == [
        ("eq:nested",)
    ]
    assert [equation.labels for equation in inner.contained_equations] == [
        ("eq:nested",)
    ]
    assert [fact.equation_labels for fact in prepared.statement_reference_facts] == [
        ("eq:nested",),
        ("eq:nested",),
    ]
    standalone_equations = [
        fact for fact in prepared.reference_facts if fact.target_kind == "equation"
    ]
    assert [fact.latex_labels for fact in standalone_equations] == [("eq:boundary",)]


def test_contained_equation_projection_maps_canonical_tokens_through_aliases(
    tmp_path: Path,
) -> None:
    raw = (
        "\\documentclass{article}\n"
        "\\newcommand{\\bt}{\\begin{theorem}}\n"
        "\\newcommand{\\et}{\\end{theorem}}\n"
        "\\bt Owner "
        "\\begin{equation}\\label{eq:raw}x=1\\end{equation}"
        "\\et\n"
    )
    (tmp_path / "main.tex").write_text(raw, encoding="utf-8")

    prepared = tex_extraction_module.prepare_tex_directory(tmp_path)

    assert prepared is not None
    equation = prepared.statement_facts[0].contained_equations[0]
    expected_start = raw.index(r"\begin{equation}")
    expected_end = raw.index(r"\end{equation}") + len(r"\end{equation}")
    assert equation.raw_span == (expected_start, expected_end)
    assert raw[expected_start:expected_end] == (
        r"\begin{equation}\label{eq:raw}x=1\end{equation}"
    )
    assert equation.labels == ("eq:raw",)


@pytest.mark.parametrize(
    "equation_end",
    [r"\end{equation}", r"\end{ equation }"],
    ids=["compact-end", "spaced-end"],
)
def test_statement_local_equation_retains_equation_kind_and_owner_metadata(
    tmp_path: Path, equation_end: str
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\n"
        "\\begin{theorem}Owner "
        "\\begin{equation}\\label{eq:inside}x=y"
        f"{equation_end}"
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

    assert target.target_id == "tex-target-statement-equation-0-label-0"
    assert target.target_kind == "equation"
    assert target.latex_label == "eq:inside"
    assert target.statement_id == result.statements[0].tex_id
    assert mention.target_ids == (target.target_id,)
    assert result.statements[0].latex_label is None
    assert not any(
        row.target_kind == "label" and row.latex_label == "eq:inside"
        for row in result.reference_targets
    )


def test_aliased_equations_retain_established_reference_target_identity(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\n"
        "\\newcommand{\\be}{\\begin{equation}}\n"
        "\\newcommand{\\ee}{\\end{equation}}\n"
        "\\begin{theorem}\\label{thm:owner}Owner "
        "\\be\\label{eq:alias}x=y\\ee\\end{theorem}\n"
        "\\begin{remark}Use \\eqref{eq:alias}.\\end{remark}\n",
        encoding="utf-8",
    )

    result = extract_tex_directory(tmp_path)
    mention = next(
        item
        for item in result.reference_mentions
        if item.raw_tex == r"\eqref{eq:alias}"
    )
    target = next(
        item
        for item in result.reference_targets
        if item.target_id in mention.target_ids
    )

    assert target.target_id == "tex-target-statement-0"
    assert target.target_kind == "statement"
    assert target.statement_id == result.statements[0].tex_id == "tex-statement-0"
    assert mention.target_ids == (target.target_id,)


def test_proof_contained_aliased_equation_retains_generic_label_target(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\n"
        "\\newcommand{\\be}{\\begin{equation}}\n"
        "\\newcommand{\\ee}{\\end{equation}}\n"
        "\\begin{theorem}\\label{thm:owner}Owner.\\end{theorem}\n"
        "\\begin{proof}\\be\\label{eq:proof-alias}x=y\\ee\\end{proof}\n"
        "\\begin{remark}Use \\eqref{eq:proof-alias}.\\end{remark}\n",
        encoding="utf-8",
    )

    result = extract_tex_directory(tmp_path)
    mention = next(
        item
        for item in result.reference_mentions
        if item.raw_tex == r"\eqref{eq:proof-alias}"
    )
    target = next(
        item
        for item in result.reference_targets
        if item.target_id in mention.target_ids
    )

    assert target.target_id == "tex-target-label:main.tex:160:182"
    assert target.target_kind == "label"
    assert target.statement_id is None
    assert result.proof_candidates[0].ownership.owner_statement_id == "tex-statement-0"
    assert mention.target_ids == (target.target_id,)


def test_secondary_statement_label_resolves_to_canonical_statement_target(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}"
        "\\begin{theorem}\\label{primary}\\label{secondary}Owner.\\end{theorem}"
        "\\begin{remark}Use \\ref{secondary}.\\end{remark}",
        encoding="utf-8",
    )

    result = extract_tex_directory(tmp_path)
    mention = next(
        mention
        for mention in result.reference_mentions
        if mention.raw_tex == r"\ref{secondary}"
    )
    target = next(
        target
        for target in result.reference_targets
        if target.target_id == mention.target_ids[0]
    )

    assert mention.resolution_status == "linked"
    assert target.target_kind == "statement"
    assert target.statement_id == result.statements[0].tex_id


def test_starred_ref_retains_full_span_and_exact_linkage(tmp_path: Path) -> None:
    raw = (
        "\\documentclass{article}"
        "\\begin{theorem}\\label{Exact:Key}Owner.\\end{theorem}"
        "\\begin{remark}Use \\ref*{Exact:Key}.\\end{remark}"
    )
    (tmp_path / "main.tex").write_text(raw, encoding="utf-8")

    result = extract_tex_directory(tmp_path)
    mention = next(
        mention
        for mention in result.reference_mentions
        if mention.raw_tex.startswith(r"\ref*")
    )

    assert mention.command == "ref"
    assert mention.labels == ("Exact:Key",)
    assert mention.resolution_status == "linked"
    assert raw[mention.span.char_start : mention.span.char_end] == r"\ref*{Exact:Key}"


def test_distinct_labels_and_byte_identical_source_copies_are_retained(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}"
        "\\begin{theorem}\\label{one}Same.\\end{theorem}"
        "\\begin{theorem}\\label{two}Same.\\end{theorem}"
        "\\input{copy-a}\\input{copy-b}",
        encoding="utf-8",
    )
    copied = (
        "\\begin{lemma}Copied."
        "\\begin{equation}\\label{eq:copy}x=y\\end{equation}"
        "\\end{lemma}"
        "\\begin{proof}Use \\eqref{eq:copy}.\\end{proof}"
    )
    (tmp_path / "copy-a.tex").write_text(copied, encoding="utf-8")
    (tmp_path / "copy-b.tex").write_text(copied, encoding="utf-8")

    result = extract_tex_directory(tmp_path)

    assert [item.latex_label for item in result.statements[:2]] == ["one", "two"]
    assert sum("Copied." in item.raw_tex for item in result.statements) == 2
    assert {item.span.source_file for item in result.statements[2:]} == {
        "copy-a.tex",
        "copy-b.tex",
    }
    assert len(result.proof_candidates) == 2
    assert (
        len(
            [
                mention
                for mention in result.reference_mentions
                if mention.raw_tex == r"\eqref{eq:copy}"
            ]
        )
        == 2
    )
    assert (
        len(
            [
                target
                for target in result.reference_targets
                if target.target_kind == "equation" and target.latex_label == "eq:copy"
            ]
        )
        == 2
    )


def test_multi_item_commands_retain_full_raw_spans_and_source_order(
    tmp_path: Path,
) -> None:
    raw = (
        "\\documentclass{article}\n"
        "\\begin{theorem}\\label{a}A.\\end{theorem}\n"
        "\\begin{lemma}\\label{b}B.\\end{lemma}\n"
        "\\begin{remark}\\cite{x,y} then \\ref{a,b}.\\end{remark}\n"
        "\\begin{thebibliography}{9}\\bibitem{x}X\\bibitem{y}Y"
        "\\end{thebibliography}\n"
    )
    (tmp_path / "main.tex").write_text(raw, encoding="utf-8")

    result = extract_tex_directory(tmp_path)
    mentions = [
        mention
        for mention in result.reference_mentions
        if mention.owner_id == result.statements[2].tex_id
    ]

    assert [mention.raw_tex for mention in mentions] == [
        r"\cite{x,y}",
        r"\cite{x,y}",
        r"\ref{a,b}",
        r"\ref{a,b}",
    ]
    assert [mention.labels for mention in mentions] == [
        ("x",),
        ("y",),
        ("a",),
        ("b",),
    ]
    assert [mention.span.char_start for mention in mentions] == sorted(
        mention.span.char_start for mention in mentions
    )
    assert all(
        raw[mention.span.char_start : mention.span.char_end] == mention.raw_tex
        for mention in mentions
    )


def test_delayed_proof_uses_canonical_resolver_for_all_target_kinds(
    tmp_path: Path,
) -> None:
    raw = (
        "\\documentclass{article}\n"
        "\\begin{theorem}\\label{owner}Owner.\\end{theorem}\n"
        "\\begin{equation}\\label{eq:one}x=y\\end{equation}\n"
        "Separating prose.\n"
        "\\begin{proof}[Proof of Theorem~\\ref{owner}]"
        "Use \\eqref{eq:one} and \\cite{key}.\\end{proof}\n"
        "\\begin{thebibliography}{9}\\bibitem{key}Reference"
        "\\end{thebibliography}\n"
    )
    (tmp_path / "main.tex").write_text(raw, encoding="utf-8")

    result = extract_tex_directory(tmp_path)
    proof = result.proof_candidates[0]
    mentions = [
        mention
        for mention in result.reference_mentions
        if mention.owner_id == proof.proof_id
    ]
    target_kinds = {
        target.target_kind
        for mention in mentions
        for target in result.reference_targets
        if target.target_id in mention.target_ids
    }

    assert proof.ownership.status == "resolved"
    assert proof.ownership.claim_kind == "source_label"
    assert {mention.raw_tex for mention in mentions} == {
        r"\ref{owner}",
        r"\eqref{eq:one}",
        r"\cite{key}",
    }
    assert target_kinds == {"statement", "equation", "bibliography"}


def test_repeated_include_expands_mentions_and_equation_targets_by_occurrence(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\\input{sub}\\input{sub}", encoding="utf-8"
    )
    (tmp_path / "sub.tex").write_text(
        "\\begin{equation}\\label{eq:repeat}x=y\\end{equation}"
        "\\begin{remark}Use \\eqref{eq:repeat}.\\end{remark}",
        encoding="utf-8",
    )

    result = extract_tex_directory(tmp_path)
    mentions = [
        mention
        for mention in result.reference_mentions
        if mention.raw_tex == r"\eqref{eq:repeat}"
    ]
    targets = [
        target
        for target in result.reference_targets
        if target.target_kind == "equation" and target.latex_label == "eq:repeat"
    ]

    assert len(mentions) == 2
    assert len(targets) == 2
    assert [target.document_position for target in targets] == sorted(
        target.document_position for target in targets
    )
    assert {mention.target_ids[0] for mention in mentions} == {
        target.target_id for target in targets
    }
    for mention in mentions:
        target = next(
            target for target in targets if target.target_id == mention.target_ids[0]
        )
        assert (
            mention.document_position.source_occurrence
            == target.document_position.source_occurrence
        )


def test_research_serializer_preserves_standalone_equation_and_null_marker_bibliography(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\n"
        "\\begin{equation}\\label{eq:one}x=y\\end{equation}\n"
        "\\begin{remark}Use \\cite{key} before \\eqref{eq:one}.\\end{remark}\n"
        "\\begin{thebibliography}{9}\\bibitem{key}Reference"
        "\\end{thebibliography}\n",
        encoding="utf-8",
    )

    payload = legacy_payload_from_result(
        extract_tex_directory(tmp_path), paper_id="test"
    )
    references = payload["statements"][0]["references"]

    assert [reference["raw"] for reference in references] == [
        r"\eqref{eq:one}",
        r"\cite{key}",
    ]
    assert [reference["target_index"] for reference in references] == [1, 0]
    assert [item["object_type"] for item in payload["ref_objects"]] == [
        "bibliography",
        "equation",
    ]
    assert payload["ref_objects"][0]["citation_marker"] is None
    assert payload["ref_objects"][1]["latex_label"] == "eq:one"


def test_repeated_include_expands_bibliography_spans_by_occurrence(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\\input{sub}\\input{sub}", encoding="utf-8"
    )
    sub_source = (
        "\\begin{remark}Use \\cite{key}.\\end{remark}"
        "\\begin{thebibliography}{9}\\bibitem{key}Reference"
        "\\end{thebibliography}"
    )
    (tmp_path / "sub.tex").write_text(sub_source, encoding="utf-8")

    result = extract_tex_directory(tmp_path)
    mentions = [
        mention
        for mention in result.reference_mentions
        if mention.raw_tex == r"\cite{key}"
    ]
    targets = [
        target
        for target in result.reference_targets
        if target.target_kind == "bibliography" and target.bibliography_key == "key"
    ]

    assert len(mentions) == 2
    assert len(targets) == 2
    assert len({target.semantic_id for target in targets}) == 1
    assert len({target.bibliography_resolution_id for target in targets}) == 1
    assert all(target.span is not None for target in targets)
    assert all(
        sub_source[target.span.char_start : target.span.char_end] == target.raw_tex
        for target in targets
        if target.span is not None
    )
    assert {mention.target_ids[0] for mention in mentions} == {
        target.target_id for target in targets
    }


def test_copied_bibliography_entries_remain_distinct_and_safely_ambiguous(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\\input{copy-a}\\input{copy-b}", encoding="utf-8"
    )
    copied = (
        "\\begin{remark}Use \\cite{key}.\\end{remark}"
        "\\begin{thebibliography}{9}\\bibitem{key}Reference"
        "\\end{thebibliography}"
    )
    (tmp_path / "copy-a.tex").write_text(copied, encoding="utf-8")
    (tmp_path / "copy-b.tex").write_text(copied, encoding="utf-8")

    result = extract_tex_directory(tmp_path)
    mentions = [
        mention
        for mention in result.reference_mentions
        if mention.raw_tex == r"\cite{key}"
    ]
    targets = [
        target
        for target in result.reference_targets
        if target.target_kind == "bibliography" and target.bibliography_key == "key"
    ]

    assert [mention.resolution_status for mention in mentions] == [
        "ambiguous",
        "ambiguous",
    ]
    assert {
        target.span.source_file for target in targets if target.span is not None
    } == {
        "copy-a.tex",
        "copy-b.tex",
    }


def test_compatible_bibliography_representations_share_one_resolution_identity(
    tmp_path: Path,
) -> None:
    main_source = (
        r"\documentclass{article}\bibliography{refs}"
        r"\begin{remark}Use \cite{same}.\end{remark}"
        r"\begin{thebibliography}{9}\bibitem{same}Inline reference."
        r"\end{thebibliography}"
    )
    bbl_source = r"\bibitem{same}Compiled reference."
    bib_source = "@article{same,\n  title={Originating reference},\n}\n"
    (tmp_path / "main.tex").write_text(main_source, encoding="utf-8")
    (tmp_path / "main.bbl").write_text(bbl_source, encoding="utf-8")
    (tmp_path / "refs.bib").write_text(bib_source, encoding="utf-8")
    compiler = FakeAuxCompiler(
        AuxCompilationResult(
            status="available",
            attempt_count=1,
            engine="fixture",
            bibliography_key_to_marker={"SAME": "7"},
        )
    )

    result = extract_tex_directory(tmp_path, aux_compiler=compiler)
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == r"\cite{same}"
    )
    targets = [
        target
        for target in result.reference_targets
        if target.target_kind == "bibliography" and target.bibliography_key == "same"
    ]

    assert mention.resolution_status == "linked"
    assert mention.candidate_count == 1
    assert len(targets) == 3
    assert {target.source_file_rel for target in targets} == {
        "main.tex",
        "main.bbl",
        "refs.bib",
    }
    assert len({target.semantic_id for target in targets}) == 3
    assert {target.bibliography_resolution_id for target in targets} == {
        "bibliography-key:same"
    }
    assert {target.citation_marker for target in targets} == {"7"}
    assert not any(target.provenance == "aux_bibcite" for target in targets)
    for target in targets:
        assert target.span is not None
        assert target.line_number == target.span.line_start
        source = {
            "main.tex": main_source,
            "main.bbl": bbl_source,
            "refs.bib": bib_source,
        }[target.source_file_rel or ""]
        assert source[target.span.char_start : target.span.char_end] == target.raw_tex


def test_inline_and_referenced_bib_without_compiled_edge_remain_ambiguous(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}"
        r"\begin{thebibliography}{1}"
        r"\bibitem{same}Completely different inline work."
        r"\end{thebibliography}"
        r"\bibliography{refs}"
        r"\begin{remark}Use \cite{same}.\end{remark}",
        encoding="utf-8",
    )
    (tmp_path / "refs.bib").write_text(
        "@article{same, title={Unrelated database work}}\n", encoding="utf-8"
    )

    result = extract_tex_directory(tmp_path)
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == r"\cite{same}"
    )
    targets = [
        target
        for target in result.reference_targets
        if target.target_kind == "bibliography" and target.bibliography_key == "same"
    ]

    assert mention.resolution_status == "ambiguous"
    assert mention.candidate_count == 2
    assert [target.source_file_rel for target in targets] == [
        "main.tex",
        "refs.bib",
    ]
    assert [target.bibliography_resolution_id for target in targets] == [
        target.semantic_id for target in targets
    ]


def test_duplicate_bibtex_declarations_remain_deterministically_ambiguous(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}\bibliography{first,second}"
        r"\begin{remark}Use \cite{same}.\end{remark}",
        encoding="utf-8",
    )
    (tmp_path / "first.bib").write_text(
        "@article{same, title={First}}\n", encoding="utf-8"
    )
    (tmp_path / "second.bib").write_text(
        "@book{same, title={Second}}\n", encoding="utf-8"
    )

    result = extract_tex_directory(tmp_path)
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == r"\cite{same}"
    )
    targets = [
        target
        for target in result.reference_targets
        if target.target_kind == "bibliography" and target.bibliography_key == "same"
    ]

    assert mention.resolution_status == "ambiguous"
    assert mention.candidate_count == 2
    assert [target.source_file_rel for target in targets] == [
        "first.bib",
        "second.bib",
    ]
    assert [target.bibliography_resolution_id for target in targets] == [
        target.semantic_id for target in targets
    ]


def test_included_bibliography_resource_links_to_selected_root_bbl(
    tmp_path: Path,
) -> None:
    (tmp_path / "chapters").mkdir()
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}\input{chapters/chapter}", encoding="utf-8"
    )
    (tmp_path / "chapters" / "chapter.tex").write_text(
        r"\bibliography{../refs}\begin{remark}Use \cite{same}.\end{remark}",
        encoding="utf-8",
    )
    (tmp_path / "main.bbl").write_text(
        r"\bibitem{same}Compiled reference.", encoding="utf-8"
    )
    bib_text = "% header\n@article{same, title={Source reference}}\n"
    (tmp_path / "refs.bib").write_text(bib_text, encoding="utf-8")

    result = extract_tex_directory(tmp_path)
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == r"\cite{same}"
    )
    targets = [
        target
        for target in result.reference_targets
        if target.target_kind == "bibliography" and target.bibliography_key == "same"
    ]

    assert mention.resolution_status == "linked"
    assert mention.candidate_count == 1
    assert {target.source_file_rel for target in targets} == {"main.bbl", "refs.bib"}
    assert len({target.semantic_id for target in targets}) == 2
    assert {target.bibliography_resolution_id for target in targets} == {
        "bibliography-key:same"
    }
    bib_target = next(
        target for target in targets if target.source_file_rel == "refs.bib"
    )
    char_start = bib_text.index("@article")
    char_end = bib_text.index("}\n", char_start) + 1
    assert bib_target.semantic_id == (
        f"bibliography:refs.bib:same:{char_start}:{char_end}"
    )
    assert bib_target.raw_tex == bib_text[char_start:char_end]
    assert bib_target.span is not None
    assert bib_target.span.source_file == "refs.bib"
    assert (bib_target.span.char_start, bib_target.span.char_end) == (
        char_start,
        char_end,
    )
    assert (bib_target.span.line_start, bib_target.span.line_end) == (2, 2)


def test_equivalent_bibliography_resource_spellings_share_one_concrete_identity(
    tmp_path: Path,
) -> None:
    (tmp_path / "chapters").mkdir()
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}\bibliography{refs,./refs}"
        r"\input{chapters/chapter}",
        encoding="utf-8",
    )
    (tmp_path / "chapters" / "chapter.tex").write_text(
        r"\bibliography{../refs}\begin{remark}Use \cite{same}.\end{remark}",
        encoding="utf-8",
    )
    (tmp_path / "main.bbl").write_text(
        r"\bibitem{same}Compiled reference.", encoding="utf-8"
    )
    (tmp_path / "refs.bib").write_text(
        "@article{same, title={Source reference}}\n", encoding="utf-8"
    )

    result = extract_tex_directory(tmp_path)
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == r"\cite{same}"
    )
    targets = [
        target
        for target in result.reference_targets
        if target.target_kind == "bibliography" and target.bibliography_key == "same"
    ]

    assert mention.resolution_status == "linked"
    assert mention.candidate_count == 1
    assert [target.source_file_rel for target in targets].count("refs.bib") == 1
    assert {target.source_file_rel for target in targets} == {"main.bbl", "refs.bib"}


def test_bibliography_resources_resolving_outside_source_root_are_not_read(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "source"
    source_root.mkdir()
    outside = tmp_path / "outside.bib"
    outside.write_text("@article{escape, title={Outside}}\n", encoding="utf-8")
    (source_root / "linked.bib").symlink_to(outside)
    (source_root / "main.tex").write_text(
        r"\documentclass{article}\bibliography{../outside,linked}"
        r"\begin{remark}Use \cite{escape}.\end{remark}",
        encoding="utf-8",
    )

    result = extract_tex_directory(source_root)
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == r"\cite{escape}"
    )
    targets = [
        target
        for target in result.reference_targets
        if target.target_kind == "bibliography" and target.bibliography_key == "escape"
    ]

    assert mention.resolution_status == "unlinked"
    assert mention.candidate_count == 0
    assert targets == []


@pytest.mark.parametrize("escape_kind", ["final_symlink", "intermediate_symlink"])
def test_unsafe_included_bibliography_does_not_link_root_fallback_to_bbl(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    escape_kind: str,
) -> None:
    source_root = tmp_path / "source"
    chapters = source_root / "chapters"
    chapters.mkdir(parents=True)
    outside_text = "@article{same, title={Outside sentinel reference}}\n"
    outside_path = tmp_path / "outside.bib"
    outside_path.write_text(outside_text, encoding="utf-8")
    if escape_kind == "final_symlink":
        bibliography_token = "refs"
        (chapters / "refs.bib").symlink_to(outside_path)
    else:
        bibliography_token = "bridge/../source/refs"
        outside_dir = tmp_path / "outside"
        outside_dir.mkdir()
        (chapters / "bridge").symlink_to(outside_dir, target_is_directory=True)
    (source_root / "main.tex").write_text(
        r"\documentclass{article}\input{chapters/chapter}", encoding="utf-8"
    )
    (chapters / "chapter.tex").write_text(
        rf"\bibliography{{{bibliography_token}}}"
        r"\begin{remark}Use \cite{same}.\end{remark}",
        encoding="utf-8",
    )
    (source_root / "main.bbl").write_text(
        r"\bibitem{same}Compiled reference.", encoding="utf-8"
    )
    root_bib_text = "@article{same, title={Unrelated root fallback}}\n"
    (source_root / "refs.bib").write_text(root_bib_text, encoding="utf-8")

    real_read_text = Path.read_text

    def reject_outside_read(
        path: Path, encoding: str | None = None, errors: str | None = None
    ) -> str:
        if path.resolve() == outside_path:
            pytest.fail("bibliography extraction read an out-of-root resource")
        return real_read_text(path, encoding=encoding, errors=errors)

    monkeypatch.setattr(Path, "read_text", reject_outside_read)
    result = extract_tex_directory(source_root)
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == r"\cite{same}"
    )
    targets = [
        target
        for target in result.reference_targets
        if target.target_kind == "bibliography" and target.bibliography_key == "same"
    ]

    assert result.selected_root == "main.tex"
    assert result.reachable_files == ("main.tex", "chapters/chapter.tex")
    assert mention.resolution_status == "ambiguous"
    assert mention.candidate_count == 2
    assert [target.source_file_rel for target in targets] == ["main.bbl", "refs.bib"]
    assert [target.bibliography_resolution_id for target in targets] == [
        target.semantic_id for target in targets
    ]
    root_target = targets[1]
    assert root_target.raw_tex == root_bib_text.rstrip()
    assert root_target.span is not None
    assert root_target.span.source_file == "refs.bib"
    assert root_target.semantic_id == (
        f"bibliography:refs.bib:same:0:{len(root_bib_text.rstrip())}"
    )
    assert all("Outside sentinel" not in (target.raw_tex or "") for target in targets)
    assert all(target.source_file_rel != "chapters/refs.bib" for target in targets)


def test_selected_bbl_symlink_keeps_compatibility_with_canonical_source_identity(
    tmp_path: Path,
) -> None:
    (tmp_path / "build").mkdir()
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}\bibliography{refs}"
        r"\begin{remark}Use \cite{same}.\end{remark}",
        encoding="utf-8",
    )
    compiled_bbl = tmp_path / "build" / "compiled.bbl"
    compiled_bbl.write_text(r"\bibitem{same}Compiled reference.", encoding="utf-8")
    (tmp_path / "main.bbl").symlink_to(compiled_bbl)
    (tmp_path / "refs.bib").write_text(
        "@article{same, title={Source reference}}\n", encoding="utf-8"
    )

    result = extract_tex_directory(tmp_path)
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == r"\cite{same}"
    )
    targets = [
        target
        for target in result.reference_targets
        if target.target_kind == "bibliography" and target.bibliography_key == "same"
    ]

    assert mention.resolution_status == "linked"
    assert mention.candidate_count == 1
    assert {target.source_file_rel for target in targets} == {
        "build/compiled.bbl",
        "refs.bib",
    }
    assert {target.bibliography_resolution_id for target in targets} == {
        "bibliography-key:same"
    }


def test_included_inline_bibliography_links_to_selected_root_bbl(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}\input{chapter}", encoding="utf-8"
    )
    chapter_source = (
        r"\begin{remark}Use \cite{same}.\end{remark}"
        r"\begin{thebibliography}{1}\bibitem{same}Inline reference."
        r"\end{thebibliography}"
    )
    (tmp_path / "chapter.tex").write_text(chapter_source, encoding="utf-8")
    (tmp_path / "main.bbl").write_text(
        r"\bibitem{same}Compiled reference.", encoding="utf-8"
    )

    result = extract_tex_directory(tmp_path)
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == r"\cite{same}"
    )
    targets = [
        target
        for target in result.reference_targets
        if target.target_kind == "bibliography" and target.bibliography_key == "same"
    ]

    assert mention.resolution_status == "linked"
    assert mention.candidate_count == 1
    assert {target.source_file_rel for target in targets} == {
        "chapter.tex",
        "main.bbl",
    }
    assert len({target.semantic_id for target in targets}) == 2
    assert len({target.bibliography_resolution_id for target in targets}) == 1


def test_compiled_bridge_does_not_hide_duplicate_bibtex_occurrences(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}\bibliography{refs}"
        r"\begin{remark}Use \cite{same}.\end{remark}",
        encoding="utf-8",
    )
    (tmp_path / "main.bbl").write_text(
        r"\bibitem{same}Compiled reference.", encoding="utf-8"
    )
    (tmp_path / "refs.bib").write_text(
        "@article{same, title={First}}\n@book{same, title={Second}}\n",
        encoding="utf-8",
    )

    result = extract_tex_directory(tmp_path)
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == r"\cite{same}"
    )
    targets = [
        target
        for target in result.reference_targets
        if target.target_kind == "bibliography" and target.bibliography_key == "same"
    ]

    assert mention.resolution_status == "ambiguous"
    assert mention.candidate_count == 3
    assert len(targets) == 3
    assert [target.bibliography_resolution_id for target in targets] == [
        target.semantic_id for target in targets
    ]
    assert all(target.span is not None for target in targets)


def test_compiled_bridge_does_not_choose_between_explicit_bib_resources(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}\bibliography{first,second}"
        r"\begin{remark}Use \cite{same}.\end{remark}",
        encoding="utf-8",
    )
    (tmp_path / "main.bbl").write_text(
        r"\bibitem{same}Compiled reference.", encoding="utf-8"
    )
    (tmp_path / "first.bib").write_text(
        "@article{same, title={First}}\n", encoding="utf-8"
    )
    (tmp_path / "second.bib").write_text(
        "@book{same, title={Second}}\n", encoding="utf-8"
    )

    result = extract_tex_directory(tmp_path)
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == r"\cite{same}"
    )
    targets = [
        target
        for target in result.reference_targets
        if target.target_kind == "bibliography" and target.bibliography_key == "same"
    ]

    assert mention.resolution_status == "ambiguous"
    assert mention.candidate_count == 3
    assert {target.source_file_rel for target in targets} == {
        "main.bbl",
        "first.bib",
        "second.bib",
    }
    assert [target.bibliography_resolution_id for target in targets] == [
        target.semantic_id for target in targets
    ]


@pytest.mark.parametrize("duplicate_layer", ["inline", "bbl"])
def test_duplicate_compiled_layer_blocks_cross_layer_compatibility(
    tmp_path: Path,
    duplicate_layer: str,
) -> None:
    inline = (
        r"\begin{thebibliography}{2}"
        r"\bibitem{same}First inline.\bibitem{same}Second inline."
        r"\end{thebibliography}"
        if duplicate_layer == "inline"
        else ""
    )
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}\bibliography{refs}"
        r"\begin{remark}Use \cite{same}.\end{remark}" + inline,
        encoding="utf-8",
    )
    bbl = (
        r"\bibitem{same}First compiled.\bibitem{same}Second compiled."
        if duplicate_layer == "bbl"
        else r"\bibitem{same}Compiled reference."
    )
    (tmp_path / "main.bbl").write_text(bbl, encoding="utf-8")
    (tmp_path / "refs.bib").write_text(
        "@article{same, title={Source reference}}\n", encoding="utf-8"
    )

    result = extract_tex_directory(tmp_path)
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == r"\cite{same}"
    )
    targets = [
        target
        for target in result.reference_targets
        if target.target_kind == "bibliography" and target.bibliography_key == "same"
    ]

    expected_count = 4 if duplicate_layer == "inline" else 3
    assert mention.resolution_status == "ambiguous"
    assert mention.candidate_count == expected_count
    assert len(targets) == expected_count
    assert [target.bibliography_resolution_id for target in targets] == [
        target.semantic_id for target in targets
    ]


def test_commented_resource_is_fallback_only_while_escaped_percent_stays_active(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\n"
        "% \\bibliography{a-ignored}\n"
        "\\% \\bibliography{z-active}\n"
        "\\begin{remark}Use \\cite{same}.\\end{remark}\n",
        encoding="utf-8",
    )
    (tmp_path / "main.bbl").write_text(
        r"\bibitem{same}Compiled reference.", encoding="utf-8"
    )
    (tmp_path / "z-active.bib").write_text(
        "@article{same, title={Active}}\n", encoding="utf-8"
    )
    (tmp_path / "a-ignored.bib").write_text(
        "@article{same, title={Commented fallback}}\n", encoding="utf-8"
    )

    result = extract_tex_directory(tmp_path)
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == r"\cite{same}"
    )
    targets = [
        target
        for target in result.reference_targets
        if target.target_kind == "bibliography" and target.bibliography_key == "same"
    ]

    targets_by_source = {target.source_file_rel: target for target in targets}
    assert set(targets_by_source) == {
        "main.bbl",
        "z-active.bib",
        "a-ignored.bib",
    }
    assert mention.resolution_status == "ambiguous"
    assert mention.candidate_count == 2
    assert (
        targets_by_source["main.bbl"].bibliography_resolution_id
        == targets_by_source["z-active.bib"].bibliography_resolution_id
    )
    assert (
        targets_by_source["a-ignored.bib"].bibliography_resolution_id
        == targets_by_source["a-ignored.bib"].semantic_id
    )


def test_fallback_bib_does_not_join_selected_compilation(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}\bibliography{refs}"
        r"\begin{remark}Use \cite{same}.\end{remark}",
        encoding="utf-8",
    )
    (tmp_path / "main.bbl").write_text(
        r"\bibitem{same}Compiled reference.", encoding="utf-8"
    )
    (tmp_path / "refs.bib").write_text(
        "@article{same, title={Referenced}}\n", encoding="utf-8"
    )
    (tmp_path / "extra.bib").write_text(
        "@book{same, title={Fallback}}\n", encoding="utf-8"
    )

    result = extract_tex_directory(tmp_path)
    mention = next(
        item for item in result.reference_mentions if item.raw_tex == r"\cite{same}"
    )
    targets = [
        target
        for target in result.reference_targets
        if target.target_kind == "bibliography" and target.bibliography_key == "same"
    ]

    assert mention.resolution_status == "ambiguous"
    assert mention.candidate_count == 2
    targets_by_source = {target.source_file_rel: target for target in targets}
    assert set(targets_by_source) == {"main.bbl", "refs.bib", "extra.bib"}
    assert (
        targets_by_source["main.bbl"].bibliography_resolution_id
        == targets_by_source["refs.bib"].bibliography_resolution_id
    )
    assert (
        targets_by_source["extra.bib"].bibliography_resolution_id
        == targets_by_source["extra.bib"].semantic_id
    )


def test_semantic_group_items_resolve_and_serialize_independently(
    tmp_path: Path,
) -> None:
    group = "[AB16, CD17, Theorem 2.1]"
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}"
        f"\\begin{{remark}}By {group}.\\end{{remark}}"
        "\\begin{thebibliography}{9}"
        "\\bibitem{AB16}First\\bibitem{CD17}Second"
        "\\end{thebibliography}",
        encoding="utf-8",
    )

    result = extract_tex_directory(tmp_path)
    mentions = [
        mention for mention in result.reference_mentions if mention.raw_tex == group
    ]
    payload = legacy_payload_from_result(result, paper_id="test")
    references = payload["statements"][0]["references"]

    assert [mention.citation_items for mention in mentions] == [
        ("AB16",),
        ("CD17",),
    ]
    assert [mention.resolution_status for mention in mentions] == ["linked", "linked"]
    assert (
        len({(mention.span.char_start, mention.span.char_end) for mention in mentions})
        == 1
    )
    assert [reference["raw"] for reference in references] == [
        r"\cite{AB16}",
        r"\cite{CD17}",
    ]
    assert [reference["target_index"] for reference in references] == [0, 1]
    assert [item["bib_key"] for item in payload["ref_objects"]] == ["AB16", "CD17"]


def test_generic_label_ref_object_is_interned_once_in_source_order(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\n"
        "\\label{generic:key}\n"
        "\\begin{remark}Use \\ref{generic:key} twice: \\ref{generic:key}."
        "\\end{remark}\n",
        encoding="utf-8",
    )

    payload = legacy_payload_from_result(
        extract_tex_directory(tmp_path), paper_id="test"
    )

    references = payload["statements"][0]["references"]
    assert len(references) == 1
    assert references[0]["target_collection"] == "ref_objects"
    assert references[0]["target_index"] == 0
    assert payload["ref_objects"] == [
        {
            "index": 0,
            "object_type": "label",
            "provenance": "source_registry",
            "latex_label": "generic:key",
            "source_file": "main.tex",
            "source_file_rel": "main.tex",
            "line_number": 2,
            "line_context": {
                "prev": "\\documentclass{article}",
                "line": "\\label{generic:key}",
                "next": "",
            },
            "content_excerpt": (
                "\\documentclass{article}\n"
                "\\label{generic:key}\n"
                "\\begin{remark}Use \\ref{generic:key} twice: "
                "\\ref{generic:key}.\\end{remark}"
            ),
        }
    ]


def test_concrete_non_math_target_is_canonical_but_not_historical_ref_object(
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
    assert legacy["ref_objects"] == []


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


def test_synthetic_case_fixture_reuses_one_structural_scan_per_normalized_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_root = (
        Path(__file__).resolve().parents[2]
        / "fixtures"
        / "research_statement_compatibility"
        / "2012.40009"
        / "source"
    )

    scan_count = 0
    original_scan = tex_extraction_module.scan_latex_document

    def counted_scan(*args, **kwargs):
        nonlocal scan_count
        scan_count += 1
        return original_scan(*args, **kwargs)

    def reject_rescan(*args, **kwargs):
        pytest.fail("normalized source was structurally rescanned by a consumer")

    monkeypatch.setattr(tex_extraction_module, "scan_latex_document", counted_scan)
    monkeypatch.setattr(statement_extraction, "scan_latex_document", reject_rescan)
    monkeypatch.setattr(equation_candidates, "scan_latex_document", reject_rescan)

    result = extract_tex_directory(source_root)
    payload = legacy_payload_from_result(result, paper_id="2012.40009")

    # Baseline profiling built 43 full scans for this one-file fixture. The live
    # path now constructs one normalized-file scan and filters it downstream.
    assert scan_count == len(result.reachable_files)
    assert payload["paper_id"] == "2012.40009"
    assert len(payload["statements"]) == 20
    assert [row["index"] for row in payload["statements"]] == list(range(20))
    assert all(
        {
            "index",
            "type",
            "label",
            "statement",
            "proof",
            "source_file",
            "source_file_rel",
            "line_number",
            "references",
        }
        == set(row)
        for row in payload["statements"]
    )
    assert all(
        not any(key.startswith("_") for key in row) for row in payload["statements"]
    )
    assert {"source_files", "source_files_rel", "ref_objects", "aux_compile"} <= set(
        payload
    )
    assert "schema_version" not in payload
    assert "selected_root" not in payload


def test_multi_number_equation_targets_keep_label_number_pairs(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"""
\documentclass{article}\begin{document}
\begin{align}
x &= 1 \tag{1.1}\label{eq:a}\\
y &= 2 \tag{1.2}\label{eq:b}
\end{align}
\begin{remark}Equation (1.2) agrees with \eqref{eq:b}.\end{remark}
\end{document}
""",
        encoding="utf-8",
    )
    compiler = FakeAuxCompiler(
        AuxCompilationResult(
            status="available",
            attempt_count=1,
            engine="fixture",
            label_to_display_number={"eq:a": "1.1", "eq:b": "1.2"},
        )
    )

    result = extract_tex_directory(
        tmp_path,
        aux_compiler=compiler,
        reference_policy=ReferencePolicy(profile="gold"),
    )
    mentions = [
        mention
        for mention in result.reference_mentions
        if mention.raw_tex in {"Equation (1.2)", r"\eqref{eq:b}"}
    ]
    targets = {target.target_id: target for target in result.reference_targets}

    assert len(mentions) == 2
    assert all(mention.resolution_status == "linked" for mention in mentions)
    assert all(
        targets[mention.target_ids[0]].display_number == "1.2" for mention in mentions
    )


def test_aux_labels_containing_occurrence_text_keep_distinct_identity(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"""
\documentclass{article}\begin{document}
\begin{remark}Compare \eqref{x-occurrence-a} and \eqref{x-occurrence-b}.\end{remark}
\end{document}
""",
        encoding="utf-8",
    )
    compiler = FakeAuxCompiler(
        AuxCompilationResult(
            status="available",
            attempt_count=1,
            engine="fixture",
            label_to_display_number={
                "x-occurrence-a": "1",
                "x-occurrence-b": "2",
            },
        )
    )

    result = extract_tex_directory(tmp_path, aux_compiler=compiler)
    mentions = [
        mention
        for mention in result.reference_mentions
        if mention.raw_tex.startswith(r"\eqref{x-occurrence-")
    ]
    targets = {target.target_id: target for target in result.reference_targets}

    assert [mention.resolution_status for mention in mentions] == ["linked", "linked"]
    assert [targets[mention.target_ids[0]].latex_label for mention in mentions] == [
        "x-occurrence-a",
        "x-occurrence-b",
    ]
