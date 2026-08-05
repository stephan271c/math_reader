from __future__ import annotations

from pathlib import Path

import pytest

from doc_processing.tex_source import (
    AuxCompilationResult,
    AuxLabelMappingEvidence,
    extract_tex_directory,
)


def _aux(
    labels: dict[str, str],
    *,
    origin: str = "fresh_success",
    consistent: bool = True,
) -> AuxCompilationResult:
    evidence = {}
    for label, number in labels.items():
        current_attempt = origin != "retained_source"
        evidence[label] = AuxLabelMappingEvidence(
            source_label=label,
            display_number=number,
            origin=origin,  # type: ignore[arg-type]
            aux_file="main.aux",
            compile_target="main.tex" if current_attempt else None,
            engine="pdflatex" if current_attempt else None,
            attempt_ordinal=1 if current_attempt else None,
            internally_consistent=consistent,
        )
    return AuxCompilationResult(
        status="available",
        attempt_count=1,
        engine="pdflatex" if origin != "retained_source" else None,
        label_to_display_number=labels,
        label_mapping_evidence=evidence,
        had_errors=origin != "fresh_success",
    )


def _extract(
    tmp_path: Path,
    tex: str,
    aux: AuxCompilationResult,
):
    (tmp_path / "main.tex").write_text(tex, encoding="utf-8")
    return extract_tex_directory(tmp_path, aux_compiler=lambda _root: aux)


def test_unique_leading_label_with_fresh_success_is_authoritative(
    tmp_path: Path,
) -> None:
    result = _extract(
        tmp_path,
        r"\begin{theorem}[Named result]\label{main}True.\end{theorem}",
        _aux({"main": "4.2"}),
    )

    authority = result.statements[0].number_authority
    assert authority.authoritative is True
    assert authority.reason == "authoritative"
    assert authority.label_role == "primary"
    assert authority.source_label == "main"
    assert authority.source_span is not None
    assert authority.canonical_display_number == "4.2"
    assert authority.mapping_origin == "fresh_success"
    assert authority.active_definition_count == 1
    assert authority.selected_root == "main.tex"


def test_duplicate_statement_label_rejects_both_statements(tmp_path: Path) -> None:
    result = _extract(
        tmp_path,
        r"\begin{theorem}\label{same}First.\end{theorem}"
        r"\begin{lemma}\label{same}Second.\end{lemma}",
        _aux({"same": "2"}),
    )

    assert [row.number_authority.reason for row in result.statements] == [
        "duplicate_or_colliding_label",
        "duplicate_or_colliding_label",
    ]
    assert all(
        row.number_authority.active_definition_count == 2 for row in result.statements
    )


def test_primary_label_collision_with_nonstatement_label_is_rejected(
    tmp_path: Path,
) -> None:
    result = _extract(
        tmp_path,
        r"\begin{theorem}\label{owner}Owner.\end{theorem}"
        r"\begin{equation}\label{owner}x=1\end{equation}",
        _aux({"owner": "1"}),
    )

    assert (
        result.statements[0].number_authority.reason == "duplicate_or_colliding_label"
    )


def test_repeat_included_label_is_counted_per_active_occurrence(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(
        r"\input{shared}\input{shared}",
        encoding="utf-8",
    )
    (tmp_path / "shared.tex").write_text(
        r"\begin{theorem}\label{shared}Body.\end{theorem}",
        encoding="utf-8",
    )

    result = extract_tex_directory(
        tmp_path,
        aux_compiler=lambda _root: _aux({"shared": "1"}),
    )

    assert len(result.statements) == 2
    assert all(
        statement.number_authority.reason == "duplicate_or_colliding_label"
        and statement.number_authority.active_definition_count == 2
        for statement in result.statements
    )


def test_inactive_and_protected_labels_do_not_create_collisions(tmp_path: Path) -> None:
    result = _extract(
        tmp_path,
        r"\newcommand{\hidden}{\label{main}}"
        r"\begin{verbatim}\label{main}\end{verbatim}"
        r"\begin{theorem}\label{main}Body.\end{theorem}",
        _aux({"main": "1"}),
    )

    authority = result.statements[0].number_authority
    assert authority.reason == "authoritative"
    assert authority.active_definition_count == 1


@pytest.mark.parametrize(
    "nested",
    [
        r"\begin{equation}\label{nested}x=1\end{equation}",
        r"\begin{figure}\label{nested}\end{figure}",
        r"\begin{enumerate}\item\label{nested}One\end{enumerate}",
        r"\begin{algorithmic}\State\label{nested}Step\end{algorithmic}",
    ],
    ids=["equation", "figure", "item", "algorithm-state"],
)
def test_nested_label_is_not_statement_number(tmp_path: Path, nested: str) -> None:
    result = _extract(
        tmp_path,
        rf"\begin{{theorem}}{nested}\end{{theorem}}",
        _aux({"nested": "7"}),
    )

    authority = result.statements[0].number_authority
    assert authority.authoritative is False
    assert authority.reason == "non_primary_label"
    assert authority.label_role == "non_primary"


def test_multiple_leading_labels_are_explicitly_ambiguous(tmp_path: Path) -> None:
    result = _extract(
        tmp_path,
        r"\begin{theorem}\label{one}\label{two}Body.\end{theorem}",
        _aux({"one": "1", "two": "1"}),
    )

    authority = result.statements[0].number_authority
    assert authority.reason == "ambiguous_primary_labels"
    assert authority.label_role == "ambiguous_leading"


@pytest.mark.parametrize(
    ("aux", "reason"),
    [
        (_aux({"main": "1"}, origin="retained_source"), "retained_source"),
        (_aux({"main": "1"}, origin="degraded_attempt"), "degraded_compile"),
        (_aux({"main": "Section 1"}), "noncanonical_number"),
        (_aux({"main": "1"}, consistent=False), "inconsistent_mapping"),
        (AuxCompilationResult(), "missing_mapping"),
        (
            AuxCompilationResult(
                status="available",
                attempt_count=1,
                engine="pdflatex",
                bibliography_key_to_marker={"source": "7"},
            ),
            "missing_mapping",
        ),
    ],
    ids=["retained", "degraded", "noncanonical", "inconsistent", "missing", "bib-only"],
)
def test_mapping_qualification_rejections(
    tmp_path: Path,
    aux: AuxCompilationResult,
    reason: str,
) -> None:
    result = _extract(
        tmp_path,
        r"\begin{theorem}\label{main}Body.\end{theorem}",
        aux,
    )

    assert result.statements[0].number_authority.reason == reason


def test_unlabeled_statement_has_explicit_tex_authority_result(tmp_path: Path) -> None:
    result = _extract(
        tmp_path,
        r"\begin{theorem}Body.\end{theorem}",
        _aux({"unrelated": "1"}),
    )

    authority = result.statements[0].number_authority
    assert authority.reason == "unlabeled"
    assert authority.source_label is None
    assert authority.display_number is None


@pytest.mark.parametrize(
    "duplicate_key",
    [
        "countexam5",
        "prop4b.6",
        "thm:666666",
        "exa:totally-dual-image-homomorphic",
        "defn:weak-graceful-total-colorings",
    ],
)
def test_known_corpus_duplicate_keys_fail_closed_without_body_diagnostics(
    tmp_path: Path,
    duplicate_key: str,
) -> None:
    result = _extract(
        tmp_path,
        rf"\begin{{theorem}}\label{{{duplicate_key}}}First.\end{{theorem}}"
        rf"\begin{{theorem}}\label{{{duplicate_key}}}Second.\end{{theorem}}",
        _aux({duplicate_key: "3.6"}),
    )

    assert all(
        statement.number_authority.reason == "duplicate_or_colliding_label"
        for statement in result.statements
    )
    assert all("First" not in diagnostic.message for diagnostic in result.diagnostics)
    assert all("Second" not in diagnostic.message for diagnostic in result.diagnostics)
