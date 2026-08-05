from __future__ import annotations

from pathlib import Path

import pytest

import doc_processing.tex_source.extraction as tex_extraction_module
from doc_processing.latex_utils.references.policy import ReferencePolicy
from doc_processing.research_pipeline.s02_tex_extract.legacy_serialization import (
    legacy_payload_from_result,
)
from doc_processing.tex_source import AuxCompilationResult, extract_tex_directory
from doc_processing.tex_source.latex_parser import (
    equation_candidates,
    statement_extraction,
)
from doc_processing.tex_source.latex_utils.syntax.math_spans import (
    collect_latex_nonexecuted_spans,
)
from tests.doc_processing.tex_source.extraction_scenarios import (
    FakeAuxCompiler,
)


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


def test_common_label_commands_publish_exact_spans_and_targets(tmp_path: Path) -> None:
    raw = (
        "\\documentclass{article}\n"
        "\\begin{theorem}\\label{first}First.\\end{theorem}\n"
        "\\begin{theorem}\\label{last}Last.\\end{theorem}\n"
        "\\begin{remark}See \\crefrange{first}{last}, "
        "\\cpageref{first}, and \\nameref{last}.\\end{remark}\n"
    )
    (tmp_path / "main.tex").write_text(raw, encoding="utf-8")

    compiler = FakeAuxCompiler(
        AuxCompilationResult(
            status="available",
            attempt_count=1,
            engine="fixture",
            label_to_display_number={"first": "1", "last": "2"},
        )
    )

    result = extract_tex_directory(tmp_path, aux_compiler=compiler)
    mentions = [
        mention
        for mention in result.reference_mentions
        if mention.command in {"crefrange", "cpageref", "nameref"}
    ]

    assert [(mention.command, mention.labels) for mention in mentions] == [
        ("crefrange", ("first",)),
        ("crefrange", ("last",)),
        ("cpageref", ("first",)),
        ("nameref", ("last",)),
    ]
    assert all(mention.resolution_status == "linked" for mention in mentions)
    assert all(
        raw[mention.span.char_start : mention.span.char_end] == mention.raw_tex
        for mention in mentions
    )
    owner = next(
        statement for statement in result.statements if "crefrange" in statement.raw_tex
    )
    projection = result.statement_display_projections[owner.tex_id]
    assert projection.status == "rendered"
    assert "1–2" in (projection.markdown or "")


def test_extraction_ignores_nonexecuted_commands_and_keeps_adjacent_live_offsets(
    tmp_path: Path,
) -> None:
    raw = (
        "\\documentclass{article}\n"
        "\\begin{theorem}\\label{first}First.\\end{theorem}\n"
        "\\begin{theorem}\\label{last}Last.\\end{theorem}\n"
        "\\begin{remark}"
        "\\ref{first}"
        "\\begin{verbatim}\\ref{hidden-verbatim}\\cite{hidden-cite} "
        "Theorem 77 and (99).\\end{verbatim}"
        "\\nameref{last}"
        "\\begin{comment}\\nameref{hidden-comment} [Hidden2024]\\end{comment}"
        "\\newcommand{\\hidden}{\\crefrange{hidden-first}{hidden-last} "
        "Theorem 88}"
        "\\crefrange{first}{last}"
        "\\end{remark}\n"
    )
    (tmp_path / "main.tex").write_text(raw, encoding="utf-8")
    compiler = FakeAuxCompiler(
        AuxCompilationResult(
            status="available",
            attempt_count=1,
            engine="fixture",
            label_to_display_number={"first": "1", "last": "2"},
        )
    )

    result = extract_tex_directory(tmp_path, aux_compiler=compiler)
    all_mentions = result.reference_mentions
    mentions = [mention for mention in all_mentions if mention.command]

    assert [(mention.command, mention.labels) for mention in mentions] == [
        ("ref", ("first",)),
        ("nameref", ("last",)),
        ("crefrange", ("first",)),
        ("crefrange", ("last",)),
    ]
    assert all(
        raw[mention.span.char_start : mention.span.char_end] == mention.raw_tex
        for mention in mentions
    )
    assert mentions[0].span.char_start == raw.index(r"\ref{first}")
    ignored = collect_latex_nonexecuted_spans(raw)
    assert all(
        not any(
            mention.span.char_start < ignored_end
            and ignored_start < mention.span.char_end
            for ignored_start, ignored_end in ignored
        )
        for mention in all_mentions
    )
    assert mentions[1].span.char_start == raw.index(r"\nameref{last}")
    assert mentions[2].span.char_start == raw.rindex(r"\crefrange{first}{last}")


def test_extraction_suppresses_comment_separated_definition_mentions(
    tmp_path: Path,
) -> None:
    raw = (
        "\\documentclass{article}\n"
        "\\begin{theorem}\\label{live}Live.\\end{theorem}\n"
        "\\begin{remark}\n"
        "\\newcommand{\\hidden}% definition note\n"
        "{\\ref{ghost}}\n"
        "\\ref{live}\n"
        "\\end{remark}\n"
    )
    (tmp_path / "main.tex").write_text(raw, encoding="utf-8")
    compiler = FakeAuxCompiler(
        AuxCompilationResult(
            status="available",
            attempt_count=1,
            engine="fixture",
            label_to_display_number={"live": "1"},
        )
    )

    result = extract_tex_directory(tmp_path, aux_compiler=compiler)
    command_mentions = [
        mention for mention in result.reference_mentions if mention.command is not None
    ]

    assert [(mention.command, mention.labels) for mention in command_mentions] == [
        ("ref", ("live",))
    ]
    [live] = command_mentions
    assert live.span.char_start == raw.rindex(r"\ref{live}")
    assert live.raw_tex == r"\ref{live}"
    assert all("ghost" not in mention.raw_tex for mention in result.reference_mentions)


def test_range_with_one_missing_endpoint_publishes_no_partial_edge(
    tmp_path: Path,
) -> None:
    raw = (
        "\\documentclass{article}\n"
        "\\begin{theorem}\\label{first}First.\\end{theorem}\n"
        "\\begin{remark}See \\crefrange{first}{missing}.\\end{remark}\n"
    )
    (tmp_path / "main.tex").write_text(raw, encoding="utf-8")
    compiler = FakeAuxCompiler(
        AuxCompilationResult(
            status="available",
            attempt_count=1,
            engine="fixture",
            label_to_display_number={"first": "1"},
        )
    )

    result = extract_tex_directory(tmp_path, aux_compiler=compiler)
    mentions = [
        mention
        for mention in result.reference_mentions
        if mention.command == "crefrange"
    ]

    assert len(mentions) == 2
    assert all(mention.target_ids == () for mention in mentions)
    assert all(mention.resolution_status == "unlinked" for mention in mentions)
    assert {mention.resolution_reason for mention in mentions} == {
        "range_endpoint_unresolved"
    }
    owner = next(
        statement for statement in result.statements if "crefrange" in statement.raw_tex
    )
    projection = result.statement_display_projections[owner.tex_id]
    assert projection.status == "best_effort"
    assert r"\crefrange" not in (projection.markdown or "")
    assert "[unresolved reference range]" in (projection.markdown or "")


def test_range_with_unsafe_aux_display_rejects_both_edges_before_rendering(
    tmp_path: Path,
) -> None:
    raw = (
        "\\documentclass{article}\n"
        "\\begin{theorem}\\label{first}First.\\end{theorem}\n"
        "\\begin{theorem}\\label{last}Last.\\end{theorem}\n"
        "\\begin{remark}See \\crefrange{first}{last}.\\end{remark}\n"
    )
    (tmp_path / "main.tex").write_text(raw, encoding="utf-8")
    compiler = FakeAuxCompiler(
        AuxCompilationResult(
            status="available",
            attempt_count=1,
            engine="fixture",
            label_to_display_number={"first": "1", "last": r"\evil{payload}"},
        )
    )

    result = extract_tex_directory(tmp_path, aux_compiler=compiler)
    mentions = [
        mention
        for mention in result.reference_mentions
        if mention.command == "crefrange"
    ]

    assert len(mentions) == 2
    assert all(mention.target_ids == () for mention in mentions)
    assert all(mention.resolution_status == "unlinked" for mention in mentions)
    assert {mention.resolution_reason for mention in mentions} == {
        "range_endpoint_not_displayable"
    }
    owner = next(
        statement for statement in result.statements if "crefrange" in statement.raw_tex
    )
    markdown = result.statement_display_projections[owner.tex_id].markdown or ""
    assert r"\evil" not in markdown
    assert r"\crefrange" not in markdown
    assert "[unresolved reference range]" in markdown


def test_range_with_ambiguous_second_endpoint_publishes_no_partial_edge(
    tmp_path: Path,
) -> None:
    raw = (
        "\\documentclass{article}\n"
        "\\begin{theorem}\\label{first}First.\\end{theorem}\n"
        "\\begin{theorem}\\label{last}One last.\\end{theorem}\n"
        "\\begin{theorem}\\label{last}Another last.\\end{theorem}\n"
        "\\begin{remark}See \\crefrange{first}{last}.\\end{remark}\n"
    )
    (tmp_path / "main.tex").write_text(raw, encoding="utf-8")
    compiler = FakeAuxCompiler(
        AuxCompilationResult(
            status="available",
            attempt_count=1,
            engine="fixture",
            label_to_display_number={"first": "1", "last": "2"},
        )
    )

    result = extract_tex_directory(tmp_path, aux_compiler=compiler)
    mentions = [
        mention
        for mention in result.reference_mentions
        if mention.command == "crefrange"
    ]

    assert len(mentions) == 2
    assert all(mention.target_ids == () for mention in mentions)
    assert all(mention.resolution_status == "ambiguous" for mention in mentions)
    assert {mention.resolution_reason for mention in mentions} == {
        "range_endpoint_ambiguous"
    }


def test_fully_linked_range_keeps_tex_proof_projection_safe(tmp_path: Path) -> None:
    raw = (
        "\\documentclass{article}\n"
        "\\begin{theorem}\\label{first}First.\\end{theorem}\n"
        "\\begin{theorem}\\label{last}Last.\\end{theorem}\n"
        "\\begin{proof}By \\crefrange{first}{last}, done.\\end{proof}\n"
    )
    (tmp_path / "main.tex").write_text(raw, encoding="utf-8")
    compiler = FakeAuxCompiler(
        AuxCompilationResult(
            status="available",
            attempt_count=1,
            engine="fixture",
            label_to_display_number={"first": "1", "last": "2"},
        )
    )

    result = extract_tex_directory(tmp_path, aux_compiler=compiler)

    assert len(result.proof_candidates) == 1
    proof = result.proof_candidates[0]
    projection = result.proof_display_projections[proof.proof_id]
    assert projection.status == "rendered"
    assert projection.markdown == "By 1–2, done."
    range_mentions = [
        mention
        for mention in result.reference_mentions
        if mention.owner_kind == "proof" and mention.command == "crefrange"
    ]
    assert len(range_mentions) == 2
    assert all(mention.resolution_status == "linked" for mention in range_mentions)
    assert all(len(mention.target_ids) == 1 for mention in range_mentions)


def test_range_endpoint_order_is_stable_across_two_digit_mention_ids(
    tmp_path: Path,
) -> None:
    preceding = " ".join(r"\ref{first}" for _ in range(9))
    raw = (
        "\\documentclass{article}\n"
        "\\begin{theorem}\\label{first}First.\\end{theorem}\n"
        "\\begin{theorem}\\label{last}Last.\\end{theorem}\n"
        f"\\begin{{remark}}{preceding} "
        "\\crefrange{first}{last}.\\end{remark}\n"
    )
    (tmp_path / "main.tex").write_text(raw, encoding="utf-8")
    compiler = FakeAuxCompiler(
        AuxCompilationResult(
            status="available",
            attempt_count=1,
            engine="fixture",
            label_to_display_number={"first": "1", "last": "2"},
        )
    )

    result = extract_tex_directory(tmp_path, aux_compiler=compiler)
    range_mentions = [
        mention
        for mention in result.reference_mentions
        if mention.command == "crefrange"
    ]

    assert [mention.mention_id for mention in range_mentions] == [
        "tex-mention-9",
        "tex-mention-10",
    ]
    assert [mention.labels for mention in range_mentions] == [("first",), ("last",)]
    owner = next(
        statement for statement in result.statements if "crefrange" in statement.raw_tex
    )
    projection = result.statement_display_projections[owner.tex_id]
    assert projection.status == "rendered"
    assert "1–2" in (projection.markdown or "")


def test_dynamic_reference_command_abstains_with_bounded_reason(tmp_path: Path) -> None:
    raw = (
        "\\documentclass{article}\n"
        "\\begin{theorem}\\label{known}Known.\\end{theorem}\n"
        "\\begin{remark}See \\ref{\\dynamiclabel}.\\end{remark}\n"
    )
    (tmp_path / "main.tex").write_text(raw, encoding="utf-8")

    result = extract_tex_directory(tmp_path)
    mention = next(
        row
        for row in result.reference_mentions
        if row.raw_tex == r"\ref{\dynamiclabel}"
    )

    assert mention.resolution_status == "unlinked"
    assert mention.resolution_reason == "unsupported_dynamic_label"
    assert mention.target_ids == ()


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
        / "case-sensitive-references"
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
    payload = legacy_payload_from_result(result, paper_id="synthetic-case-references")

    # Baseline profiling built 43 full scans for this one-file fixture. The live
    # path now constructs one normalized-file scan and filters it downstream.
    assert scan_count == len(result.reachable_files)
    assert payload["paper_id"] == "synthetic-case-references"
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
