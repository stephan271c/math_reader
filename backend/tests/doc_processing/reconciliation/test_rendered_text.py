from __future__ import annotations

from dataclasses import replace

import pytest

from doc_processing.tex_source.rendered_text import (
    build_rendered_tex_matching_projection,
)
from doc_processing.tex_source.contracts import (
    TexCompilationArtifacts,
    ProofOwnershipResolution,
    TexExtractionResult,
    TexProofCandidate,
    TexReferenceMention,
    TexReferenceTarget,
    TexSourceSpan,
    TexStatement,
)


def _span(text: str, *, start: int = 100) -> TexSourceSpan:
    return TexSourceSpan("paper.tex", start, start + len(text), 1, 1)


def _statement(text: str) -> TexStatement:
    return TexStatement(
        tex_id="statement",
        canonical_type="theorem",
        environment_name="theorem",
        latex_label="owner",
        display_number="9",
        raw_tex=text,
        span=_span(text),
        source_order=0,
        source_labels=("owner",),
    )


def _mention(
    text: str,
    raw_command: str,
    *,
    mention_id: str,
    command: str,
    label: str,
    target_id: str = "target",
    status: str = "linked",
) -> TexReferenceMention:
    local_start = text.index(raw_command)
    return TexReferenceMention(
        mention_id=mention_id,
        owner_kind="statement",
        owner_id="statement",
        raw_tex=raw_command,
        command=command,
        labels=(label,),
        span=_span(raw_command, start=100 + local_start),
        resolution_status=status,  # type: ignore[arg-type]
        target_ids=(target_id,) if status == "linked" else (),
    )


def _result(
    text: str,
    mentions: tuple[TexReferenceMention, ...],
    targets: tuple[TexReferenceTarget, ...],
) -> TexExtractionResult:
    return TexExtractionResult(
        schema_version=1,
        status="available",
        selected_root="paper.tex",
        reachable_files=("paper.tex",),
        alternative_roots=(),
        source_tree_hash="hash",
        statements=(_statement(text),),
        proof_candidates=(),
        reference_mentions=mentions,
        reference_targets=targets,
        compilation=TexCompilationArtifacts(),
    )


def test_projection_renders_ref_star_eqref_and_repeated_commands_in_order() -> None:
    text = (
        r"By Lemma~\ref{[lemma]}, compare \eqref{eq:key}, then "
        r"\ref*{[lemma]}. \label{owner}"
    )
    first = _mention(
        text,
        r"\ref{[lemma]}",
        mention_id="first",
        command="ref",
        label="[lemma]",
    )
    equation = _mention(
        text,
        r"\eqref{eq:key}",
        mention_id="equation",
        command="eqref",
        label="eq:key",
        target_id="equation-target",
    )
    starred = _mention(
        text,
        r"\ref*{[lemma]}",
        mention_id="starred",
        command="ref",
        label="[lemma]",
    )
    result = _result(
        text,
        (first, equation, starred),
        (
            TexReferenceTarget(
                target_id="target",
                target_kind="label",
                latex_label="[lemma]",
                display_number="4.2",
            ),
            TexReferenceTarget(
                target_id="equation-target",
                target_kind="equation",
                latex_label="eq:key",
                display_number="7",
            ),
        ),
    )

    statements_before = result.statements
    mentions_before = result.reference_mentions
    targets_before = result.reference_targets
    compilation_before = (
        dict(result.compilation.label_to_display_number),
        dict(result.compilation.bibliography_key_to_marker),
        result.compilation.warning_codes,
    )
    projection = build_rendered_tex_matching_projection(result)

    assert projection.statement_text(result.statements[0]) == (
        r"By Lemma~4.2, compare (7), then 4.2. \label{owner}"
    )
    assert result.statements[0].raw_tex == text
    assert result.statements == statements_before
    assert result.reference_mentions == mentions_before == (first, equation, starred)
    assert result.reference_targets == targets_before
    assert (
        dict(result.compilation.label_to_display_number),
        dict(result.compilation.bibliography_key_to_marker),
        result.compilation.warning_codes,
    ) == compilation_before


def test_duplicate_rows_for_one_span_render_once_but_multi_label_abstains() -> None:
    text = r"Use \ref{a} and \ref{a,b}."
    single = _mention(
        text,
        r"\ref{a}",
        mention_id="single",
        command="ref",
        label="a",
    )
    duplicate = replace(single, mention_id="duplicate")
    multi_a = _mention(
        text,
        r"\ref{a,b}",
        mention_id="multi-a",
        command="ref",
        label="a",
    )
    multi_b = replace(
        multi_a, mention_id="multi-b", labels=("b",), target_ids=("other",)
    )
    result = _result(
        text,
        (single, duplicate, multi_a, multi_b),
        (
            TexReferenceTarget(
                target_id="target",
                target_kind="label",
                latex_label="a",
                display_number="1",
            ),
            TexReferenceTarget(
                target_id="other",
                target_kind="label",
                latex_label="b",
                display_number="2",
            ),
        ),
    )

    rendered = build_rendered_tex_matching_projection(result).statement_text(
        result.statements[0]
    )

    assert rendered == r"Use 1 and \ref{a,b}."


def test_linked_range_renders_both_endpoints_atomically() -> None:
    text = r"Use \crefrange{first}{last}."
    first = _mention(
        text,
        r"\crefrange{first}{last}",
        mention_id="first",
        command="crefrange",
        label="first",
        target_id="first-target",
    )
    last = replace(
        first,
        mention_id="last",
        labels=("last",),
        target_ids=("last-target",),
    )
    result = _result(
        text,
        (first, last),
        (
            TexReferenceTarget(
                target_id="first-target",
                target_kind="label",
                latex_label="first",
                display_number="2",
            ),
            TexReferenceTarget(
                target_id="last-target",
                target_kind="label",
                latex_label="last",
                display_number="5",
            ),
        ),
    )

    rendered = build_rendered_tex_matching_projection(result).statement_text(
        result.statements[0]
    )

    assert rendered == "Use 2–5."


def test_range_with_one_unlinked_endpoint_does_not_render_partially() -> None:
    text = r"Use \crefrange{first}{last}."
    first = _mention(
        text,
        r"\crefrange{first}{last}",
        mention_id="first",
        command="crefrange",
        label="first",
        target_id="first-target",
    )
    last = replace(
        first,
        mention_id="last",
        labels=("last",),
        resolution_status="unlinked",
        target_ids=(),
    )
    result = _result(
        text,
        (first, last),
        (
            TexReferenceTarget(
                target_id="first-target",
                target_kind="label",
                latex_label="first",
                display_number="2",
            ),
        ),
    )

    assert (
        build_rendered_tex_matching_projection(result).statement_text(
            result.statements[0]
        )
        == text
    )


def test_range_with_unsafe_display_never_interpolates_raw_tex() -> None:
    text = r"Use \crefrange{first}{last}."
    first = _mention(
        text,
        r"\crefrange{first}{last}",
        mention_id="first",
        command="crefrange",
        label="first",
        target_id="first-target",
    )
    last = replace(
        first,
        mention_id="last",
        labels=("last",),
        target_ids=("last-target",),
    )
    result = _result(
        text,
        (first, last),
        (
            TexReferenceTarget(
                target_id="first-target",
                target_kind="label",
                latex_label="first",
                display_number="2",
            ),
            TexReferenceTarget(
                target_id="last-target",
                target_kind="label",
                latex_label="last",
                display_number=r"\evil{payload}",
            ),
        ),
    )

    rendered = build_rendered_tex_matching_projection(result).statement_text(
        result.statements[0]
    )

    assert rendered == text
    assert r"\evil" not in rendered


@pytest.mark.parametrize(
    ("command", "status", "display_number"),
    [
        ("autoref", "linked", "4.2"),
        ("ref", "unlinked", "4.2"),
        ("ref", "ambiguous", "4.2"),
        ("ref", "out_of_scope", "4.2"),
        ("ref", "linked", None),
        ("ref", "linked", "  "),
    ],
)
def test_projection_conservatively_retains_commands_without_printable_proof(
    command: str,
    status: str,
    display_number: str | None,
) -> None:
    raw_command = rf"\{command}{{key}}"
    text = f"Use {raw_command}."
    mention = _mention(
        text,
        raw_command,
        mention_id="mention",
        command=command,
        label="key",
        status=status,
    )
    result = _result(
        text,
        (mention,),
        (
            TexReferenceTarget(
                target_id="target",
                target_kind="label",
                latex_label="key",
                display_number=display_number,
            ),
        ),
    )

    assert (
        build_rendered_tex_matching_projection(result).statement_text(
            result.statements[0]
        )
        == text
    )


def test_malformed_owner_relative_span_abstains_without_changing_other_facts() -> None:
    text = r"Use \ref{key}."
    mention = _mention(
        text,
        r"\ref{key}",
        mention_id="mention",
        command="ref",
        label="key",
    )
    malformed = replace(
        mention,
        span=TexSourceSpan("other.tex", 0, len(mention.raw_tex), 1, 1),
    )
    result = _result(
        text,
        (malformed,),
        (
            TexReferenceTarget(
                target_id="target",
                target_kind="label",
                latex_label="key",
                display_number="3",
            ),
        ),
    )

    assert (
        build_rendered_tex_matching_projection(result).statement_text(
            result.statements[0]
        )
        == text
    )


@pytest.mark.parametrize(
    ("raw_command", "canonical_command", "canonical_label"),
    [
        ("arbitrary prose", "ref", "key"),
        (r"\eqref*{key}", "eqref", "key"),
        (r"\ref{key}", "eqref", "key"),
        (r"\ref{key}", "ref", "other"),
    ],
)
def test_raw_command_must_match_exact_canonical_command_facts(
    raw_command: str,
    canonical_command: str,
    canonical_label: str,
) -> None:
    text = f"Use {raw_command}."
    mention = _mention(
        text,
        raw_command,
        mention_id="mention",
        command=canonical_command,
        label=canonical_label,
    )
    result = _result(
        text,
        (mention,),
        (
            TexReferenceTarget(
                target_id="target",
                target_kind="label",
                latex_label="key",
                display_number="3",
            ),
        ),
    )

    assert (
        build_rendered_tex_matching_projection(result).statement_text(
            result.statements[0]
        )
        == text
    )


def test_conflicting_valid_replacement_spans_abstain_for_the_whole_owner() -> None:
    text = "abcdefgh"
    first = TexReferenceMention(
        mention_id="first",
        owner_kind="statement",
        owner_id="statement",
        raw_tex="abcde",
        command="ref",
        labels=("a",),
        span=_span("abcde", start=100),
        resolution_status="linked",
        target_ids=("first-target",),
    )
    second = TexReferenceMention(
        mention_id="second",
        owner_kind="statement",
        owner_id="statement",
        raw_tex="defgh",
        command="ref",
        labels=("b",),
        span=_span("defgh", start=103),
        resolution_status="linked",
        target_ids=("second-target",),
    )
    result = _result(
        text,
        (first, second),
        (
            TexReferenceTarget(
                target_id="first-target",
                target_kind="label",
                latex_label="a",
                display_number="1",
            ),
            TexReferenceTarget(
                target_id="second-target",
                target_kind="label",
                latex_label="b",
                display_number="2",
            ),
        ),
    )

    assert (
        build_rendered_tex_matching_projection(result).statement_text(
            result.statements[0]
        )
        == text
    )


def test_projection_builds_proof_text_without_changing_ownership() -> None:
    proof_text = r"By Lemma~\ref{key}, done."
    proof = TexProofCandidate(
        proof_id="proof",
        raw_tex=proof_text,
        span=_span(proof_text, start=300),
        source_order=1,
        title=None,
        ownership=ProofOwnershipResolution(
            status="resolved",
            claim_kind="structural",
            owner_statement_id="statement",
            method="structural",
        ),
    )
    local_start = proof_text.index(r"\ref{key}")
    mention = TexReferenceMention(
        mention_id="proof-mention",
        owner_kind="proof",
        owner_id="proof",
        raw_tex=r"\ref{key}",
        command="ref",
        labels=("key",),
        span=_span(r"\ref{key}", start=300 + local_start),
        resolution_status="linked",
        target_ids=("target",),
    )
    base = _result(
        "Owner statement.",
        (),
        (
            TexReferenceTarget(
                target_id="target",
                target_kind="label",
                latex_label="key",
                display_number="4.2",
            ),
        ),
    )
    result = replace(base, proof_candidates=(proof,), reference_mentions=(mention,))

    projection = build_rendered_tex_matching_projection(result)

    assert projection.proof_text(proof) == "By Lemma~4.2, done."
    assert result.proof_candidates[0] == proof
    assert result.proof_candidates[0].ownership.owner_statement_id == "statement"
