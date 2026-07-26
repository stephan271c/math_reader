from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path

import pytest

import doc_processing.reconciliation.fidelity as fidelity_module
import doc_processing.reconciliation.reconciler as reconciler_module
from doc_processing.extraction.parts import FlattenedStatement
from doc_processing.latex_utils.references.normalization import SourceLabelKey
from doc_processing.matching.content import (
    ContentGateThresholds,
    ContentMatchScores,
)
from doc_processing.references.tex_overlay import (
    project_reconciled_tex_statement_reference_edges,
)
from doc_processing.references.resolver import resolve_references
from doc_processing.reconciliation import (
    ReconciliationPolicy,
    reconcile_statements,
)
from doc_processing.reconciliation.location import (
    _structured_candidates,
    _token_range_for_raw_bounds,
    build_ocr_location_index,
)
from doc_processing.statement_span_validation import (
    StatementSpanValidation,
    classify_statement_span_offsets,
)
from doc_processing.text_spans import TextSpan
from doc_processing.tex_source.contracts import (
    AuxCompilationResult,
    ProofOwnershipResolution,
    TexDocumentPosition,
    TexDisplayDiagnostic,
    TexExtractionResult,
    TexProofCandidate,
    TexReferenceMention,
    TexReferenceTarget,
    TexSourceSpan,
    TexStatement,
    TexStatementDisplayProjection,
)
from doc_processing.tex_source.extraction import extract_tex_directory


def _llm(
    text: str,
    index: int,
    *,
    statement_type: str = "Theorem",
    author_label: str | None = None,
    proof: str | None = None,
    references: list[dict[str, object]] | None = None,
) -> FlattenedStatement:
    return FlattenedStatement.from_payload(
        {
            "type": statement_type,
            "author_label": author_label,
            "system_number": str(index + 1),
            "inferred": False,
            "statement": text,
            "proof": proof,
            "equations": [],
            "references": references or [],
            "index": index,
            "part_file": "part.json",
            "part_statement_index": index,
        }
    )


def _span(index: int, *, source_file: str = "paper.tex") -> TexSourceSpan:
    return TexSourceSpan(
        source_file, index * 100, index * 100 + 50, index + 1, index + 2
    )


def _statement(
    index: int,
    text: str,
    *,
    statement_type: str = "theorem",
    display_number: str | None = None,
    source_file: str = "paper.tex",
) -> TexStatement:
    return TexStatement(
        tex_id=f"s{index}",
        canonical_type=statement_type,
        environment_name=statement_type,
        latex_label=f"thm:{index}",
        display_number=display_number,
        raw_tex=text,
        span=_span(index, source_file=source_file),
        source_order=index * 2,
        document_position=TexDocumentPosition(index, 0),
    )


def _proof(
    index: int,
    text: str,
    *,
    owner_id: str | None,
    title: str | None = None,
    status: str = "associated",
) -> TexProofCandidate:
    ownership = (
        ProofOwnershipResolution(
            status="resolved",
            claim_kind="structural",
            owner_statement_id=owner_id,
            method="structural",
        )
        if status == "associated" and owner_id is not None
        else ProofOwnershipResolution(status="none", claim_kind="none")
    )
    return TexProofCandidate(
        proof_id=f"p{index}",
        raw_tex=text,
        span=_span(index + 20),
        source_order=index * 2 + 1,
        title=title,
        document_position=TexDocumentPosition(index, 50),
        ownership=ownership,
    )


def _tex(
    statements: tuple[TexStatement, ...], proofs: tuple[TexProofCandidate, ...] = ()
) -> TexExtractionResult:
    return TexExtractionResult(
        schema_version=1,
        status="available",
        selected_root="paper.tex",
        reachable_files=("paper.tex",),
        alternative_roots=(),
        source_tree_hash="hash",
        statements=statements,
        proof_candidates=proofs,
        reference_mentions=(),
        reference_targets=(),
        aux=AuxCompilationResult(),
    )


def _tex_with_display(
    statement: TexStatement,
    display_text: str,
) -> TexExtractionResult:
    return replace(
        _tex((statement,)),
        statement_display_projections={
            statement.tex_id: TexStatementDisplayProjection(
                status="rendered",
                markdown=display_text,
            )
        },
    )


def _extract_with_aux(
    source_root: Path,
    labels: dict[SourceLabelKey, str],
) -> TexExtractionResult:
    def compile_aux(_source_root: Path) -> AuxCompilationResult:
        return AuxCompilationResult(
            status="available",
            attempt_count=1,
            engine="fixture",
            label_to_display_number=labels,
        )

    return extract_tex_directory(source_root, aux_compiler=compile_aux)


def _exact_group_rows(
    tex_types: tuple[str, ...],
    llm_types: tuple[str | None, ...],
) -> tuple[list[reconciler_module._TexRow], list[reconciler_module._LlmRow]]:
    text = "A repeated statement body used to exercise exact matching buckets."
    normalized = reconciler_module.PreparedStatementContent.from_text(text)
    tex_rows = []
    for index, statement_type in enumerate(tex_types):
        statement = _statement(index, text, statement_type=statement_type)
        tex_rows.append(
            reconciler_module._TexRow(
                position=index,
                statement=statement,
                matching_text=text,
                normalized=normalized,
                decision=reconciler_module._base_statement_decision(
                    index,
                    statement,
                    normalized,
                ),
            )
        )
    llm_sources = [
        _llm(text, index, statement_type=statement_type or "Theorem")
        for index, statement_type in enumerate(llm_types)
    ]
    llm_rows = reconciler_module._llm_rows(
        llm_sources,
        locations={index: None for index in range(len(llm_sources))},
    )
    for row, statement_type in zip(llm_rows, llm_types, strict=True):
        if statement_type is None:
            row.canonical_type = None
    return tex_rows, llm_rows


def test_ocr_location_index_queries_match_range_edge_semantics() -> None:
    markdown = "# Theorem 1\nAlpha body.\n# Proof\nProof body.\n# Section\nTail"
    index = build_ocr_location_index(markdown)

    class _NoSliceHeadings(tuple):
        def __getitem__(self, key):  # type: ignore[no-untyped-def]
            if isinstance(key, slice):
                raise AssertionError("structured lookup copied a heading tail")
            return super().__getitem__(key)

    indexed_without_slices = replace(
        index,
        headings=_NoSliceHeadings(index.headings),
    )
    candidates = _structured_candidates(
        markdown,
        start=0,
        end=len(markdown),
        kind="statement",
        canonical_type="theorem",
        display_number="1",
        location_index=indexed_without_slices,
    )

    assert [(candidate.start, candidate.end) for candidate in candidates] == [
        (markdown.index("Alpha body."), markdown.index("Alpha body.") + 11)
    ]
    theorem_start, proof_start, section_start = index.heading_starts
    assert index.preceding_heading(proof_start).kind == "proof"
    assert index.crosses_heading(theorem_start, proof_start) is False
    assert index.crosses_heading(theorem_start, section_start) is True


def test_structured_location_query_reads_only_the_bounded_heading_group() -> None:
    prefix = "".join(f"# Section {index}\nbody\n" for index in range(500))
    markdown = f"{prefix}# Theorem 9\nFinal theorem body."
    index = build_ocr_location_index(markdown)

    class _CountingHeadings(tuple):
        reads = 0

        def __getitem__(self, key):  # type: ignore[no-untyped-def]
            if isinstance(key, int):
                type(self).reads += 1
            return super().__getitem__(key)

    counting_headings = _CountingHeadings(index.headings)
    bounded_index = replace(index, headings=counting_headings)
    theorem_start = markdown.index("# Theorem 9")

    candidates = _structured_candidates(
        markdown,
        start=theorem_start,
        end=len(markdown),
        kind="statement",
        canonical_type="theorem",
        display_number="9",
        location_index=bounded_index,
    )

    assert len(candidates) == 1
    assert counting_headings.reads == 1


@pytest.mark.parametrize(
    "heading",
    [
        "# Theorematic claim",
        "# Theorem2",
        "# Theorem_2",
        "# Definitionally useful notes",
        "# Proofreader note",
        "# Proofreading notes",
        "# Proof2",
        "# Proof_note",
    ],
)
def test_ocr_heading_keywords_require_a_real_word_boundary(heading: str) -> None:
    index = build_ocr_location_index(f"{heading}\nOrdinary prose.")

    assert len(index.headings) == 1
    assert index.headings[0].kind == "section"


def test_plain_statement_label_cannot_be_a_prefix_of_a_larger_token() -> None:
    index = build_ocr_location_index("Theorem 1st ordinary prose")

    assert index.headings == ()


@pytest.mark.parametrize(
    ("markdown", "kind"),
    [
        ("# Theorem 1st ordinary prose", "statement"),
        ("# Proof of Theorem 4.2x", "proof"),
    ],
)
def test_explicit_heading_labels_cannot_be_prefixes_of_larger_tokens(
    markdown: str,
    kind: str,
) -> None:
    index = build_ocr_location_index(markdown)

    assert len(index.headings) == 1
    assert index.headings[0].kind == kind
    assert index.headings[0].label is None
    assert index.headings[0].owner_label is None


@pytest.mark.parametrize(
    ("label", "separator"),
    [
        ("1", "."),
        ("A1", ":"),
        ("4.2", ")"),
        ("A1.3", " -"),
    ],
)
def test_supported_statement_labels_remain_complete_before_delimiters(
    label: str,
    separator: str,
) -> None:
    body = "Body text"
    markdown = f"Theorem {label}{separator} {body}"
    index = build_ocr_location_index(markdown)

    assert len(index.headings) == 1
    assert index.headings[0].label == label
    assert index.headings[0].body_start == markdown.index(body)


@pytest.mark.parametrize(
    ("markdown", "kind", "canonical_type", "body"),
    [
        ("**Theorem 2**. Body text", "statement", "theorem", "Body text"),
        ("__Lemma A1__: Body text", "statement", "lemma", "Body text"),
        ("**Proof**: Work", "proof", None, "Work"),
        ("**Theorem 2**.\nBody", "statement", "theorem", "Body"),
    ],
)
def test_bold_outer_separator_is_not_part_of_the_candidate_body(
    markdown: str,
    kind: str,
    canonical_type: str | None,
    body: str,
) -> None:
    index = build_ocr_location_index(markdown)
    candidates = _structured_candidates(
        markdown,
        start=0,
        end=len(markdown),
        kind=kind,  # type: ignore[arg-type]
        canonical_type=canonical_type,
        display_number=None,
        location_index=index,
    )

    body_start = markdown.index(body)
    assert [(candidate.start, candidate.end) for candidate in candidates] == [
        (body_start, body_start + len(body))
    ]


def test_ocr_heading_scan_excludes_front_matter_fences_and_indented_code() -> None:
    markdown = (
        "---\n# Theorem 7\n---\n"
        "```markdown\n# Theorem 8\n```\n"
        "    # Theorem 9\n"
        "# Theorem 10\nReal body."
    )
    index = build_ocr_location_index(markdown)

    statement_headings = [
        heading for heading in index.headings if heading.kind == "statement"
    ]
    assert [heading.label for heading in statement_headings] == ["10"]


def test_atx_closing_marker_is_not_part_of_the_statement_body() -> None:
    body = "The closing marker does not leak into this body."
    markdown = f"# Theorem 1 #\n{body}"
    index = build_ocr_location_index(markdown)

    candidates = _structured_candidates(
        markdown,
        start=0,
        end=len(markdown),
        kind="statement",
        canonical_type="theorem",
        display_number="1",
        location_index=index,
    )

    assert [(item.start, item.end) for item in candidates] == [
        (markdown.index(body), len(markdown))
    ]


def test_setext_statement_body_begins_after_the_underline() -> None:
    body = "A Setext body begins on the following physical line."
    markdown = f"Theorem 1\n=========\n{body}"
    index = build_ocr_location_index(markdown)

    candidates = _structured_candidates(
        markdown,
        start=0,
        end=len(markdown),
        kind="statement",
        canonical_type="theorem",
        display_number="1",
        location_index=index,
    )

    assert [(item.start, item.end) for item in candidates] == [
        (markdown.index(body), len(markdown))
    ]


@pytest.mark.parametrize("indent", ["    ", "\t"])
def test_indented_setext_text_is_not_a_structured_heading(indent: str) -> None:
    markdown = f"{indent}Theorem 1\n=========\nOrdinary body."
    index = build_ocr_location_index(markdown)

    assert all(heading.kind != "statement" for heading in index.headings)


@pytest.mark.parametrize(
    ("heading", "body"),
    [
        ("# Proof of Theorem 4.2", "Proof body on the next line."),
        ("# Proof of Theorem 4.2. Work", "Work"),
    ],
)
def test_dotted_proof_owner_heading_preserves_the_complete_label_boundary(
    heading: str,
    body: str,
) -> None:
    markdown = heading if body == "Work" else f"{heading}\n{body}"
    index = build_ocr_location_index(markdown)

    candidates = _structured_candidates(
        markdown,
        start=0,
        end=len(markdown),
        kind="proof",
        canonical_type=None,
        display_number=None,
        location_index=index,
    )

    expected_start = markdown.rindex(body)
    assert [(item.start, item.end) for item in candidates] == [
        (expected_start, expected_start + len(body))
    ]


def test_structured_heading_label_comparison_is_canonicalized() -> None:
    body = "Case-distinct labels still identify the same heading candidate."
    markdown = f"# Theorem a1\n{body}"
    index = build_ocr_location_index(markdown)

    candidates = _structured_candidates(
        markdown,
        start=0,
        end=len(markdown),
        kind="statement",
        canonical_type="Theorem",
        display_number="A1",
        location_index=index,
    )

    assert [(item.start, item.end) for item in candidates] == [
        (markdown.index(body), len(markdown))
    ]


@pytest.mark.parametrize(
    ("markdown", "kind", "canonical_type", "display_number", "body"),
    [
        ("Theorem 1. Plain body", "statement", "theorem", "1", "Plain body"),
        ("**Lemma 2.** Bold body", "statement", "lemma", "2", "Bold body"),
        ("# Definition 3\nATX body", "statement", "definition", "3", "ATX body"),
        ("Proof. Inline proof", "proof", None, None, "Inline proof"),
    ],
)
def test_existing_plain_bold_atx_and_inline_ocr_forms_remain_supported(
    markdown: str,
    kind: str,
    canonical_type: str | None,
    display_number: str | None,
    body: str,
) -> None:
    index = build_ocr_location_index(markdown)

    candidates = _structured_candidates(
        markdown,
        start=0,
        end=len(markdown),
        kind=kind,  # type: ignore[arg-type]
        canonical_type=canonical_type,
        display_number=display_number,
        location_index=index,
    )

    expected_start = markdown.index(body)
    assert [(item.start, item.end) for item in candidates] == [
        (expected_start, expected_start + len(body))
    ]


@pytest.mark.parametrize(
    ("markdown", "kind", "body"),
    [
        (
            "**Theorem 2. Body inside markers**",
            "statement",
            "Body inside markers",
        ),
        (
            "__Proof: Work inside markers__",
            "proof",
            "Work inside markers",
        ),
    ],
)
def test_bold_body_inside_markers_keeps_its_inline_start(
    markdown: str,
    kind: str,
    body: str,
) -> None:
    index = build_ocr_location_index(markdown)

    assert [(heading.kind, heading.body_start) for heading in index.headings] == [
        (kind, markdown.index(body))
    ]


@pytest.mark.parametrize(
    ("start", "end"),
    [(0, 0), (0, 1), (1, 7), (5, 25), (999, 10_000)],
)
def test_ocr_location_token_range_matches_reference_scan(start: int, end: int) -> None:
    markdown = " ".join(f"token-{index}" for index in range(500))
    location_index = build_ocr_location_index(markdown)
    tokens = location_index.tokenized.tokens
    expected_first = next(
        (index for index, token in enumerate(tokens) if token.raw_end > start),
        len(tokens),
    )
    expected_last = expected_first
    while expected_last < len(tokens) and tokens[expected_last].raw_start < end:
        expected_last += 1

    assert _token_range_for_raw_bounds(location_index, start, end) == (
        expected_first,
        expected_last,
    )


def test_statement_and_proof_locations_use_their_named_content_gates() -> None:
    statement_text = "Every compact metric space is sequentially compact."
    proof_text = "The conclusion follows from the standard diagonal argument."
    markdown = f"# Theorem 1\n{statement_text}\n# Proof\n{proof_text}"
    policy = replace(
        ReconciliationPolicy(),
        statement_location_gate=ContentGateThresholds(100, 0.0, 0.0, 0.0),
    )

    rejected_statement = reconciler_module.locate_ocr_content(
        markdown,
        statement_text,
        kind="statement",
        canonical_type="theorem",
        display_number="1",
        policy=policy,
    )
    accepted_proof = reconciler_module.locate_ocr_content(
        markdown,
        proof_text,
        kind="proof",
        policy=policy,
    )

    assert rejected_statement.accepted is None
    assert rejected_statement.reason == "completeness_gate"
    assert accepted_proof.accepted is not None

    proof_rejecting_policy = replace(
        ReconciliationPolicy(),
        proof_gate=ContentGateThresholds(100, 0.0, 0.0, 0.0),
    )
    rejected_proof = reconciler_module.locate_ocr_content(
        markdown,
        proof_text,
        kind="proof",
        policy=proof_rejecting_policy,
    )

    assert rejected_proof.accepted is None
    assert rejected_proof.reason == "completeness_gate"


def test_runner_up_completeness_uses_the_statement_location_gate() -> None:
    scores = ContentMatchScores(4, 1.0, 1.0, 1.0)
    policy = replace(
        ReconciliationPolicy(),
        statement_location_gate=ContentGateThresholds(5, 0.0, 0.0, 0.0),
        proof_gate=ContentGateThresholds(1, 0.0, 0.0, 0.0),
    )

    assert fidelity_module._runner_up_is_complete(scores, policy) is False
    assert (
        fidelity_module._runner_up_is_complete(
            scores,
            replace(
                policy,
                statement_location_gate=ContentGateThresholds(4, 0.0, 0.0, 0.0),
            ),
        )
        is True
    )


def test_span_index_queries_many_non_overlapping_intervals_logarithmically() -> None:
    spans = [(TextSpan(index * 10, index * 10 + 5), index) for index in range(1024)]
    span_index = reconciler_module._SpanIndex.build(spans)

    class _CountingStarts(tuple):
        reads = 0

        def __getitem__(self, key):  # type: ignore[no-untyped-def]
            if isinstance(key, int):
                type(self).reads += 1
            return super().__getitem__(key)

    counting_starts = _CountingStarts(span_index.starts)
    bounded_index = replace(span_index, starts=counting_starts)

    assert bounded_index.overlaps(TextSpan(10_235, 10_239)) is False
    assert counting_starts.reads <= 11


def test_recovery_conflict_sweep_marks_chains_but_not_adjacency() -> None:
    assert reconciler_module._conflicting_span_indices(
        {
            0: TextSpan(0, 10),
            1: TextSpan(8, 20),
            2: TextSpan(19, 25),
            3: TextSpan(25, 30),
            4: TextSpan(40, 50),
        }
    ) == {0, 1, 2}


def test_span_index_preserves_missing_location_insertion_ambiguity() -> None:
    span_index = reconciler_module._SpanIndex.build(
        [(TextSpan(0, 10), 0), (TextSpan(30, 40), 2)]
    )

    assert span_index.insertion_slot(TextSpan(15, 20), row_count=3) == (
        None,
        "canonical spans do not prove a unique insertion point",
    )
    assert span_index.insertion_slot(TextSpan(40, 50), row_count=3) == (3, None)


def test_exact_match_is_one_to_one_and_keeps_llm_payload() -> None:
    text = "Every compact metric space has a finite epsilon net."
    result = reconcile_statements(
        [_llm(text, 0)],
        markdown_text=text,
        tex_result=_tex((_statement(0, text),)),
        llm_spans={0: (0, len(text))},
    )

    assert result.tex_to_final_index == ((0, 0),)
    assert result.statement_decisions[0].decision == "matched"
    assert result.statement_decisions[0].method == "exact"
    assert result.statements[0]["statement"] == text
    assert dict(result.statement_locations)[0].span == TextSpan(0, len(text))


def test_fidelity_classifies_complete_ocr_without_mutating_when_disabled() -> None:
    partial = "Every compact metric space has a finite epsilon net and one dense set."
    complete = f"{partial} Uniqueness follows."
    markdown = f"# Theorem 1\n{complete}\n# Proof\nImmediate."
    start = markdown.index(partial)
    statement = _statement(0, complete, display_number="1")

    result = reconcile_statements(
        [_llm(partial, 0)],
        markdown_text=markdown,
        tex_result=_tex_with_display(statement, complete),
        llm_spans={0: (start, start + len(partial))},
        tex_source_trusted=True,
        policy=ReconciliationPolicy(automatic_fidelity_repair_enabled=False),
    )

    fidelity = result.fidelity_decisions[0]
    assert fidelity.outcome == "llm_incomplete_ocr_complete"
    assert fidelity.action == "abstain"
    assert fidelity.final_text_origin == "llm"
    assert result.statements[0]["statement"] == partial


def test_fidelity_decision_rejects_unknown_or_impossible_states() -> None:
    text = "Every compact metric space has a finite epsilon net."
    result = reconcile_statements(
        [_llm(text, 0)],
        markdown_text=text,
        tex_result=_tex_with_display(_statement(0, text), text),
        llm_spans={0: (0, len(text))},
    )
    decision = result.fidelity_decisions[0]

    with pytest.raises(ValueError, match="unknown fidelity outcome"):
        replace(decision, outcome="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="incompatible"):
        replace(decision, action="replace_from_tex")


def test_fidelity_replaces_incomplete_llm_with_unique_whole_ocr_body() -> None:
    partial = "Every compact metric space has a finite epsilon net and one dense set."
    complete = f"{partial} Uniqueness follows."
    markdown = f"# Theorem 1\n{complete}\n# Proof\nImmediate."
    start = markdown.index(partial)
    statement = _statement(0, complete, display_number="1")

    result = reconcile_statements(
        [_llm(partial, 0)],
        markdown_text=markdown,
        tex_result=_tex_with_display(statement, complete),
        llm_spans={0: (start, start + len(partial))},
        tex_source_trusted=True,
    )

    fidelity = result.fidelity_decisions[0]
    assert fidelity.outcome == "llm_incomplete_ocr_complete"
    assert fidelity.action == "replace_from_ocr"
    assert fidelity.final_text_origin == "ocr"
    assert result.statements[0]["statement"] == complete
    location = dict(result.statement_locations)[0]
    assert markdown[location.span.start : location.span.end] == complete


def test_fidelity_does_not_relocate_an_admitted_span_to_another_occurrence() -> None:
    partial = (
        "Every compact metric space has a finite epsilon net and one countable "
        "dense subset under the stated regularity assumptions."
    )
    complete = f"{partial} Canonically."
    markdown = f"{partial}\n\nRepeated discussion:\n{complete}"
    statement = _statement(0, complete)

    result = reconcile_statements(
        [_llm(partial, 0)],
        markdown_text=markdown,
        tex_result=_tex_with_display(statement, complete),
        llm_spans={0: (0, len(partial))},
        tex_source_trusted=True,
    )

    fidelity = result.fidelity_decisions[0]
    assert fidelity.action == "abstain"
    assert fidelity.reason_codes == ("ocr_candidate_does_not_contain_llm_content",)
    assert result.statements[0]["statement"] == partial
    assert dict(result.statement_locations)[0].span == TextSpan(0, len(partial))


def test_fidelity_fails_fast_on_contradictory_admitted_statement_order() -> None:
    first = "First unique theorem body."
    second = "Second unique theorem body."
    third = "Third unique theorem body."
    markdown = f"{third}\n\n{second}\n\n{first}"
    starts = {text: markdown.index(text) for text in (first, second, third)}

    with pytest.raises(ValueError, match="contradict statement order"):
        reconcile_statements(
            [_llm(first, 0), _llm(second, 1), _llm(third, 2)],
            markdown_text=markdown,
            tex_result=_tex(
                (
                    _statement(0, first),
                    _statement(1, second),
                    _statement(2, third),
                )
            ),
            llm_spans={
                0: (starts[first], starts[first] + len(first)),
                1: (starts[second], starts[second] + len(second)),
                2: (starts[third], starts[third] + len(third)),
            },
        )


def test_fidelity_replaces_a_middle_omission_from_whole_ocr_body() -> None:
    complete = "Every compact metric space has a finite epsilon net and one dense set."
    partial = "Every compact has a finite epsilon net and one dense set."
    markdown = f"# Theorem 1\n{complete}\n# Proof\nImmediate."
    statement = _statement(0, complete, display_number="1")

    result = reconcile_statements(
        [_llm(partial, 0)],
        markdown_text=markdown,
        tex_result=_tex_with_display(statement, complete),
        tex_source_trusted=True,
    )

    assert result.fidelity_decisions[0].action == "replace_from_ocr"
    assert result.statements[0]["statement"] == complete
    location = dict(result.statement_locations)[0]
    assert markdown[location.span.start : location.span.end] == complete


def test_proof_attachment_uses_the_repaired_statement_boundary() -> None:
    partial = "Every compact metric space has a finite epsilon net and one dense set."
    complete = f"{partial} Uniqueness follows."
    proof_text = "The conclusion follows from the preceding compactness argument."
    markdown = f"# Theorem 1\n{complete}\n# Proof\n{proof_text}"
    start = markdown.index(partial)
    statement = _statement(0, complete, display_number="1")
    proof = _proof(1, proof_text, owner_id=statement.tex_id)
    tex_result = replace(
        _tex((statement,), (proof,)),
        statement_display_projections={
            statement.tex_id: TexStatementDisplayProjection("rendered", complete)
        },
    )

    result = reconcile_statements(
        [_llm(partial, 0)],
        markdown_text=markdown,
        tex_result=tex_result,
        llm_spans={0: (start, start + len(partial))},
        tex_source_trusted=True,
    )

    statement_span = dict(result.statement_locations)[0].span
    proof_decision = result.proof_decisions[0]
    assert proof_decision.decision == "attached"
    assert proof_decision.markdown_start_offset is not None
    assert proof_decision.markdown_start_offset >= statement_span.end


def test_fidelity_expansion_blocks_overlapping_source_only_recovery() -> None:
    partial = (
        "Every compact metric space in this complete separable setting has one "
        "finite epsilon net for every positive scale and admits a fixed countable "
        "dense subset under the stated regularity assumptions and all compatible "
        "maps preserve these objects throughout the canonical construction."
    )
    added = "The final uniqueness clause holds for every admissible construction."
    complete = f"{partial} {added}"
    markdown = f"# Theorem 1\n{complete}\n# Proof\nImmediate."
    start = markdown.index(partial)
    owner = _statement(0, complete, display_number="1")
    duplicate = _statement(1, added)
    tex_result = replace(
        _tex((owner, duplicate)),
        statement_display_projections={
            owner.tex_id: TexStatementDisplayProjection("rendered", complete),
            duplicate.tex_id: TexStatementDisplayProjection("rendered", added),
        },
    )

    result = reconcile_statements(
        [_llm(partial, 0)],
        markdown_text=markdown,
        tex_result=tex_result,
        llm_spans={0: (start, start + len(partial))},
        tex_source_trusted=True,
    )

    assert result.fidelity_decisions[0].action == "replace_from_ocr"
    assert result.statement_decisions[1].decision == "ambiguous"
    assert len(result.statements) == 1
    assert len(result.statement_locations) == 1


def test_fidelity_abstains_when_part_of_missing_content_is_in_proof() -> None:
    partial = (
        "Every compact metric space in this complete setting has a finite epsilon "
        "net at every positive scale and admits a countable dense subset under "
        "the stated regularity assumptions while all compatible maps preserve "
        "these objects throughout the canonical construction."
    )
    relocated = "The first omitted conclusion holds."
    complete = f"{partial} {relocated} A second conclusion follows."
    markdown = f"# Theorem 1\n{complete}\n# Proof\n{relocated}"
    start = markdown.index(partial)
    statement = _statement(0, complete, display_number="1")

    result = reconcile_statements(
        [_llm(partial, 0, proof=relocated)],
        markdown_text=markdown,
        tex_result=_tex_with_display(statement, complete),
        llm_spans={0: (start, start + len(partial))},
        tex_source_trusted=True,
    )

    fidelity = result.fidelity_decisions[0]
    assert fidelity.outcome == "local_content_conflict"
    assert fidelity.action == "abstain"
    assert "missing_content_is_in_llm_related_field" in fidelity.reason_codes
    assert result.statements[0]["statement"] == partial
    assert result.statements[0]["proof"] == relocated


def test_fidelity_replaces_from_tex_without_claiming_complete_ocr_geometry() -> None:
    complete = (
        "Every compact metric space has a finite epsilon net and one dense set. "
        "Uniqueness follows."
    )
    partial = "Every compact metric space has a finite epsilon net and one dense set."
    markdown = f"# Theorem 1\n{partial}\n# Proof\nImmediate."
    start = markdown.index(partial)
    statement = _statement(0, complete, display_number="1")

    result = reconcile_statements(
        [_llm(partial, 0)],
        markdown_text=markdown,
        tex_result=_tex_with_display(statement, complete),
        llm_spans={0: (start, start + len(partial))},
        tex_source_trusted=True,
    )

    fidelity = result.fidelity_decisions[0]
    assert fidelity.outcome == "ocr_incomplete_tex_complete"
    assert fidelity.action == "replace_from_tex"
    assert fidelity.final_text_origin == "tex"
    assert result.statements[0]["statement"] == complete
    assert dict(result.statement_locations) == {}
    assert fidelity.visible_ocr_start_offset == start
    assert "complete_ocr_body_not_established" in fidelity.reason_codes
    assert "ocr_locator:completeness_gate" in fidelity.reason_codes


def test_fidelity_does_not_publish_a_high_scoring_but_incomplete_ocr_body() -> None:
    words = [f"term{index}" for index in range(50)]
    complete = " ".join(words) + "."
    ocr_partial = " ".join(words[:-2]) + "."
    llm_partial = " ".join(words[:-5]) + "."
    markdown = f"# Theorem 1\n{ocr_partial}\n# Proof\nImmediate."
    statement = _statement(0, complete, display_number="1")

    result = reconcile_statements(
        [_llm(llm_partial, 0)],
        markdown_text=markdown,
        tex_result=_tex_with_display(statement, complete),
        llm_spans={0: None},
        tex_source_trusted=True,
    )

    fidelity = result.fidelity_decisions[0]
    assert fidelity.tex_ocr_scores is not None
    assert fidelity.tex_ocr_scores.multiset_recall >= 0.94
    assert fidelity.outcome == "ocr_incomplete_tex_complete"
    assert fidelity.action == "replace_from_tex"
    assert "ocr_candidate_incomplete_against_tex" in fidelity.reason_codes
    assert result.statements[0]["statement"] == complete
    assert dict(result.statement_locations) == {}


def test_fidelity_abstains_when_strict_tex_projection_abstained() -> None:
    text = "Every compact metric space has a finite epsilon net and one dense set."
    statement = _statement(0, text)
    tex_result = replace(
        _tex((statement,)),
        statement_display_projections={
            statement.tex_id: TexStatementDisplayProjection(
                status="abstained",
                markdown=None,
                diagnostics=(
                    TexDisplayDiagnostic("complex_macro", "parameterized macro"),
                ),
            )
        },
    )

    result = reconcile_statements(
        [_llm(text, 0)],
        markdown_text=text,
        tex_result=tex_result,
        llm_spans={0: (0, len(text))},
        tex_source_trusted=True,
    )

    assert result.fidelity_decisions[0].outcome == "not_evaluable"
    assert result.fidelity_decisions[0].action == "abstain"
    assert result.statements[0]["statement"] == text


def test_unknown_commands_cannot_create_an_exact_or_fuzzy_identity() -> None:
    shared = "Every sufficiently regular compact object has one canonical limit"
    tex_text = rf"{shared} \Foo."
    llm_text = rf"{shared} \Bar."

    result = reconcile_statements(
        [_llm(llm_text, 0, statement_type="Theorem")],
        markdown_text=llm_text,
        tex_result=_tex((_statement(0, tex_text, statement_type="lemma"),)),
        llm_spans={0: (0, len(llm_text))},
        policy=ReconciliationPolicy(automatic_recovery_enabled=False),
    )

    decision = result.statement_decisions[0]
    assert decision.decision in {"ambiguous", "unmatched"}
    assert decision.method != "exact"
    assert result.statements[0]["type"] == "Theorem"


def test_shared_unknown_command_is_not_exact_but_can_match_by_full_body() -> None:
    text = "Every sufficiently regular compact object has one canonical limit \\Foo."

    result = reconcile_statements(
        [_llm(text, 0)],
        markdown_text=text,
        tex_result=_tex((_statement(0, text),)),
        llm_spans={0: (0, len(text))},
        policy=ReconciliationPolicy(automatic_recovery_enabled=False),
    )

    decision = result.statement_decisions[0]
    assert decision.decision == "matched"
    assert decision.method == "fuzzy"


def test_conflicting_lossy_math_structures_do_not_match() -> None:
    shared = "For every sufficiently regular compact object the canonical value is"
    tex_text = rf"{shared} \frac{{n}}{{k}}."
    llm_text = rf"{shared} \binom{{n}}{{k}}."

    result = reconcile_statements(
        [_llm(llm_text, 0)],
        markdown_text=llm_text,
        tex_result=_tex((_statement(0, tex_text),)),
        llm_spans={0: (0, len(llm_text))},
        policy=ReconciliationPolicy(automatic_recovery_enabled=False),
    )

    assert result.statement_decisions[0].decision in {"ambiguous", "unmatched"}
    assert result.statement_decisions[0].method != "exact"


@pytest.mark.parametrize(
    ("tex_types", "llm_types", "decisions", "llm_assignments"),
    [
        (("theorem",), ("Theorem",), ("matched",), (0,)),
        (
            ("theorem", "lemma"),
            ("Theorem", "Lemma"),
            ("ambiguous", "ambiguous"),
            (None, None),
        ),
        (
            ("lemma", "theorem"),
            ("Theorem", "Lemma"),
            ("ambiguous", "ambiguous"),
            (None, None),
        ),
        (("theorem",), (None,), ("matched",), (0,)),
        (
            ("theorem", "theorem"),
            ("Theorem",),
            ("ambiguous", "ambiguous"),
            (None,),
        ),
        (
            ("theorem",),
            ("Theorem", "Theorem"),
            ("ambiguous",),
            (None, None),
        ),
        (
            ("theorem", "lemma"),
            ("Theorem",),
            ("ambiguous", "ambiguous"),
            (None,),
        ),
        (("theorem",), ("Lemma",), ("matched",), (0,)),
        (
            ("theorem", "lemma"),
            (None,),
            ("ambiguous", "ambiguous"),
            (None,),
        ),
    ],
)
def test_exact_group_bucket_resolution(
    tex_types: tuple[str, ...],
    llm_types: tuple[str | None, ...],
    decisions: tuple[str, ...],
    llm_assignments: tuple[int | None, ...],
) -> None:
    tex_rows, llm_rows = _exact_group_rows(tex_types, llm_types)

    reconciler_module._claim_exact_matches(tex_rows, llm_rows)

    assert tuple(row.decision.decision for row in tex_rows) == decisions
    assert tuple(row.tex_index for row in llm_rows) == llm_assignments


def test_large_exact_duplicate_group_abstains() -> None:
    tex_rows, llm_rows = _exact_group_rows(
        ("theorem",) * 500,
        ("Theorem",) * 500,
    )

    reconciler_module._claim_exact_matches(tex_rows, llm_rows)

    assert all(row.decision.decision == "ambiguous" for row in tex_rows)


def test_public_reconciliation_classifies_raw_locations_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = "Every compact metric space has a finite epsilon net."
    original = reconciler_module.classify_statement_span_offsets
    calls = 0

    def counting_classification(
        *,
        document_markdown: str,
        statement_text: str,
        start: object,
        end: object,
    ) -> StatementSpanValidation:
        nonlocal calls
        calls += 1
        return original(
            document_markdown=document_markdown,
            statement_text=statement_text,
            start=start,
            end=end,
        )

    monkeypatch.setattr(
        reconciler_module,
        "classify_statement_span_offsets",
        counting_classification,
    )

    result = reconcile_statements(
        [_llm(text, 0)],
        markdown_text=text,
        tex_result=None,
        llm_spans={0: (0, len(text))},
    )

    assert calls == 1
    assert dict(result.statement_locations)[0].span == TextSpan(0, len(text))


def test_exact_match_ignores_llm_type_and_publishes_tex_type() -> None:
    text = "Every compact metric space has a finite epsilon net."
    result = reconcile_statements(
        [_llm(text, 0, statement_type="Lemma")],
        markdown_text=text,
        tex_result=_tex((_statement(0, text),)),
        llm_spans={0: (0, len(text))},
    )

    assert result.tex_to_final_index == ((0, 0),)
    assert result.statement_decisions[0].decision == "matched"
    assert result.statements[0]["type"] == "Theorem"


def test_repeated_exact_content_is_ambiguous() -> None:
    text = "A repeated theorem statement with enough words for matching."
    result = reconcile_statements(
        [_llm(text, 0), _llm(text, 1)],
        markdown_text=f"{text}\n{text}",
        tex_result=_tex((_statement(0, text),)),
    )
    assert result.statement_decisions[0].decision == "ambiguous"
    assert result.tex_to_final_index == ()


def test_repeated_exact_content_is_not_disambiguated_by_llm_type() -> None:
    text = "A shared body can occur under two distinct statement environments."
    result = reconcile_statements(
        [
            _llm(text, 0, statement_type="Theorem"),
            _llm(text, 1, statement_type="Lemma"),
        ],
        markdown_text=f"{text}\n{text}",
        tex_result=_tex(
            (
                _statement(0, text, statement_type="theorem"),
                _statement(1, text, statement_type="lemma"),
            )
        ),
    )
    assert [row.decision for row in result.statement_decisions] == [
        "ambiguous",
        "ambiguous",
    ]
    assert result.tex_to_final_index == ()


def test_fuzzy_match_obeys_threshold_and_order_evidence() -> None:
    tex_text = "Every bounded sequence of real numbers has a convergent subsequence."
    llm_text = (
        "Every bounded sequence in the real numbers has a convergent subsequence."
    )
    result = reconcile_statements(
        [_llm(llm_text, 0, statement_type="Lemma")],
        markdown_text=llm_text,
        tex_result=_tex((_statement(0, tex_text),)),
        llm_spans={0: (0, len(llm_text))},
        policy=replace(
            ReconciliationPolicy(),
            duplicate_gate=ContentGateThresholds(4, 0.75, 0.75, 0.75),
        ),
    )
    assert result.statement_decisions[0].decision == "matched"
    assert result.statement_decisions[0].method == "fuzzy"
    assert result.statements[0]["type"] == "Theorem"
    assert dict(result.statement_locations)[0].span == TextSpan(0, len(llm_text))


def test_fuzzy_match_requires_the_minimum_shared_token_evidence() -> None:
    tex_text = "alpha beta gamma delta epsilon zeta eta theta"
    llm_text = "alpha beta gamma delta epsilon zeta eta iota"
    tex_result = _tex((_statement(0, tex_text),))

    default = reconcile_statements(
        [_llm(llm_text, 0)],
        markdown_text=llm_text,
        tex_result=tex_result,
        policy=ReconciliationPolicy(automatic_recovery_enabled=False),
    )
    relaxed = reconcile_statements(
        [_llm(llm_text, 0)],
        markdown_text=llm_text,
        tex_result=tex_result,
        policy=replace(
            ReconciliationPolicy(automatic_recovery_enabled=False),
            duplicate_gate=ContentGateThresholds(7, 0.80, 0.70, 0.70),
        ),
    )

    assert default.statement_decisions[0].decision == "unmatched"
    assert relaxed.statement_decisions[0].decision == "matched"


def test_fuzzy_matching_requires_a_unique_reciprocal_best(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tex_rows: list[reconciler_module._TexRow] = []
    for index, text in enumerate(("tex zero", "tex one")):
        normalized = reconciler_module.PreparedStatementContent.from_text(text)
        statement = _statement(index, text)
        tex_rows.append(
            reconciler_module._TexRow(
                position=index,
                statement=statement,
                matching_text=text,
                normalized=normalized,
                decision=reconciler_module._base_statement_decision(
                    index, statement, normalized
                ),
            )
        )
    llm_rows = reconciler_module._llm_rows(
        [_llm("llm zero", 0), _llm("llm one", 1)],
        locations={0: None, 1: None},
    )
    ordered_scores = {
        ("tex zero", "llm zero"): 0.95,
        ("tex zero", "llm one"): 0.80,
        ("tex one", "llm zero"): 0.90,
        ("tex one", "llm one"): 0.85,
    }

    def fixed_scores(
        source: reconciler_module.PreparedStatementContent,
        candidate: reconciler_module.PreparedStatementContent,
    ) -> reconciler_module.ContentMatchScores:
        return reconciler_module.ContentMatchScores(
            overlap_count=8,
            multiset_recall=0.8,
            multiset_precision=0.8,
            ordered_similarity=ordered_scores[(source.text, candidate.text)],
        )

    monkeypatch.setattr(reconciler_module, "score_content", fixed_scores)

    reconciler_module._claim_fuzzy_matches(tex_rows, llm_rows, ReconciliationPolicy())

    assert tex_rows[0].decision.decision == "matched"
    assert tex_rows[0].decision.llm_index == 0
    assert tex_rows[1].decision.decision == "ambiguous"
    assert tex_rows[1].decision.reason == "best fuzzy candidate is not reciprocal"
    assert [row.tex_index for row in llm_rows] == [0, None]


def test_fuzzy_matching_abstains_on_an_exact_best_score_tie(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tex_rows, llm_rows = _exact_group_rows(("theorem",), ("Theorem", "Lemma"))

    def tied_scores(
        _source: reconciler_module.PreparedStatementContent,
        _candidate: reconciler_module.PreparedStatementContent,
    ) -> reconciler_module.ContentMatchScores:
        return reconciler_module.ContentMatchScores(
            overlap_count=8,
            multiset_recall=0.8,
            multiset_precision=0.8,
            ordered_similarity=0.9,
        )

    monkeypatch.setattr(reconciler_module, "score_content", tied_scores)

    reconciler_module._claim_fuzzy_matches(tex_rows, llm_rows, ReconciliationPolicy())

    assert tex_rows[0].decision.decision == "ambiguous"
    assert (
        tex_rows[0].decision.reason == "fuzzy candidates have an exact best-score tie"
    )
    assert [row.tex_index for row in llm_rows] == [None, None]


def test_safe_recovery_changes_only_union_admission() -> None:
    body = "Every continuous function on a compact set is uniformly continuous."
    markdown = f"# Theorem 1\n{body}"
    tex_result = _tex((_statement(0, body, display_number="1"),))
    disabled = reconcile_statements(
        [],
        markdown_text=markdown,
        tex_result=tex_result,
        policy=ReconciliationPolicy(automatic_recovery_enabled=False),
    )
    enabled = reconcile_statements([], markdown_text=markdown, tex_result=tex_result)
    assert disabled.statement_decisions[0].decision == "recovered"
    assert enabled.statement_decisions[0].decision == "recovered"
    assert (
        disabled.statement_decisions[0].markdown_start_offset
        == enabled.statement_decisions[0].markdown_start_offset
    )
    assert disabled.statements == ()
    assert len(enabled.statements) == 1
    assert dict(enabled.statement_locations)[0].span == TextSpan(
        markdown.index(body), len(markdown)
    )


def test_recovery_classifies_the_final_ocr_payload() -> None:
    tex_body = "Every continuous function on a compact set is uniformly continuous."
    ocr_body = "Every continuous function on a compact set is\nuniformly continuous."
    markdown = f"# Theorem 1\n{ocr_body}"

    result = reconcile_statements(
        [],
        markdown_text=markdown,
        tex_result=_tex((_statement(0, tex_body, display_number="1"),)),
        policy=ReconciliationPolicy(automatic_recovery_enabled=True),
    )

    assert result.statement_decisions[0].decision == "recovered"
    assert result.statements[0]["statement"] == ocr_body
    assert dict(result.statement_locations)[0].validation.kind == "exact"


def test_default_recovery_projects_resolved_tex_references() -> None:
    first = _statement(
        0,
        "Every compact metric space is complete.",
        display_number="1",
    )
    second = _statement(
        1,
        "Every finite metric space is compact.",
        display_number="2",
    )
    target = TexReferenceTarget(
        target_id="target-first",
        target_kind="statement",
        latex_label=first.latex_label,
        display_number=first.display_number,
        statement_id=first.tex_id,
    )
    mention = TexReferenceMention(
        mention_id="mention-second-to-first",
        owner_kind="statement",
        owner_id=second.tex_id,
        raw_tex=r"\ref{thm:0}",
        command="ref",
        labels=("thm:0",),
        span=_span(40),
        resolution_status="linked",
        target_ids=(target.target_id,),
    )
    tex_result = replace(
        _tex((first, second)),
        reference_mentions=(mention,),
        reference_targets=(target,),
    )
    markdown = f"# Theorem 1\n{first.raw_tex}\n# Theorem 2\n{second.raw_tex}"

    reconciliation = reconcile_statements(
        [],
        markdown_text=markdown,
        tex_result=tex_result,
    )
    projection = project_reconciled_tex_statement_reference_edges(
        reconciliation.statements,
        tex_result=tex_result,
        reconciliation=reconciliation,
    )

    assert reconciliation.tex_to_final_index == ((0, 0), (1, 1))
    assert [row.decision for row in reconciliation.statement_decisions] == [
        "recovered",
        "recovered",
    ]
    assert [row["statement"] for row in projection.statements] == [
        first.raw_tex,
        second.raw_tex,
    ]
    assert projection.decisions[0].decision == "projected"
    assert projection.statements[1]["references"][0]["resolved_index"] == 0
    assert projection.statements[0]["used_by"][0]["statement_index"] == 1


def test_recovery_rejects_template_provenance() -> None:
    body = "Every continuous function on a compact set is uniformly continuous."
    result = reconcile_statements(
        [],
        markdown_text=f"# Theorem 1\n{body}",
        tex_result=_tex((_statement(0, body, source_file="template/paper.tex"),)),
        policy=ReconciliationPolicy(automatic_recovery_enabled=True),
    )
    assert result.statement_decisions[0].decision == "unmatched"
    assert result.statements == ()


@pytest.mark.parametrize("source_file", ["template.tex", "sample-paper.tex"])
def test_recovery_rejects_template_like_filenames(source_file: str) -> None:
    body = "Every continuous function on a compact set is uniformly continuous."
    result = reconcile_statements(
        [],
        markdown_text=f"# Theorem 1\n{body}",
        tex_result=_tex((_statement(0, body, source_file=source_file),)),
        policy=ReconciliationPolicy(automatic_recovery_enabled=True),
    )
    assert result.statement_decisions[0].decision == "unmatched"


def test_recovery_rejects_body_beneath_incompatible_heading() -> None:
    body = "Every continuous function on a compact set is uniformly continuous."
    result = reconcile_statements(
        [],
        markdown_text=f"# Lemma 1\n{body}",
        tex_result=_tex((_statement(0, body, statement_type="theorem"),)),
        policy=ReconciliationPolicy(automatic_recovery_enabled=True),
    )
    assert result.statement_decisions[0].decision == "unmatched"
    assert "incompatible statement heading" in (
        result.statement_decisions[0].reason or ""
    )


def test_recovery_rejects_truncated_ocr_body() -> None:
    body = (
        "Every continuous function on a compact metric space is uniformly continuous "
        "with a modulus that works simultaneously for every point in the domain."
    )
    truncated = body[: body.index(" with a modulus")]
    result = reconcile_statements(
        [],
        markdown_text=f"# Theorem 1\n{truncated}",
        tex_result=_tex((_statement(0, body),)),
        policy=ReconciliationPolicy(automatic_recovery_enabled=True),
    )
    assert result.statement_decisions[0].decision == "unmatched"
    assert result.statements == ()


def test_recovery_rejects_repeated_and_unanchored_tex_content() -> None:
    repeated = "Every finite-dimensional normed vector space is complete."
    repeated_result = reconcile_statements(
        [],
        markdown_text=f"# Theorem 1\n{repeated}",
        tex_result=_tex((_statement(0, repeated), _statement(1, repeated))),
        policy=ReconciliationPolicy(automatic_recovery_enabled=True),
    )
    assert [row.decision for row in repeated_result.statement_decisions] == [
        "ambiguous",
        "ambiguous",
    ]
    assert repeated_result.statements == ()

    absent = "Every compact Hausdorff space is normal."
    absent_result = reconcile_statements(
        [],
        markdown_text="# Introduction\nNo theorem statement appears here.",
        tex_result=_tex((_statement(0, absent),)),
        policy=ReconciliationPolicy(automatic_recovery_enabled=True),
    )
    assert absent_result.statement_decisions[0].decision == "unmatched"
    assert absent_result.statements == ()


def test_overlapping_recovery_claims_all_abstain() -> None:
    body = "Every continuous function on a compact set is uniformly continuous."
    similar = "Each continuous function on a compact set is uniformly continuous."
    policy = replace(
        ReconciliationPolicy(automatic_recovery_enabled=True),
        statement_location_gate=ContentGateThresholds(1, 0.70, 0.70, 0.70),
    )
    result = reconcile_statements(
        [],
        markdown_text=f"# Theorem 1\n{body}",
        tex_result=_tex((_statement(0, body), _statement(1, similar))),
        policy=policy,
    )
    assert [row.decision for row in result.statement_decisions] == [
        "ambiguous",
        "ambiguous",
    ]
    assert result.statements == ()


def test_prefix_span_is_not_used_as_canonical_safety_interval() -> None:
    text = "Every finite group of prime order is cyclic and has no nontrivial subgroup."
    prefix_end = text.index(" is cyclic")
    result = reconcile_statements(
        [_llm(text, 0)],
        markdown_text=text,
        tex_result=_tex((_statement(0, text),)),
        llm_spans={0: (0, prefix_end)},
    )
    assert result.statement_decisions[0].decision == "matched"
    assert result.statement_decisions[0].markdown_start_offset is None
    assert any("not complete" in item for item in result.diagnostics)


def test_public_reconciler_uses_canonical_statement_span_validation() -> None:
    common = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen"
    statement = f"{common} abcdefghijklmnopqrstuvwxyz conclusion"
    ocr = f"{common} zyxwvutsrqponmlkjihgfedcba conclusion"
    validation = classify_statement_span_offsets(
        document_markdown=ocr,
        statement_text=statement,
        start=0,
        end=len(ocr),
    )
    assert validation.accepted is False

    result = reconcile_statements(
        [_llm(statement, 0)],
        markdown_text=ocr,
        tex_result=_tex((_statement(0, statement),)),
        llm_spans={0: (0, len(ocr))},
    )
    assert result.statement_decisions[0].decision == "matched"
    assert result.statement_decisions[0].markdown_start_offset is None


def test_explicit_unresolved_proof_does_not_fall_back() -> None:
    statement = _statement(0, "Every compact metric space is complete.")
    proof = replace(
        _proof(
            0,
            "This follows from sequential compactness.",
            owner_id=None,
            title="Theorem 9",
            status="unassociated",
        ),
        ownership=ProofOwnershipResolution(
            status="failed",
            claim_kind="visible",
            failure="unresolved",
            raw_claim="Theorem 9",
            claim_type="theorem",
            claim_number="9",
        ),
    )
    result = reconcile_statements(
        [_llm(statement.raw_tex, 0)],
        markdown_text=statement.raw_tex,
        tex_result=_tex((statement,), (proof,)),
        llm_spans={0: (0, len(statement.raw_tex))},
    )
    assert result.proof_decisions[0].decision == "ambiguous"
    assert result.proof_decisions[0].owner_tex_index is None
    assert result.proof_decisions[0].ownership.failure == "unresolved"


@pytest.mark.parametrize("recovery_enabled", [False, True])
def test_2101_10467_unlabeled_number_pattern_resolves_from_matched_author_label(
    tmp_path: Path, recovery_enabled: bool
) -> None:
    (tmp_path / "paper.tex").write_text(
        r"""
\documentclass{article}
\newtheorem{thm}{Theorem}
\begin{document}
\begin{thm}The named earlier theorem.\end{thm}
\begin{thm}The adjacent theorem.\end{thm}
\begin{proof}[Proof of Theorem 3]
This proof explicitly names an unavailable visible number.
\end{proof}
\end{document}
""",
        encoding="utf-8",
    )
    tex_result = extract_tex_directory(tmp_path)
    proof = tex_result.proof_candidates[0]
    first, adjacent = tex_result.statements

    assert proof.ownership.raw_claim == "Theorem 3"
    assert proof.ownership.status == "failed"
    assert proof.ownership.claim_kind == "visible"
    assert proof.ownership.failure == "unresolved"
    assert proof.ownership.claim_type == "theorem"
    assert proof.ownership.claim_number == "3"
    assert proof.ownership.owner_statement_id is None
    assert proof.ownership.owner_statement_id != adjacent.tex_id

    markdown = f"{first.raw_tex}\n{adjacent.raw_tex}\n{proof.raw_tex}"
    adjacent_start = markdown.index(adjacent.raw_tex)
    result = reconcile_statements(
        [
            _llm(first.raw_tex, 0, author_label="3"),
            _llm(adjacent.raw_tex, 1, author_label="8"),
        ],
        markdown_text=markdown,
        tex_result=tex_result,
        llm_spans={
            0: (0, len(first.raw_tex)),
            1: (adjacent_start, adjacent_start + len(adjacent.raw_tex)),
        },
        policy=ReconciliationPolicy(automatic_recovery_enabled=recovery_enabled),
    )

    assert result.proof_decisions[0].decision == "attached"
    assert result.proof_decisions[0].owner_tex_index == 0
    assert result.proof_decisions[0].ownership.method == "matched_llm_author_label"


@pytest.mark.parametrize("recovery_enabled", [False, True])
def test_synthetic_proof_source_resolves_fixed_pdf_proof_end_to_end(
    recovery_enabled: bool,
) -> None:
    fixture_root = Path(__file__).parents[2] / "fixtures" / "reconciliation"
    fixture = json.loads(
        (fixture_root / "2012.40046_theorem3.json").read_text(encoding="utf-8")
    )
    source_root = (
        Path(__file__).parents[2]
        / "fixtures"
        / "research_statement_compatibility"
        / "2012.40046"
        / "source"
    )
    tex_result = extract_tex_directory(source_root)
    owner_tex_index = fixture["owner_tex_index"]
    owner = tex_result.statements[owner_tex_index]
    proof = next(
        candidate
        for candidate in tex_result.proof_candidates
        if candidate.title == "Proof of Theorem 3"
    )
    assert "prime tray $P$" in owner.raw_tex
    assert proof.ownership.status == "failed"
    assert proof.ownership.claim_kind == "visible"
    assert proof.ownership.claim_number == "3"

    markdown = fixture["markdown"]
    llm_span = tuple(fixture["llm_span"])
    proof_span = tuple(fixture["proof_span"])

    result = reconcile_statements(
        [FlattenedStatement.from_payload(fixture["llm_statement"])],
        markdown_text=markdown,
        tex_result=tex_result,
        llm_spans={0: llm_span},
        policy=ReconciliationPolicy(automatic_recovery_enabled=recovery_enabled),
    )

    decision = next(
        item for item in result.proof_decisions if item.proof_id == proof.proof_id
    )
    assert decision.decision == "attached"
    assert decision.owner_tex_index == owner_tex_index
    assert decision.ownership.status == "resolved"
    assert decision.ownership.method == "matched_llm_author_label"
    assert decision.ownership.claim_type == "theorem"
    assert decision.ownership.claim_number == "3"
    assert (decision.markdown_start_offset, decision.markdown_end_offset) == proof_span
    assert result.statements[0]["proof"] == markdown[slice(*proof_span)]
    assert sum(item.decision == "attached" for item in result.proof_decisions) == 1


@pytest.mark.parametrize("distinct_key", ["thm.owner", "Thm-Owner"])
def test_synthetic_proof_fixture_distinct_source_key_cannot_redirect_ownership(
    tmp_path: Path, distinct_key: str
) -> None:
    fixture_root = Path(__file__).parents[2] / "fixtures"
    fixture = json.loads(
        (fixture_root / "reconciliation" / "2012.40046_theorem3.json").read_text(
            encoding="utf-8"
        )
    )
    source_path = (
        fixture_root
        / "research_statement_compatibility"
        / "2012.40046"
        / "source"
        / "synthetic-proof-ownership.tex"
    )
    source = source_path.read_text(encoding="utf-8")
    statement_marker = (
        "\\begin{thm}\nIf a violet token has a prime tray $P$, then $P$ has the mirror property."
    )
    assert source.count(statement_marker) == 1
    source = source.replace(
        statement_marker,
        "\\begin{thm}\\label{Thm.Owner}\n"
        "If a violet token has a prime tray $P$, then $P$ has the mirror property.",
    )
    assert source.count("[Proof of Theorem 3]") == 1
    source = source.replace(
        "[Proof of Theorem 3]",
        rf"[Proof of Theorem~\ref{{{distinct_key}}}]",
    )
    (tmp_path / "synthetic-proof-ownership.tex").write_text(source, encoding="utf-8")

    tex_result = extract_tex_directory(tmp_path)
    owner = tex_result.statements[fixture["owner_tex_index"]]
    proof = next(
        candidate
        for candidate in tex_result.proof_candidates
        if candidate.title is not None and distinct_key in candidate.title
    )
    assert owner.source_labels == (SourceLabelKey("Thm.Owner"),)
    assert proof.ownership.status == "failed"
    assert proof.ownership.failure == "unresolved"
    assert proof.ownership.claim_labels == (SourceLabelKey(distinct_key),)

    result = reconcile_statements(
        [FlattenedStatement.from_payload(fixture["llm_statement"])],
        markdown_text=fixture["markdown"],
        tex_result=tex_result,
        llm_spans={0: tuple(fixture["llm_span"])},
    )
    decision = next(
        item for item in result.proof_decisions if item.proof_id == proof.proof_id
    )
    assert decision.decision == "ambiguous"
    assert decision.owner_tex_index is None
    assert sum(item.decision == "attached" for item in result.proof_decisions) == 0


def test_recovered_latex_label_is_not_visible_owner_evidence() -> None:
    statement = replace(
        _statement(0, "A recoverable theorem with no display number."),
        latex_label="3",
    )
    proof = replace(
        _proof(1, "An independently unavailable proof.", owner_id=None),
        ownership=ProofOwnershipResolution(
            status="failed",
            claim_kind="visible",
            failure="unresolved",
            raw_claim="Theorem 3",
            claim_type="theorem",
            claim_number="3",
        ),
    )
    markdown = statement.raw_tex

    disabled = reconcile_statements(
        [],
        markdown_text=markdown,
        tex_result=_tex((statement,), (proof,)),
        policy=ReconciliationPolicy(automatic_recovery_enabled=False),
    )
    enabled = reconcile_statements(
        [],
        markdown_text=markdown,
        tex_result=_tex((statement,), (proof,)),
        policy=ReconciliationPolicy(automatic_recovery_enabled=True),
    )

    assert disabled.proof_decisions[0].ownership.failure == "unresolved"
    assert enabled.proof_decisions[0].ownership.failure == "unresolved"
    assert disabled.proof_decisions[0].owner_tex_index is None
    assert enabled.proof_decisions[0].owner_tex_index is None
    assert enabled.statements[0]["author_label"] is None


def test_matched_tex_display_number_recovers_missing_visible_author_label() -> None:
    statement = _statement(
        0,
        "An algorithm whose explicit caption number is two.",
        statement_type="algorithm",
        display_number="2",
    )

    result = reconcile_statements(
        [_llm(statement.raw_tex, 0, statement_type="Algorithm")],
        markdown_text=statement.raw_tex,
        tex_result=_tex((statement,)),
        llm_spans={0: (0, len(statement.raw_tex))},
    )

    assert result.statements[0]["type"] == "Algorithm"
    assert result.statements[0]["author_label"] == "2"
    assert result.statements[0]["system_number"] == "1"


def test_structural_ocr_lead_in_recovers_missing_visible_author_label() -> None:
    body = "Input: Execute the following explicitly captioned procedure."
    markdown = f"This procedure is formalized in Algorithm 2.\n\n{body}"
    start = markdown.index(body)

    result = reconcile_statements(
        [_llm(body, 0, statement_type="Algorithm")],
        markdown_text=markdown,
        tex_result=None,
        llm_spans={0: (start, len(markdown))},
    )

    assert result.statements[0]["author_label"] == "2"
    assert result.statements[0]["system_number"] == "1"


def test_structural_ocr_heading_recovers_missing_visible_author_label() -> None:
    body = "Input: Execute the captioned procedure."
    markdown = f"**Algorithm 4 Identification procedure**\n\n{body}"
    start = markdown.index(body)

    result = reconcile_statements(
        [_llm(body, 0, statement_type="Algorithm")],
        markdown_text=markdown,
        tex_result=None,
        llm_spans={0: (start, len(markdown))},
    )

    assert result.statements[0]["author_label"] == "4"
    assert result.statements[0]["system_number"] == "1"


def test_bold_inline_body_recovers_missing_visible_author_label() -> None:
    body = "Every input has a unique output."
    markdown = f"**Theorem 2. {body}**"
    start = markdown.index(body)

    result = reconcile_statements(
        [_llm(body, 0)],
        markdown_text=markdown,
        tex_result=None,
        llm_spans={0: (start, start + len(body))},
    )

    assert result.statements[0]["author_label"] == "2"
    assert result.statements[0]["system_number"] == "1"


def test_bold_heading_cannot_publish_a_partial_author_label() -> None:
    body = "Input: Execute the procedure without a declared number."
    markdown = f"**Algorithm 1st.** {body}"
    start = markdown.index(body)

    result = reconcile_statements(
        [_llm(body, 0, statement_type="Algorithm")],
        markdown_text=markdown,
        tex_result=None,
        llm_spans={0: (start, len(markdown))},
    )

    assert result.statements[0]["author_label"] is None


def test_location_and_author_label_recovery_share_one_rendered_heading_parse() -> None:
    body = "Input: Execute the case-labeled procedure."
    markdown = f"# Algorithm a1\n{body}"
    start = markdown.index(body)
    location_index = build_ocr_location_index(markdown)
    candidates = _structured_candidates(
        markdown,
        start=0,
        end=len(markdown),
        kind="statement",
        canonical_type="algorithm",
        display_number="A1",
        location_index=location_index,
    )

    result = reconcile_statements(
        [_llm(body, 0, statement_type="Algorithm")],
        markdown_text=markdown,
        tex_result=None,
        llm_spans={0: (start, len(markdown))},
    )

    assert len(candidates) == 1
    assert candidates[0].heading_label == "a1"
    assert result.statements[0]["author_label"] == "a1"


def test_incidental_ocr_mention_does_not_infer_an_author_label() -> None:
    body = "Input: Execute an otherwise unlabeled procedure."
    markdown = f"We compare this with Algorithm 2.\n\n{body}"
    start = markdown.index(body)

    result = reconcile_statements(
        [_llm(body, 0, statement_type="Algorithm")],
        markdown_text=markdown,
        tex_result=None,
        llm_spans={0: (start, len(markdown))},
    )

    assert result.statements[0]["author_label"] is None
    assert result.statements[0]["system_number"] == "1"


def test_matched_llm_number_cannot_override_conflicting_tex_display_number() -> None:
    statement = _statement(
        0,
        "A theorem whose canonical display number is four.",
        display_number="4",
    )
    proof = replace(
        _proof(1, "A proof explicitly naming theorem three.", owner_id=None),
        ownership=ProofOwnershipResolution(
            status="failed",
            claim_kind="visible",
            failure="unresolved",
            raw_claim="Theorem 3",
            claim_type="theorem",
            claim_number="3",
        ),
    )
    markdown = f"{statement.raw_tex}\n{proof.raw_tex}"

    result = reconcile_statements(
        [_llm(statement.raw_tex, 0, author_label="3")],
        markdown_text=markdown,
        tex_result=_tex((statement,), (proof,)),
        llm_spans={0: (0, len(statement.raw_tex))},
    )

    decision = result.proof_decisions[0]
    assert decision.decision == "ambiguous"
    assert decision.owner_tex_index is None
    assert decision.ownership.status == "failed"
    assert decision.ownership.failure == "conflicting"
    assert decision.ownership.claim_number == "3"
    assert result.statements[0]["author_label"] == "3"
    assert result.statements[0]["system_number"] == "1"


@pytest.mark.parametrize(
    ("title", "expected_failure"),
    [
        (r"Proof of Theorem \cref{known,missing}", "conflicting"),
        (r"Proof of Theorem \ref{lemma:known}", "wrong_type"),
    ],
)
def test_partial_or_type_conflicting_explicit_claim_abstains(
    tmp_path: Path, title: str, expected_failure: str
) -> None:
    (tmp_path / "paper.tex").write_text(
        "\\documentclass{article}\n"
        "\\begin{document}\n"
        "\\begin{lemma}\\label{lemma:known}Known lemma.\\end{lemma}\n"
        f"\\begin{{proof}}[{title}]Claimed proof.\\end{{proof}}\n"
        "\\end{document}\n",
        encoding="utf-8",
    )

    tex_result = extract_tex_directory(tmp_path)
    proof = tex_result.proof_candidates[0]

    assert proof.ownership.raw_claim is not None
    assert proof.ownership.status == "failed"
    assert proof.ownership.failure == expected_failure
    assert proof.ownership.owner_statement_id is None


def test_extracted_visible_aux_number_resolves_across_intervening_statement(
    tmp_path: Path,
) -> None:
    (tmp_path / "paper.tex").write_text(
        r"""
\documentclass{article}
\newtheorem{thm}{Theorem}
\begin{document}
\begin{thm}\label{named}The named earlier theorem.\end{thm}
\begin{thm}\label{adjacent}The adjacent theorem.\end{thm}
\begin{proof}[Proof of Theorem 3]
This proof belongs to the named earlier theorem despite the intervening theorem.
\end{proof}
\end{document}
""",
        encoding="utf-8",
    )

    def compile_aux(_source_root: Path) -> AuxCompilationResult:
        return AuxCompilationResult(
            status="available",
            attempt_count=1,
            engine="fixture",
            label_to_display_number={"named": "3", "adjacent": "4"},
        )

    tex_result = extract_tex_directory(tmp_path, aux_compiler=compile_aux)
    proof = tex_result.proof_candidates[0]
    first, adjacent = tex_result.statements

    assert proof.ownership.owner_statement_id == first.tex_id
    assert proof.ownership.status == "resolved"
    assert proof.ownership.claim_kind == "visible"
    assert proof.ownership.method == "tex_visible"
    assert proof.ownership.claim_number == "3"

    markdown = f"{first.raw_tex}\n{adjacent.raw_tex}\n{proof.raw_tex}"
    adjacent_start = markdown.index(adjacent.raw_tex)
    result = reconcile_statements(
        [_llm(first.raw_tex, 0), _llm(adjacent.raw_tex, 1)],
        markdown_text=markdown,
        tex_result=tex_result,
        llm_spans={
            0: (0, len(first.raw_tex)),
            1: (adjacent_start, adjacent_start + len(adjacent.raw_tex)),
        },
    )

    assert result.proof_decisions[0].owner_tex_index == 0
    assert result.proof_decisions[0].decision == "attached"


def test_headingless_proof_without_proven_owner_is_dropped() -> None:
    first = _statement(0, "Every compact metric space is complete.")
    second = _statement(1, "Every finite metric space is compact.")
    proof_text = (
        "The assertion follows immediately from the definitions and finiteness."
    )
    markdown = f"# Theorem 1\n{first.raw_tex}\n# Theorem 2\n{second.raw_tex}\n# Proof\n{proof_text}"
    proof = _proof(1, proof_text, owner_id=None, status="unassociated")
    second_start = markdown.index(second.raw_tex)
    result = reconcile_statements(
        [_llm(first.raw_tex, 0), _llm(second.raw_tex, 1)],
        markdown_text=markdown,
        tex_result=_tex((first, second), (proof,)),
        llm_spans={
            0: (
                markdown.index(first.raw_tex),
                markdown.index(first.raw_tex) + len(first.raw_tex),
            ),
            1: (second_start, second_start + len(second.raw_tex)),
        },
    )
    assert result.proof_decisions[0].owner_tex_index is None
    assert result.proof_decisions[0].decision == "unmatched"
    assert result.statements[1]["proof"] is None


@pytest.mark.parametrize("recovery_enabled", [False, True])
def test_headingless_proof_stays_unmatched_across_recovery_toggle(
    recovery_enabled: bool,
) -> None:
    represented = _statement(0, "Every compact metric space is complete.")
    recoverable = _statement(1, "Every finite metric space has a discrete topology.")
    proof_text = (
        "The assertion follows from the completeness criterion and compactness."
    )
    markdown = (
        f"{represented.raw_tex}\n# Theorem 2\n{recoverable.raw_tex}"
        f"\n# Proof\n{proof_text}"
    )
    proof = _proof(1, proof_text, owner_id=None, status="unassociated")
    result = reconcile_statements(
        [_llm(represented.raw_tex, 0)],
        markdown_text=markdown,
        tex_result=_tex((represented, recoverable), (proof,)),
        llm_spans={0: (0, len(represented.raw_tex))},
        policy=ReconciliationPolicy(automatic_recovery_enabled=recovery_enabled),
    )
    assert result.proof_decisions[0].owner_tex_index is None
    assert result.proof_decisions[0].decision == "unmatched"


def test_proof_before_typed_owner_is_rejected() -> None:
    owner = _statement(0, "Every compact metric space is complete.", display_number="1")
    proof_text = "The conclusion follows from sequential compactness."
    proof = replace(
        _proof(0, proof_text, owner_id=owner.tex_id, title="Theorem 1"),
        source_order=-1,
        document_position=TexDocumentPosition(0, 0),
        ownership=ProofOwnershipResolution(
            status="resolved",
            claim_kind="visible",
            method="tex_visible",
            owner_statement_id=owner.tex_id,
            raw_claim="Theorem 1",
            claim_type="theorem",
            claim_number="1",
        ),
    )
    markdown = f"{owner.raw_tex}\n# Proof\n{proof_text}"
    result = reconcile_statements(
        [_llm(owner.raw_tex, 0)],
        markdown_text=markdown,
        tex_result=_tex((owner,), (proof,)),
        llm_spans={0: (0, len(owner.raw_tex))},
    )
    assert result.proof_decisions[0].decision == "ambiguous"
    assert result.proof_decisions[0].ownership.failure == "forward_owner"
    assert result.proof_decisions[0].owner_tex_index is None


def test_proof_span_containing_llm_only_statement_is_rejected() -> None:
    owner_text = "Every compact metric space is complete."
    embedded = "Every finite metric space is compact."
    proof_text = f"First observe that {embedded} This completes the requested argument."
    markdown = f"{owner_text}\n{proof_text}"
    embedded_start = markdown.index(embedded)
    proof = _proof(0, proof_text, owner_id="s0")
    result = reconcile_statements(
        [_llm(owner_text, 0), _llm(embedded, 1, statement_type="Lemma")],
        markdown_text=markdown,
        tex_result=_tex((_statement(0, owner_text),), (proof,)),
        llm_spans={
            0: (0, len(owner_text)),
            1: (embedded_start, embedded_start + len(embedded)),
        },
    )
    assert result.proof_decisions[0].decision == "statement_overlap"


@pytest.mark.parametrize("recovery_enabled", [False, True])
def test_proof_overlap_includes_safe_recovery_spans_in_both_modes(
    recovery_enabled: bool,
) -> None:
    owner = _statement(0, "Every compact metric space is complete.")
    recoverable = _statement(1, "Every finite metric space is compact.")
    proof_text = (
        f"First observe that {recoverable.raw_tex} "
        "This completes the requested argument."
    )
    proof = replace(
        _proof(2, proof_text, owner_id=owner.tex_id, title=r"Theorem \ref{thm:0}"),
        ownership=ProofOwnershipResolution(
            status="resolved",
            claim_kind="source_label",
            method="exact_source_label",
            owner_statement_id=owner.tex_id,
            raw_claim=r"\ref{thm:0}",
            claim_labels=(SourceLabelKey("thm:0"),),
        ),
    )
    markdown = f"{owner.raw_tex}\n# Proof\n{proof_text}"

    result = reconcile_statements(
        [_llm(owner.raw_tex, 0)],
        markdown_text=markdown,
        tex_result=_tex((owner, recoverable), (proof,)),
        llm_spans={0: (0, len(owner.raw_tex))},
        policy=ReconciliationPolicy(automatic_recovery_enabled=recovery_enabled),
    )

    assert result.statement_decisions[1].decision == "recovered"
    assert result.proof_decisions[0].owner_tex_index == 0
    assert result.proof_decisions[0].decision == "statement_overlap"


@pytest.mark.parametrize("recovery_enabled", [False, True])
def test_unrepresented_owner_still_runs_recovery_span_overlap_safety(
    recovery_enabled: bool,
) -> None:
    owner = _statement(0, "Every compact metric space is complete.")
    embedded = _statement(1, "Every finite metric space is compact.")
    proof_text = (
        f"First observe that {embedded.raw_tex} This completes the requested argument."
    )
    proof = replace(
        _proof(2, proof_text, owner_id=owner.tex_id, title=r"Theorem \ref{thm:0}"),
        ownership=ProofOwnershipResolution(
            status="resolved",
            claim_kind="source_label",
            method="exact_source_label",
            owner_statement_id=owner.tex_id,
            raw_claim=r"\ref{thm:0}",
            claim_labels=(SourceLabelKey("thm:0"),),
        ),
    )
    markdown = f"# Theorem 1\n{owner.raw_tex}\n# Proof\n{proof_text}"

    result = reconcile_statements(
        [],
        markdown_text=markdown,
        tex_result=_tex((owner, embedded), (proof,)),
        policy=ReconciliationPolicy(automatic_recovery_enabled=recovery_enabled),
    )

    assert all(
        decision.decision == "recovered" for decision in result.statement_decisions
    )
    assert result.proof_decisions[0].owner_tex_index == 0
    assert result.proof_decisions[0].decision == "statement_overlap"


def test_conflicting_existing_llm_proof_is_not_overwritten() -> None:
    owner_text = "Every compact metric space is complete."
    tex_proof = (
        "The conclusion follows from sequential compactness and the Cauchy criterion."
    )
    existing = "A different short argument was emitted by the language model."
    markdown = owner_text
    result = reconcile_statements(
        [_llm(owner_text, 0, proof=existing)],
        markdown_text=markdown,
        tex_result=_tex(
            (_statement(0, owner_text),), (_proof(0, tex_proof, owner_id="s0"),)
        ),
        llm_spans={0: (0, len(owner_text))},
    )
    assert result.proof_decisions[0].decision == "attachment_conflict"
    assert result.proof_decisions[0].location_method is None
    assert result.proof_decisions[0].markdown_start_offset is None
    assert result.statements[0]["proof"] == existing


def test_complete_existing_llm_proof_is_retained_without_duplication() -> None:
    owner_text = "Every compact metric space is complete."
    proof_text = (
        "The conclusion follows from sequential compactness and the Cauchy criterion."
    )
    markdown = owner_text

    result = reconcile_statements(
        [_llm(owner_text, 0, proof=proof_text)],
        markdown_text=markdown,
        tex_result=_tex(
            (_statement(0, owner_text),),
            (_proof(0, proof_text, owner_id="s0"),),
        ),
        llm_spans={0: (0, len(owner_text))},
    )

    assert result.proof_decisions[0].decision == "already_complete"
    assert result.proof_decisions[0].location_method is None
    assert result.proof_decisions[0].markdown_start_offset is None
    assert result.statements[0]["proof"] == proof_text


def test_existing_proof_compatibility_uses_the_proof_content_gate() -> None:
    owner_text = "Every compact metric space is complete."
    proof_text = (
        "The conclusion follows from sequential compactness and the Cauchy criterion."
    )

    result = reconcile_statements(
        [_llm(owner_text, 0, proof=proof_text)],
        markdown_text=owner_text,
        tex_result=_tex(
            (_statement(0, owner_text),),
            (_proof(0, proof_text, owner_id="s0"),),
        ),
        llm_spans={0: (0, len(owner_text))},
        policy=replace(
            ReconciliationPolicy(),
            proof_gate=ContentGateThresholds(100, 0.0, 0.0, 0.0),
        ),
    )

    assert result.proof_decisions[0].decision == "attachment_conflict"
    assert result.statements[0]["proof"] == proof_text


def test_only_one_tex_proof_is_accepted_per_final_owner() -> None:
    owner_text = "Every compact metric space is complete."
    first_proof = "The first complete argument follows from sequential compactness."
    second_proof = "A second independent argument follows from the Cauchy criterion."
    markdown = f"{owner_text}\n{first_proof}\n{second_proof}"

    result = reconcile_statements(
        [_llm(owner_text, 0)],
        markdown_text=markdown,
        tex_result=_tex(
            (_statement(0, owner_text),),
            (
                _proof(0, first_proof, owner_id="s0"),
                _proof(1, second_proof, owner_id="s0"),
            ),
        ),
        llm_spans={0: (0, len(owner_text))},
    )

    assert [decision.decision for decision in result.proof_decisions] == [
        "attached",
        "attachment_conflict",
    ]
    assert sum(decision.accepted for decision in result.proof_decisions) == 1
    assert result.statements[0]["proof"] == first_proof


def test_visible_claim_abstains_on_wrong_type_or_forward_owner() -> None:
    earlier = _statement(0, "An earlier lemma.", statement_type="lemma")
    later = _statement(1, "A later theorem.")
    proof = replace(
        _proof(0, "A proof body long enough to locate.", owner_id=None),
        ownership=ProofOwnershipResolution(
            status="failed",
            claim_kind="visible",
            failure="unresolved",
            raw_claim="Theorem 3",
            claim_type="theorem",
            claim_number="3",
        ),
    )
    markdown = f"{earlier.raw_tex}\n{proof.raw_tex}\n{later.raw_tex}"

    result = reconcile_statements(
        [
            _llm(
                earlier.raw_tex,
                0,
                statement_type="Lemma",
                author_label="3",
            ),
            _llm(later.raw_tex, 1, author_label="3"),
        ],
        markdown_text=markdown,
        tex_result=_tex((earlier, later), (proof,)),
        llm_spans={
            0: (0, len(earlier.raw_tex)),
            1: (
                markdown.index(later.raw_tex),
                markdown.index(later.raw_tex) + len(later.raw_tex),
            ),
        },
    )

    assert result.proof_decisions[0].decision == "ambiguous"
    assert result.proof_decisions[0].owner_tex_index is None
    assert result.proof_decisions[0].ownership.failure == "forward_owner"
    assert result.proof_decisions[0].ownership.claim_type == "theorem"
    assert result.proof_decisions[0].ownership.claim_number == "3"


def test_visible_claim_abstains_when_final_author_label_is_ambiguous() -> None:
    first = _statement(0, "The first represented theorem.")
    second = _statement(1, "The second represented theorem.")
    proof = replace(
        _proof(2, "A proof body long enough to locate.", owner_id=None),
        ownership=ProofOwnershipResolution(
            status="failed",
            claim_kind="visible",
            failure="unresolved",
            raw_claim="Theorem 3",
            claim_type="theorem",
            claim_number="3",
        ),
    )
    markdown = f"{first.raw_tex}\n{second.raw_tex}\n{proof.raw_tex}"
    second_start = markdown.index(second.raw_tex)

    result = reconcile_statements(
        [
            _llm(first.raw_tex, 0, author_label="3"),
            _llm(second.raw_tex, 1, author_label="3"),
        ],
        markdown_text=markdown,
        tex_result=_tex((first, second), (proof,)),
        llm_spans={
            0: (0, len(first.raw_tex)),
            1: (second_start, second_start + len(second.raw_tex)),
        },
    )

    assert result.proof_decisions[0].decision == "ambiguous"
    assert result.proof_decisions[0].ownership.failure == "ambiguous"
    assert "ambiguous" in (result.proof_decisions[0].reason or "")


def test_explicit_numbered_proof_crosses_intervening_statement() -> None:
    first = _statement(0, "Every compact metric space is complete.", display_number="1")
    second = _statement(1, "Every finite metric space is compact.", display_number="2")
    proof_text = "Sequential compactness supplies the required Cauchy subsequence."
    markdown = (
        f"# Theorem 1\n{first.raw_tex}\n# Theorem 2\n{second.raw_tex}"
        f"\n# Proof of Theorem 1\n{proof_text}"
    )
    proof = replace(
        _proof(2, proof_text, owner_id=first.tex_id, title="Theorem 1"),
        ownership=ProofOwnershipResolution(
            status="resolved",
            claim_kind="visible",
            method="tex_visible",
            owner_statement_id=first.tex_id,
            raw_claim="Theorem 1",
            claim_type="theorem",
            claim_number="1",
        ),
    )
    result = reconcile_statements(
        [_llm(first.raw_tex, 0), _llm(second.raw_tex, 1)],
        markdown_text=markdown,
        tex_result=_tex((first, second), (proof,)),
        llm_spans={
            0: (
                markdown.index(first.raw_tex),
                markdown.index(first.raw_tex) + len(first.raw_tex),
            ),
            1: (
                markdown.index(second.raw_tex),
                markdown.index(second.raw_tex) + len(second.raw_tex),
            ),
        },
    )
    assert result.proof_decisions[0].owner_tex_index == 0
    assert result.proof_decisions[0].decision == "attached"


def test_explicit_delayed_proof_reference_projects_from_decided_owner() -> None:
    first = _statement(0, "Every compact metric space is complete.", display_number="1")
    second = _statement(1, "Every finite metric space is compact.", display_number="2")
    proof_text = "By the second theorem, the required compactness implication follows."
    proof = replace(
        _proof(2, proof_text, owner_id=first.tex_id, title="Theorem 1"),
        proof_id="p0",
        ownership=ProofOwnershipResolution(
            status="resolved",
            claim_kind="visible",
            method="tex_visible",
            owner_statement_id=first.tex_id,
            raw_claim="Theorem 1",
            claim_type="theorem",
            claim_number="1",
        ),
    )
    mention = TexReferenceMention(
        mention_id="m0",
        owner_kind="proof",
        owner_id="p0",
        raw_tex=r"\ref{thm:1}",
        command="ref",
        labels=("thm:1",),
        span=_span(40),
        resolution_status="linked",
        target_ids=("t0",),
    )
    target = TexReferenceTarget(
        target_id="t0",
        target_kind="statement",
        statement_id=second.tex_id,
    )
    base_tex_result = _tex((first, second), (proof,))
    tex_result = replace(
        base_tex_result,
        reference_mentions=(mention,),
        reference_targets=(target,),
    )
    markdown = (
        f"# Theorem 1\n{first.raw_tex}\n# Theorem 2\n{second.raw_tex}"
        f"\n# Proof of Theorem 1\n{proof_text}"
    )
    second_start = markdown.index(second.raw_tex)
    reconciliation = reconcile_statements(
        [_llm(first.raw_tex, 0), _llm(second.raw_tex, 1)],
        markdown_text=markdown,
        tex_result=tex_result,
        llm_spans={
            0: (
                markdown.index(first.raw_tex),
                markdown.index(first.raw_tex) + len(first.raw_tex),
            ),
            1: (second_start, second_start + len(second.raw_tex)),
        },
    )
    projection = project_reconciled_tex_statement_reference_edges(
        reconciliation.statements,
        tex_result=tex_result,
        reconciliation=reconciliation,
    )
    decision = projection.decisions[0]
    assert reconciliation.proof_decisions[0].owner_tex_index == 0
    assert decision.source_tex_index == 0
    assert decision.target_tex_index == 1
    assert decision.decision == "projected"


def test_typed_explicit_label_avoids_prefix_collision() -> None:
    first = replace(
        _statement(0, "Every compact metric space is complete."),
        latex_label="thm:1",
    )
    second = replace(
        _statement(1, "Every finite metric space is compact."),
        latex_label="thm:10",
    )
    proof_text = "The first theorem follows from the sequential criterion."
    proof = replace(
        _proof(2, proof_text, owner_id=first.tex_id, title=r"Theorem \ref{thm:1}"),
        ownership=ProofOwnershipResolution(
            status="resolved",
            claim_kind="source_label",
            method="exact_source_label",
            owner_statement_id=first.tex_id,
            raw_claim=r"\ref{thm:1}",
            claim_labels=(SourceLabelKey("thm:1"),),
        ),
    )
    markdown = f"{first.raw_tex}\n{second.raw_tex}\n# Proof\n{proof_text}"
    second_start = markdown.index(second.raw_tex)
    result = reconcile_statements(
        [_llm(first.raw_tex, 0), _llm(second.raw_tex, 1)],
        markdown_text=markdown,
        tex_result=_tex((first, second), (proof,)),
        llm_spans={
            0: (0, len(first.raw_tex)),
            1: (second_start, second_start + len(second.raw_tex)),
        },
    )
    assert result.proof_decisions[0].owner_tex_id == first.tex_id
    assert result.proof_decisions[0].owner_tex_index == 0


def test_generic_proof_title_uses_structural_rule() -> None:
    owner = _statement(0, "Every compact metric space is complete.")
    proof_text = "The result follows from the sequential compactness criterion."
    proof = replace(
        _proof(0, proof_text, owner_id=owner.tex_id, title="Sketch"),
        ownership=ProofOwnershipResolution(
            status="resolved",
            claim_kind="structural",
            method="structural",
            owner_statement_id=owner.tex_id,
        ),
    )
    markdown = f"{owner.raw_tex}\n# Sketch\n{proof_text}"

    result = reconcile_statements(
        [_llm(owner.raw_tex, 0)],
        markdown_text=markdown,
        tex_result=_tex((owner,), (proof,)),
        llm_spans={0: (0, len(owner.raw_tex))},
    )

    assert result.proof_decisions[0].owner_tex_index == 0
    assert result.proof_decisions[0].decision == "attached"


def test_ambiguous_explicit_owner_abstains() -> None:
    first = _statement(0, "Every compact metric space is complete.")
    second = _statement(1, "Every finite metric space is compact.")
    proof = replace(
        _proof(2, "A proof body long enough to locate safely.", owner_id=None),
        ownership=ProofOwnershipResolution(
            status="failed",
            claim_kind="visible",
            failure="ambiguous",
            raw_claim="Theorem 1",
            claim_type="theorem",
            claim_number="1",
        ),
    )

    result = reconcile_statements(
        [_llm(first.raw_tex, 0), _llm(second.raw_tex, 1)],
        markdown_text=f"{first.raw_tex}\n{second.raw_tex}",
        tex_result=_tex((first, second), (proof,)),
        llm_spans={
            0: (0, len(first.raw_tex)),
            1: (
                len(first.raw_tex) + 1,
                len(first.raw_tex) + 1 + len(second.raw_tex),
            ),
        },
    )

    assert result.proof_decisions[0].decision == "ambiguous"
    assert "ambiguous" in (result.proof_decisions[0].reason or "")


def test_recovery_insertion_renumbers_and_maps_every_final_row() -> None:
    first = "Every compact metric space is complete."
    middle = "Every continuous function on a compact set is uniformly continuous."
    last = "Every finite metric space is compact."
    markdown = f"# Theorem 1\n{first}\n# Theorem 2\n{middle}\n# Theorem 3\n{last}"
    first_start = markdown.index(first)
    last_start = markdown.index(last)
    result = reconcile_statements(
        [
            _llm(
                first,
                0,
                references=[
                    {
                        "raw": "the later result",
                        "kind": "absolute",
                        "citation": None,
                        "target": "2",
                    }
                ],
            ),
            _llm(last, 1),
        ],
        markdown_text=markdown,
        tex_result=_tex(
            (
                _statement(0, first, display_number="1"),
                _statement(1, middle, display_number="2"),
                _statement(2, last, display_number="3"),
            )
        ),
        llm_spans={
            0: (first_start, first_start + len(first)),
            1: (last_start, last_start + len(last)),
        },
        policy=ReconciliationPolicy(automatic_recovery_enabled=True),
    )
    assert result.tex_to_final_index == ((0, 0), (1, 1), (2, 2))
    assert [row["system_number"] for row in result.statements] == ["1", "2", "3"]
    assert result.statements[0]["references"][0]["target_identity"] == {
        "namespace": "chunk_system_number",
        "source_part": "part.json",
        "source_statement_index": 0,
        "source_system_number": "2",
        "status": "resolved",
        "statement_index": 2,
    }
    resolved = resolve_references(
        result.statements,
        bbox_index=None,
        link_equation_bboxes=False,
        bbox_near_window=40,
        bbox_global_fallback=True,
        bbox_anchor_topk=3,
    )
    reference = resolved.statements[0]["references"][0]
    assert reference["resolved_index"] == 2
    assert reference["resolution_method"] == "exact_remapped_target"


def test_spanless_llm_rows_keep_order_and_block_uncertain_insertion() -> None:
    first = "The first extracted statement remains in its original position."
    second = "The second extracted statement remains after the first statement."
    recovery = "A missing theorem appears between those two extracted statements."
    result = reconcile_statements(
        [_llm(first, 0), _llm(second, 1)],
        markdown_text=f"{first}\n{recovery}\n{second}",
        tex_result=_tex((_statement(0, recovery),)),
        policy=ReconciliationPolicy(automatic_recovery_enabled=True),
    )
    assert [row["statement"] for row in result.statements] == [first, second]
    assert result.statement_decisions[0].decision == "unmatched"
    assert "unique insertion point" in (result.statement_decisions[0].reason or "")


def test_typed_llm_input_is_preserved_when_tex_is_missing() -> None:
    text = "Every compact metric space has a finite epsilon net."
    source = FlattenedStatement.from_payload(
        {
            "type": "Theorem",
            "author_label": "Author 1",
            "system_number": "1",
            "inferred": True,
            "statement": text,
            "proof": "A retained proof.",
            "equations": ["x = y"],
            "references": [
                {
                    "raw": "Lemma 1",
                    "kind": "absolute",
                    "citation": "L1",
                    "target": "1",
                }
            ],
            "index": 0,
            "part_file": "part-7.json",
            "part_statement_index": 3,
        }
    )

    result = reconcile_statements([source], markdown_text=text, tex_result=None)

    assert result.statements == (source.to_payload(),)


def test_nullable_source_system_number_is_finalized_without_tex() -> None:
    text = "Every compact metric space has a finite epsilon net."
    source = FlattenedStatement.from_payload(
        {
            "type": "Theorem",
            "author_label": None,
            "system_number": None,
            "inferred": False,
            "statement": text,
            "proof": None,
            "equations": [],
            "references": [],
            "index": 0,
            "part_file": "part.json",
            "part_statement_index": 0,
        }
    )

    assert source.system_number is None
    result = reconcile_statements([source], markdown_text=text, tex_result=None)
    assert result.statements[0]["system_number"] == "1"


def test_nullable_source_numbers_are_finalized_when_tex_recovery_inserts_a_row() -> (
    None
):
    first = "Every compact metric space is complete."
    middle = "Every continuous function on a compact set is uniformly continuous."
    last = "Every finite metric space is compact."
    markdown = f"# Theorem 1\n{first}\n# Theorem 2\n{middle}\n# Theorem 3\n{last}"

    def source(text: str, index: int) -> FlattenedStatement:
        return FlattenedStatement.from_payload(
            {
                "type": "Theorem",
                "author_label": None,
                "system_number": None,
                "inferred": False,
                "statement": text,
                "proof": None,
                "equations": [],
                "references": [],
                "index": index,
                "part_file": "part.json",
                "part_statement_index": index,
            }
        )

    result = reconcile_statements(
        [source(first, 0), source(last, 1)],
        markdown_text=markdown,
        tex_result=_tex(
            (
                _statement(0, first, display_number="1"),
                _statement(1, middle, display_number="2"),
                _statement(2, last, display_number="3"),
            )
        ),
        llm_spans={
            0: (markdown.index(first), markdown.index(first) + len(first)),
            1: (markdown.index(last), markdown.index(last) + len(last)),
        },
    )

    assert [item["system_number"] for item in result.statements] == ["1", "2", "3"]


def test_result_rejects_nullable_final_system_number() -> None:
    text = "Every compact metric space has a finite epsilon net."
    result = reconcile_statements([_llm(text, 0)], markdown_text=text, tex_result=None)
    malformed = dict(result.statements[0])
    malformed["system_number"] = None

    with pytest.raises(ValueError, match="inconsistent system numbers"):
        replace(result, statements=(malformed,))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "span",
    [
        (-1, 4),
        (4, 3),
        (3, 3),
        (0, 10_000),
        (False, 4),
        (0, True),
        [0, 4],
    ],
)
def test_reconciliation_rejects_invalid_span_transport(span: object) -> None:
    text = "Every compact metric space has a finite epsilon net."

    with pytest.raises(ValueError, match="invalid LLM statement span"):
        reconcile_statements(
            [_llm(text, 0)],
            markdown_text=text,
            tex_result=None,
            llm_spans={0: span},  # type: ignore[dict-item]
        )


def test_reconciliation_rejects_unknown_span_identity() -> None:
    text = "Every compact metric space has a finite epsilon net."

    with pytest.raises(ValueError, match="unknown indices"):
        reconcile_statements(
            [_llm(text, 0)],
            markdown_text=text,
            tex_result=None,
            llm_spans={1: (0, len(text))},
        )


def test_reconciliation_rejects_noncontiguous_llm_indices_at_admission() -> None:
    text = "Every compact metric space has a finite epsilon net."

    with pytest.raises(ValueError, match="contiguous and zero-based"):
        reconcile_statements(
            [_llm(text, 1)],
            markdown_text=text,
            tex_result=None,
        )


def test_invalid_result_mapping_is_rejected() -> None:
    text = "Every compact metric space has a finite epsilon net."
    result = reconcile_statements(
        [_llm(text, 0)],
        markdown_text=text,
        tex_result=_tex((_statement(0, text),)),
        llm_spans={0: (0, len(text))},
    )
    with pytest.raises(ValueError, match="disagrees"):
        replace(result, tex_to_final_index=())


@pytest.mark.parametrize("invalid_index", [True, 1.0])
def test_result_rejects_non_integer_mapping_indices(invalid_index: object) -> None:
    text = "Every compact metric space has a finite epsilon net."
    result = reconcile_statements(
        [_llm(text, 0)],
        markdown_text=text,
        tex_result=_tex((_statement(0, text),)),
        llm_spans={0: (0, len(text))},
    )

    with pytest.raises(ValueError, match="mapping indices"):
        replace(result, tex_to_final_index=((0, invalid_index),))


def test_policy_default_content_gates_preserve_current_thresholds() -> None:
    policy = ReconciliationPolicy()

    assert policy.duplicate_gate == ContentGateThresholds(8, 0.80, 0.70, 0.70)
    assert policy.statement_location_gate == ContentGateThresholds(1, 0.94, 0.90, 0.84)
    assert policy.proof_gate == ContentGateThresholds(1, 0.92, 0.88, 0.80)


def test_content_gate_accepts_only_scores_meeting_every_threshold() -> None:
    gate = ContentGateThresholds(8, 0.80, 0.70, 0.70)
    passing = ContentMatchScores(8, 0.80, 0.70, 0.70)

    assert gate.accepts(passing) is True
    assert gate.accepts(replace(passing, overlap_count=7)) is False
    assert gate.accepts(replace(passing, multiset_recall=0.79)) is False
    assert gate.accepts(replace(passing, multiset_precision=0.69)) is False
    assert gate.accepts(replace(passing, ordered_similarity=0.69)) is False


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("location_max_length_ratio", math.inf, "length ratios"),
        ("proof_min_length_ratio", -1.0, "length ratios"),
    ],
)
def test_policy_rejects_invalid_length_ratio_boundaries(
    field: str, value: float, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        ReconciliationPolicy(**{field: value})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("minimum", "maximum"),
    [
        ("location_min_length_ratio", "location_max_length_ratio"),
        ("proof_min_length_ratio", "proof_max_length_ratio"),
    ],
)
def test_policy_rejects_inverted_length_bounds(minimum: str, maximum: str) -> None:
    with pytest.raises(ValueError, match="cannot exceed"):
        ReconciliationPolicy(**{minimum: 2.0, maximum: 1.0})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("min_overlap", 0, "overlap"),
        ("min_overlap", -1, "overlap"),
        ("min_overlap", True, "overlap"),
        ("min_overlap", 2.5, "overlap"),
        ("min_recall", -0.01, "similarities"),
        ("min_precision", 1.01, "similarities"),
        ("min_order", math.nan, "similarities"),
        ("min_order", math.inf, "similarities"),
    ],
)
def test_content_gate_rejects_invalid_thresholds_once(
    field: str, value: object, message: str
) -> None:
    values: dict[str, object] = {
        "min_overlap": 1,
        "min_recall": 0.8,
        "min_precision": 0.7,
        "min_order": 0.6,
    }
    values[field] = value

    with pytest.raises(ValueError, match=message):
        ContentGateThresholds(**values)  # type: ignore[arg-type]


@pytest.mark.parametrize("sizes", [(), (2,), (4, True), (4, 3.5)])
def test_policy_rejects_invalid_edge_ngrams(sizes: tuple[object, ...]) -> None:
    with pytest.raises(ValueError, match="n-gram"):
        ReconciliationPolicy(edge_ngram_sizes=sizes)  # type: ignore[arg-type]


def test_result_rejects_statement_and_proof_owner_mutations() -> None:
    owner_text = "Every compact metric space is complete."
    proof_text = "The conclusion follows from sequential compactness."
    markdown = f"{owner_text}\n# Proof\n{proof_text}"
    result = reconcile_statements(
        [_llm(owner_text, 0)],
        markdown_text=markdown,
        tex_result=_tex(
            (_statement(0, owner_text),), (_proof(0, proof_text, owner_id="s0"),)
        ),
        llm_spans={0: (0, len(owner_text))},
    )
    with pytest.raises(ValueError, match="matched statement"):
        replace(
            result,
            statement_decisions=(
                replace(result.statement_decisions[0], llm_index=None),
            ),
        )
    with pytest.raises(ValueError, match="owner identity"):
        replace(
            result,
            proof_decisions=(
                replace(
                    result.proof_decisions[0],
                    ownership=replace(
                        result.proof_decisions[0].ownership,
                        owner_statement_id="wrong",
                    ),
                ),
            ),
        )
    with pytest.raises(ValueError, match="admitted owner"):
        replace(
            result,
            proof_decisions=(
                replace(result.proof_decisions[0], owner_final_index=None),
            ),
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
    enriched_decision = next(
        decision
        for decision in enriched_result.statement_decisions
        if enriched.statements[decision.tex_index].canonical_type == "theorem"
    )
    fallback_decision = next(
        decision
        for decision in fallback_result.statement_decisions
        if fallback.statements[decision.tex_index].canonical_type == "theorem"
    )

    assert enriched_decision.decision == "matched"
    assert enriched_decision.method == "exact"
    assert fallback_decision.method != "exact"
    assert enriched_decision.score == 1.0
    assert fallback_decision.score is None or fallback_decision.score < 1.0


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
    enriched_decision = next(
        decision
        for decision in enriched_result.statement_decisions
        if enriched.statements[decision.tex_index].canonical_type == "theorem"
    )
    fallback_decision = next(
        decision
        for decision in fallback_result.statement_decisions
        if fallback.statements[decision.tex_index].canonical_type == "theorem"
    )

    assert enriched_decision.method == "fuzzy"
    assert enriched_decision.score is not None
    assert enriched_decision.scores is not None
    assert enriched_decision.scores.multiset_precision > 0.92
    assert fallback_decision.method == "fuzzy"
    assert fallback_decision.score is not None
    assert enriched_decision.score > fallback_decision.score
    assert fallback_decision.decision == "matched"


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
    decision = reconciliation.statement_decisions[tex_result.statements.index(theorem)]

    assert target.latex_label == "primary"
    assert target.latex_label != mention.labels[0]
    assert target.display_number == "8.1"
    assert decision.method == "exact"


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
    theorem_decision = next(
        decision
        for decision in result.statement_decisions
        if tex_result.statements[decision.tex_index].canonical_type == "theorem"
    )

    assert theorem_decision.method != "exact"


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
    theorem_decision = reconciliation.statement_decisions[
        tex_result.statements.index(theorem)
    ]

    assert [mention.labels for mention in theorem_mentions] == [(key,) for key in keys]
    assert [
        target_by_id[mention.target_ids[0]].display_number
        for mention in theorem_mentions
    ] == list(numbers)
    assert theorem_decision.decision == "matched"
    assert theorem_decision.method == "exact"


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

    assert reconciliation.statement_decisions[theorem_index].method == "exact"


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
    enriched_theorem = next(
        decision
        for decision in enriched_result.statement_decisions
        if enriched.statements[decision.tex_index].canonical_type == "theorem"
    )
    fallback_theorem = next(
        decision
        for decision in fallback_result.statement_decisions
        if fallback.statements[decision.tex_index].canonical_type == "theorem"
    )

    assert enriched_theorem.decision == "recovered"
    assert enriched_theorem.scores is not None
    assert enriched_theorem.scores.multiset_recall == 1.0
    assert enriched_theorem.scores.ordered_similarity == 1.0
    assert fallback_theorem.decision != "recovered"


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
