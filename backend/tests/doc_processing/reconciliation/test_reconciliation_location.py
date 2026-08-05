from __future__ import annotations

from dataclasses import replace

import pytest

import doc_processing.reconciliation.reconciler as reconciler_module
import doc_processing.reconciliation.location as location_module
from doc_processing.matching.content import (
    ContentGateThresholds,
)
from doc_processing.reconciliation import (
    ReconciliationPolicy,
)
from doc_processing.reconciliation.location import (
    build_ocr_location_index,
    structured_location_candidates,
)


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
    candidates = structured_location_candidates(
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
    assert index.preceding_heading(proof_start).kind == "section"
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

    candidates = structured_location_candidates(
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
        ("# Proof of Theorem 4.2x", "section"),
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
    candidates = structured_location_candidates(
        markdown,
        start=0,
        end=len(markdown),
        kind=kind,  # type: ignore[arg-type]
        canonical_type=canonical_type,
        display_number=None,
        location_index=index,
    )

    if kind == "proof":
        assert candidates == []
    else:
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

    candidates = structured_location_candidates(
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

    candidates = structured_location_candidates(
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
def test_dotted_proof_owner_text_has_no_structured_candidate(
    heading: str,
    body: str,
) -> None:
    markdown = heading if body == "Work" else f"{heading}\n{body}"
    index = build_ocr_location_index(markdown)

    candidates = structured_location_candidates(
        markdown,
        start=0,
        end=len(markdown),
        kind="proof",
        canonical_type=None,
        display_number=None,
        location_index=index,
    )

    assert candidates == []
    assert all(item.kind != "proof" for item in index.headings)


def test_structured_heading_label_comparison_is_canonicalized() -> None:
    body = "Case-distinct labels still identify the same heading candidate."
    markdown = f"# Theorem a1\n{body}"
    index = build_ocr_location_index(markdown)

    candidates = structured_location_candidates(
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

    candidates = structured_location_candidates(
        markdown,
        start=0,
        end=len(markdown),
        kind=kind,  # type: ignore[arg-type]
        canonical_type=canonical_type,
        display_number=display_number,
        location_index=index,
    )

    if kind == "proof":
        assert candidates == []
    else:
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

    if kind == "proof":
        assert index.headings == ()
    else:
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

    assert location_index.token_range_for_raw_bounds(start, end) == (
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


def test_locator_returns_partial_internal_fragment_as_geometry_only() -> None:
    source = " ".join(f"token{index}" for index in range(60))
    fragment = " ".join(f"token{index}" for index in range(25, 33))

    decision = reconciler_module.locate_ocr_content(fragment, source)

    assert decision.accepted is None
    assert decision.evidence_grade == "partial"
    assert decision.geometry_candidate is decision.best
    assert decision.best is not None
    assert decision.best.candidate.method == "internal_tokens"
    assert (decision.best.candidate.start, decision.best.candidate.end) == (
        0,
        len(fragment),
    )


def test_duplicate_internal_fragments_remain_weak_geometry_evidence() -> None:
    source = " ".join(f"token{index}" for index in range(60))
    fragment = " ".join(f"token{index}" for index in range(25, 33))
    markdown = f"{fragment}\n\n{fragment}"

    decision = reconciler_module.locate_ocr_content(markdown, source)

    assert decision.accepted is None
    assert decision.evidence_grade == "weak"
    assert decision.geometry_candidate is None
    assert decision.best is not None
    assert decision.runner_up is not None
    assert decision.ambiguity_margin == 0


def test_tiny_internal_fragment_of_a_very_long_statement_remains_weak() -> None:
    source = " ".join(f"token{index}" for index in range(500))
    fragment = " ".join(f"token{index}" for index in range(250, 256))

    decision = reconciler_module.locate_ocr_content(fragment, source)

    assert decision.accepted is None
    assert decision.evidence_grade == "weak"
    assert decision.geometry_candidate is None


def test_overlapping_views_of_one_occurrence_do_not_create_false_ambiguity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = "alpha beta gamma delta epsilon zeta eta theta"
    markdown = f"{source} nearby"
    monkeypatch.setattr(
        location_module,
        "structured_location_candidates",
        lambda *args, **kwargs: [
            location_module.OcrLocationCandidate(0, len(markdown), "heading")
        ],
    )
    monkeypatch.setattr(
        location_module,
        "_edge_token_candidates",
        lambda *args, **kwargs: [],
    )
    monkeypatch.setattr(
        location_module,
        "_internal_fragment_candidates",
        lambda *args, **kwargs: [
            location_module.OcrLocationCandidate(0, len(source), "internal_tokens")
        ],
    )
    policy = replace(
        ReconciliationPolicy(),
        statement_location_gate=ContentGateThresholds(100, 0.0, 0.0, 0.0),
    )

    decision = location_module.locate_ocr_content(
        markdown,
        source,
        policy=policy,
    )

    assert decision.accepted is None
    assert decision.evidence_grade == "partial"
    assert decision.geometry_candidate is decision.best
    assert decision.runner_up is None


def test_complete_locator_acceptance_remains_strict_body_authority() -> None:
    body = "Every compact metric space is sequentially compact."

    decision = reconciler_module.locate_ocr_content(body, body)

    assert decision.accepted is not None
    assert decision.evidence_grade == "complete"
    assert decision.geometry_candidate is decision.accepted
