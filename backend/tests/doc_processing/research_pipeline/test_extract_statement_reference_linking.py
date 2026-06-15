from pathlib import Path
import tempfile
from unittest.mock import patch

import pytest

from doc_processing.latex_utils.references.policy import ReferencePolicy
from doc_processing.research_pipeline.s02_tex_extract.latex_parser import (
    reference_linking,
)
from doc_processing.research_pipeline.s02_tex_extract.latex_parser.equation_candidates import (
    extract_equation_candidates,
)
from doc_processing.research_pipeline.s02_tex_extract.latex_parser.label_index import (
    build_global_label_index,
)
from doc_processing.research_pipeline.s02_tex_extract.latex_parser.non_math_labels import (
    collect_non_math_label_objects,
    collect_non_math_label_scopes,
)
from doc_processing.research_pipeline.s02_tex_extract.latex_parser.reference_linking import (
    link_references,
)
from doc_processing.research_pipeline.s02_tex_extract.latex_parser.statement_extraction import (
    parse_statements,
)
from doc_processing.research_pipeline.s02_tex_extract.latex_utils.references.bibliography import (
    extract_bibliography_registry,
)
from doc_processing.research_pipeline.s02_tex_extract.latex_utils.references.mentions import (
    extract_references_from_text,
)
from doc_processing.research_pipeline.s02_tex_extract.latex_utils.statements.aliases import (
    normalize_latex_structure_aliases,
)
from doc_processing.research_pipeline.s02_tex_extract.reference_linking.contracts import (
    ReferenceResolutionResult,
)


def _blocked_spans(statements: list[dict]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for stmt in statements:
        span = stmt.get("_statement_span")
        if isinstance(span, tuple):
            spans.append((int(span[0]), int(span[1])))
        proof_span = stmt.get("_proof_span")
        if isinstance(proof_span, tuple):
            spans.append((int(proof_span[0]), int(proof_span[1])))
    return spans


def _link(
    tex: str,
    *,
    aux_compile_available: bool = True,
    aux_label_to_number: dict[str, str] | None = None,
    aux_bib_key_to_marker: dict[str, str] | None = None,
    bibliography_registry: dict[str, dict[str, str]] | None = None,
    reference_policy: ReferencePolicy | None = None,
    non_math_label_scopes: dict[str, str] | None = None,
    non_math_label_objects: dict[str, list[dict]] | None = None,
) -> tuple[list[dict], list[dict]]:
    path = Path("paper.tex")
    normalized = normalize_latex_structure_aliases(tex)
    statements = parse_statements(tex, path, normalized_content=normalized)
    for idx, stmt in enumerate(statements):
        stmt["index"] = idx
    effective_aux_label_to_number = aux_label_to_number or {}
    equation_candidates = extract_equation_candidates(
        normalized,
        source_file=path.name,
        source_file_rel=path.name,
        blocked_spans=_blocked_spans(statements),
        aux_label_to_number=effective_aux_label_to_number,
    )
    global_label_index = build_global_label_index({path.name: normalized})
    ref_objects = link_references(
        statements,
        equation_candidates=equation_candidates,
        bibliography_registry=bibliography_registry
        or {
            "smith24": {
                "bib_key": "smith24",
                "citation_marker": "12",
                "entry_text": "Smith, 2024.",
                "source_file": "paper.tex",
            }
        },
        non_math_label_scopes=non_math_label_scopes or {},
        non_math_label_objects=non_math_label_objects or {},
        aux_label_to_number=effective_aux_label_to_number,
        aux_bib_key_to_marker=aux_bib_key_to_marker or {"smith24": "12"},
        aux_compile_available=aux_compile_available,
        reference_policy=reference_policy or ReferencePolicy(),
        global_label_index=global_label_index,
    )
    return statements, ref_objects


def test_link_references_calls_resolver_without_source_statement_index() -> None:
    calls = []

    def fake_resolve_reference_mention(mention, targets, *, policy=None):
        calls.append((mention, targets, policy))
        return ReferenceResolutionResult(
            mention=mention,
            status="unlinked",
            reason="not_found",
            candidate_count=0,
        )

    statements = [
        {
            "index": 3,
            "type": "remark",
            "statement": r"See \ref{missing}.",
            "proof": None,
        }
    ]

    with patch.object(
        reference_linking,
        "resolve_reference_mention",
        fake_resolve_reference_mention,
    ):
        ref_objects = reference_linking.link_references(
            statements,
            equation_candidates=[],
            bibliography_registry={},
            non_math_label_scopes={},
            non_math_label_objects={},
            aux_label_to_number={},
            aux_bib_key_to_marker={},
            aux_compile_available=True,
            reference_policy=ReferencePolicy(),
            global_label_index={},
        )

    assert len(calls) == 1
    assert ref_objects == []
    assert statements[0]["references"][0]["resolution_status"] == "unlinked"


def test_link_references_rejects_malformed_internal_reference_payload() -> None:
    statements = [
        {
            "index": 3,
            "type": "remark",
            "statement": r"See \ref{missing}.",
            "proof": None,
        }
    ]

    with patch.object(
        reference_linking,
        "extract_references_from_text",
        return_value=[{"kind": "absolute"}],
    ):
        with pytest.raises(
            ValueError,
            match=(
                "internal reference payload for statement index 3 "
                "is missing parseable raw text"
            ),
        ):
            reference_linking.link_references(
                statements,
                equation_candidates=[],
                bibliography_registry={},
                non_math_label_scopes={},
                non_math_label_objects={},
                aux_label_to_number={},
                aux_bib_key_to_marker={},
                aux_compile_available=True,
                reference_policy=ReferencePolicy(),
                global_label_index={},
            )


def test_equation_number_in_statement_prefers_statement_link() -> None:
    tex = (
        "\\begin{theorem}\\label{thm:one}Assume:\n"
        "\\begin{equation}\\tag{7.1}x=y\\end{equation}\n"
        "\\end{theorem}\n"
        "\\begin{remark}By (7.1), done.\\end{remark}\n"
    )
    statements, ref_objects = _link(tex)
    remark_refs = statements[1]["references"]

    assert len(remark_refs) == 1
    assert remark_refs[0]["target_collection"] == "statements"
    assert remark_refs[0]["target_index"] == 0
    assert not remark_refs[0]["orphaned"]
    assert ref_objects == []


def test_standalone_equation_creates_ref_object_with_clipped_context() -> None:
    tex = (
        "\\begin{theorem}\\label{thm:one}A.\\end{theorem}\n"
        "\\begin{equation}\\label{eq:out}\\tag{2.4} x=y\\end{equation}\n"
        "\\begin{remark}By \\\\eqref{eq:out}.\\end{remark}\n"
    )
    statements, ref_objects = _link(tex)
    remark_refs = statements[1]["references"]

    assert remark_refs[0]["target_collection"] == "ref_objects"
    assert remark_refs[0]["target_index"] == 0
    assert ref_objects[0]["object_type"] == "equation"
    assert ref_objects[0]["display_number"] == "2.4"
    assert ref_objects[0]["line_context"]["prev"] == ""


@pytest.mark.parametrize(
    ("tex", "expected_display_numbers"),
    [
        pytest.param(
            (
                "\\newcommand{\\fakeeq}{\\begin{equation}\\tag{9.9}x=y\\end{equation}}\n"
                "\\begin{equation}\\tag{1.1}a=b\\end{equation}\n"
            ),
            ["1.1"],
            id="equation-environment-inside-definition",
        ),
        pytest.param(
            (
                "\\newcommand{\\be}{\\begin{equation}}\n"
                "\\newcommand{\\ee}{\\end{equation}}\n"
                "\\newcommand{\\fakeeq}{\\be\\tag{9.9}x=y\\ee}\n"
                "\\be\\tag{1.1}a=b\\ee\n"
            ),
            ["1.1"],
            id="equation-aliases-inside-definitions",
        ),
    ],
)
def test_equation_candidates_ignore_equation_definitions(
    tex: str, expected_display_numbers: list[str]
) -> None:
    path = Path("paper.tex")
    normalized = normalize_latex_structure_aliases(tex)
    candidates = extract_equation_candidates(
        normalized,
        source_file=path.name,
        source_file_rel=path.name,
        blocked_spans=[],
        aux_label_to_number={},
    )

    assert len(candidates) == 1
    assert candidates[0]["display_numbers"] == expected_display_numbers


def test_equation_aliases_create_equation_candidates() -> None:
    tex = (
        "\\newcommand{\\be}{\\begin{equation}}\n"
        "\\newcommand{\\ee}{\\end{equation}}\n"
        "\\be\\label{eq:alias}\\tag{3.2}x=y\\ee\n"
    )
    path = Path("paper.tex")
    normalized = normalize_latex_structure_aliases(tex)
    candidates = extract_equation_candidates(
        normalized,
        source_file=path.name,
        source_file_rel=path.name,
        blocked_spans=[],
        aux_label_to_number={},
    )

    assert len(candidates) == 1
    assert candidates[0]["latex_labels"] == ["eq:alias"]
    assert candidates[0]["display_numbers"] == ["3.2"]


def test_eqref_to_equation_inside_statement_links_to_statement() -> None:
    tex = (
        "\\begin{theorem}\\label{thm:one}Statement "
        "\\begin{equation}\\label{eq:in_stmt}x=y\\end{equation}"
        "\\end{theorem}\n"
        "\\begin{remark}By \\\\eqref{eq:in_stmt}.\\end{remark}\n"
    )
    statements, ref_objects = _link(tex)
    ref = statements[1]["references"][0]

    assert ref["target_collection"] == "statements"
    assert ref["target_index"] == 0
    assert ref_objects == []


def test_alignat_equation_reference_is_discoverable() -> None:
    tex = (
        "\\begin{alignat}{2}\\label{eq:alignat}x&=y\\end{alignat}\n"
        "\\begin{remark}See \\\\eqref{eq:alignat}.\\end{remark}\n"
    )
    statements, ref_objects = _link(tex)
    ref = statements[0]["references"][0]

    assert ref["target_collection"] == "ref_objects"
    assert ref["target_index"] == 0
    assert ref_objects[0]["object_type"] == "equation"
    assert ref_objects[0]["latex_label"] == "eq:alignat"


@pytest.mark.parametrize(
    "assert_legacy_fields",
    [
        pytest.param(True, id="legacy-orphan-fields"),
        pytest.param(False, id="resolution-status-only"),
    ],
)
def test_ambiguous_equation_reference_remains_unlinked(
    assert_legacy_fields: bool,
) -> None:
    tex = (
        "\\begin{equation}\\tag{2.4}x=y\\end{equation}\n"
        "\\begin{equation}\\tag{2.4}y=z\\end{equation}\n"
        "\\begin{remark}As in (2.4).\\end{remark}\n"
    )
    statements, _ = _link(tex)
    ref = statements[0]["references"][0]

    assert ref["orphan_reason"] == "ambiguous"
    if assert_legacy_fields:
        assert ref["orphaned"]
        assert ref["candidate_count"] == 2
        assert ref["target_collection"] is None
        assert ref["target_index"] is None
    else:
        assert ref["resolution_status"] == "unlinked"


def test_citation_semantic_links_to_bibliography_ref_object() -> None:
    tex = "\\begin{remark}By \\\\cite{smith24}.\\end{remark}\n"
    statements, ref_objects = _link(tex)
    ref = statements[0]["references"][0]

    assert ref["kind"] == "semantic"
    assert "citation_items" not in ref
    assert "_citation_item" not in ref
    assert ref["target_collection"] == "ref_objects"
    assert ref["target_index"] == 0
    assert ref_objects[0]["object_type"] == "bibliography"
    assert ref_objects[0]["bib_key"] == "smith24"


@pytest.mark.parametrize(
    ("tex", "bibliography_registry", "expected_refs"),
    [
        pytest.param(
            "\\begin{remark}By Theorem 2.1 [smith24].\\end{remark}\n",
            None,
            [
                {
                    "bib_key": "smith24",
                    "citation_statement_number": "2.1",
                    "citation_locator": "2.1",
                    "citation_statement_type": "theorem",
                    "target_index": 0,
                }
            ],
            id="numeric-single-key",
        ),
        pytest.param(
            "\\begin{remark}By [Smith, Theorem 2.1].\\end{remark}\n",
            {
                "Smith": {
                    "bib_key": "Smith",
                    "citation_marker": "S",
                    "entry_text": "Smith.",
                    "source_file": "paper.tex",
                }
            },
            [
                {
                    "bib_key": "Smith",
                    "citation_statement_number": "2.1",
                    "citation_locator": "2.1",
                    "citation_statement_type": "theorem",
                    "target_index": 0,
                }
            ],
            id="alphabetic-single-key",
        ),
        pytest.param(
            "\\begin{remark}By [AB16, CD17, Theorem 2.1].\\end{remark}\n",
            {
                "AB16": {
                    "bib_key": "AB16",
                    "citation_marker": "1",
                    "entry_text": "AB.",
                    "source_file": "paper.tex",
                },
                "CD17": {
                    "bib_key": "CD17",
                    "citation_marker": "2",
                    "entry_text": "CD.",
                    "source_file": "paper.tex",
                },
            },
            [
                {
                    "bib_key": "AB16",
                    "citation_statement_number": "2.1",
                    "citation_locator": "2.1",
                    "citation_statement_type": "theorem",
                    "target_index": 0,
                },
                {
                    "bib_key": "CD17",
                    "citation_statement_number": "2.1",
                    "citation_locator": "2.1",
                    "citation_statement_type": "theorem",
                    "target_index": 1,
                },
            ],
            id="numeric-multi-key",
        ),
        pytest.param(
            "\\begin{remark}By [Smith, Jones, Theorem 2.1].\\end{remark}\n",
            {
                "Smith": {
                    "bib_key": "Smith",
                    "citation_marker": "S",
                    "entry_text": "Smith.",
                    "source_file": "paper.tex",
                },
                "Jones": {
                    "bib_key": "Jones",
                    "citation_marker": "J",
                    "entry_text": "Jones.",
                    "source_file": "paper.tex",
                },
            },
            [
                {
                    "bib_key": "Smith",
                    "citation_statement_number": "2.1",
                    "citation_locator": "2.1",
                    "citation_statement_type": "theorem",
                    "target_index": 0,
                },
                {
                    "bib_key": "Jones",
                    "citation_statement_number": "2.1",
                    "citation_locator": "2.1",
                    "citation_statement_type": "theorem",
                    "target_index": 1,
                },
            ],
            id="alphabetic-multi-key",
        ),
    ],
)
def test_citation_locator_links_bibliography_keys_without_duplicate_absolute_orphans(
    tex: str,
    bibliography_registry: dict[str, dict[str, str]] | None,
    expected_refs: list[dict[str, str | int]],
) -> None:
    statements, ref_objects = _link(
        tex,
        bibliography_registry=bibliography_registry,
        aux_bib_key_to_marker={} if bibliography_registry is not None else None,
    )
    refs = statements[0]["references"]
    expected_bib_keys = [str(expected_ref["bib_key"]) for expected_ref in expected_refs]

    assert len(refs) == len(expected_refs)
    assert [
        {
            "kind": ref["kind"],
            "citation_statement_number": ref["citation_statement_number"],
            "citation_locator": ref["citation_locator"],
            "citation_statement_type": ref["citation_statement_type"],
            "target_collection": ref["target_collection"],
            "target_index": ref["target_index"],
        }
        for ref in refs
    ] == [
        {
            "kind": "semantic",
            "citation_statement_number": expected_ref["citation_statement_number"],
            "citation_locator": expected_ref["citation_locator"],
            "citation_statement_type": expected_ref["citation_statement_type"],
            "target_collection": "ref_objects",
            "target_index": expected_ref["target_index"],
        }
        for expected_ref in expected_refs
    ]
    assert not any(ref["orphaned"] for ref in refs)
    assert all("citation_items" not in ref for ref in refs)
    assert all("_citation_item" not in ref for ref in refs)
    assert [ref_object["object_type"] for ref_object in ref_objects] == [
        "bibliography"
    ] * len(expected_bib_keys)
    assert [ref_object["bib_key"] for ref_object in ref_objects] == expected_bib_keys


def test_citation_semantic_case_insensitive_lookup_links() -> None:
    tex = "\\begin{remark}By \\\\cite{Smith24}.\\end{remark}\n"
    statements, ref_objects = _link(tex)
    ref = statements[0]["references"][0]

    assert ref["target_collection"] == "ref_objects"
    assert ref["target_index"] == 0
    assert ref_objects[0]["bib_key"] == "smith24"


def test_citation_semantic_links_using_biblatex_bbl_entry_registry() -> None:
    tex = "\\begin{remark}By \\\\cite{stacks-project}.\\end{remark}\n"
    with tempfile.TemporaryDirectory() as tmpdir:
        source_dir = Path(tmpdir)
        (source_dir / "main.bbl").write_text(
            r"\\entry{fixture-biblatex-entry}{misc}{}{}", encoding="utf-8"
        )
        registry = extract_bibliography_registry(
            source_dir,
            tex_contents={"main.tex": ""},
            aux_bib_key_to_marker={},
        )
    statements, ref_objects = _link(
        tex, bibliography_registry=registry, aux_bib_key_to_marker={}
    )
    ref = statements[0]["references"][0]

    assert ref["target_collection"] == "ref_objects"
    assert ref["target_index"] == 0
    assert ref_objects[0]["object_type"] == "bibliography"
    assert ref_objects[0]["bib_key"] == "fixture-biblatex-entry"
    assert ref_objects[0]["provenance"] == "source_registry"


def test_citation_semantic_links_to_aux_bibliography_object_when_registry_missing() -> (
    None
):
    tex = "\\begin{remark}By \\\\cite{stacks-project}.\\end{remark}\n"
    statements, ref_objects = _link(
        tex,
        bibliography_registry={},
        aux_bib_key_to_marker={"fixture-biblatex-entry": "77"},
    )
    ref = statements[0]["references"][0]

    assert ref["target_collection"] == "ref_objects"
    assert ref["target_index"] == 0
    assert ref_objects[0]["object_type"] == "bibliography"
    assert ref_objects[0]["bib_key"] == "fixture-biblatex-entry"
    assert ref_objects[0]["source_file"] == "_aux"
    assert ref_objects[0]["source_file_rel"] == "_aux"
    assert ref_objects[0]["provenance"] == "aux_bibcite"


def test_eqref_command_links_to_aux_equation_object_when_missing_in_source() -> None:
    tex = "\\begin{remark}By \\\\eqref{eq:aux}.\\end{remark}\n"
    statements, ref_objects = _link(tex, aux_label_to_number={"eq:aux": "3.14"})
    ref = statements[0]["references"][0]

    assert ref["target_collection"] == "ref_objects"
    assert ref["target_index"] == 0
    assert ref_objects[0]["object_type"] == "equation"
    assert ref_objects[0]["latex_label"] == "eq:aux"
    assert ref_objects[0]["display_number"] == "3.14"
    assert ref_objects[0]["source_file"] == "_aux"
    assert ref_objects[0]["source_file_rel"] == "_aux"
    assert ref_objects[0]["provenance"] == "aux_label"


def test_ref_command_does_not_link_to_aux_equation_object() -> None:
    tex = "\\begin{remark}By \\\\ref{eq:aux}.\\end{remark}\n"
    statements, _ = _link(tex, aux_label_to_number={"eq:aux": "3.14"})
    ref = statements[0]["references"][0]

    assert ref["target_collection"] is None
    assert ref["target_index"] is None
    assert ref["resolution_status"] == "unlinked"
    assert ref["orphan_reason"] == "not_found"


def test_unresolved_label_marks_compile_unavailable_when_aux_missing() -> None:
    tex = "\\begin{remark}By \\\\ref{missing-label}.\\end{remark}\n"
    statements, _ = _link(tex, aux_compile_available=False)
    ref = statements[0]["references"][0]

    assert ref["orphaned"]
    assert ref["orphan_reason"] == "compile_unavailable"
    assert ref["candidate_count"] == 0
    assert ref["resolution_status"] == "unlinked"
    assert ref["ref_scope"] == "math"


def test_gold_profile_disables_generic_bracket_citations() -> None:
    text = "Intervals like [a,b], [0,T], [-1,0], [T] should not become citations."
    refs = extract_references_from_text(
        text, reference_policy=ReferencePolicy(profile="gold")
    )
    semantic = [ref for ref in refs if ref["kind"] == "semantic"]

    assert semantic == []


def test_legacy_profile_keeps_generic_bracket_citations() -> None:
    text = "See [12] and [smith24]."
    refs = extract_references_from_text(
        text,
        reference_policy=ReferencePolicy(
            profile="legacy",
            enable_bracket_citations=True,
            textual_absolute_mode="legacy",
        ),
    )
    semantic_raw = sorted(ref["raw"] for ref in refs if ref["kind"] == "semantic")

    assert semantic_raw == ["[12]", "[smith24]"]


def test_cite_command_still_parsed_in_gold_profile() -> None:
    text = r"By \cite{smith24}."
    refs = extract_references_from_text(
        text, reference_policy=ReferencePolicy(profile="gold")
    )
    semantic_refs = [ref for ref in refs if ref["kind"] == "semantic"]

    assert semantic_refs == [
        {
            "raw": r"\cite{smith24}",
            "kind": "semantic",
            "citation": "[smith24]",
            "target": None,
            "_citation_item": "smith24",
        }
    ]


@pytest.mark.parametrize(
    ("text", "expected_absolute_raw"),
    [
        pytest.param(
            r"\cite[Theorem 3.1]{foo} and Theorem 4.2.",
            ["Theorem 4.2"],
            id="mask-cite-optional-argument",
        ),
        pytest.param(
            "By Theorem 1], we conclude.",
            [],
            id="reject-low-confidence-label",
        ),
        pytest.param(
            r"See \ref{defn:3-parameter-labelings}.",
            [r"\ref{defn:3-parameter-labelings}"],
            id="preserve-hyphenated-ref-arg",
        ),
        pytest.param(
            "By Theorem 12 we conclude.",
            ["Theorem 12"],
            id="accept-integer-label",
        ),
        pytest.param(
            "Under Assumptions 1-3 we conclude.",
            ["Assumptions 1-3"],
            id="grouped-assumption-range",
        ),
        pytest.param(
            "Assumptions 1.1-1.4 and Theorems 2.1 and 2.2 are in force.",
            ["Assumptions 1.1-1.4", "Theorems 2.1 and 2.2"],
            id="grouped-decimal-range",
        ),
        pytest.param(
            "By Algorithm 1 we conclude.",
            ["Algorithm 1"],
            id="algorithm-surface-reference",
        ),
    ],
)
def test_guarded_textual_mode_absolute_reference_extraction(
    text: str, expected_absolute_raw: list[str]
) -> None:
    refs = extract_references_from_text(
        text, reference_policy=ReferencePolicy(profile="gold")
    )
    absolute_raw = [ref["raw"] for ref in refs if ref["kind"] == "absolute"]

    assert absolute_raw == expected_absolute_raw


def test_equation_surface_extractor_supports_system_and_appendix_labels() -> None:
    refs = extract_references_from_text(
        "System (2.1) follows from (A.1) and (B.6).",
        reference_policy=ReferencePolicy(profile="gold"),
    )
    equation_refs = [ref for ref in refs if ref.get("_equation_labels")]

    assert len(equation_refs) == 2
    assert equation_refs[0]["raw"] == "System (2.1)"
    assert equation_refs[0]["_equation_labels"] == ["2.1"]
    assert equation_refs[1]["_equation_labels"] == ["A.1", "B.6"]


def test_textual_reference_falls_back_to_typed_label_suffix() -> None:
    tex = (
        "\\begin{theorem}\\label{thm:1}Main theorem.\\end{theorem}\n"
        "\\begin{remark}By Theorem 1 we conclude.\\end{remark}\n"
    )
    statements, _ = _link(tex)
    ref = statements[1]["references"][0]

    assert ref["target_collection"] == "statements"
    assert ref["target_index"] == 0


def test_typed_label_suffix_ambiguity_remains_unlinked() -> None:
    tex = (
        "\\begin{theorem}\\label{thm:1}A.\\end{theorem}\n"
        "\\begin{theorem}\\label{thm-1}B.\\end{theorem}\n"
        "\\begin{remark}By Theorem 1 we conclude.\\end{remark}\n"
    )
    statements, _ = _link(tex)
    ref = statements[2]["references"][0]

    assert ref["resolution_status"] == "unlinked"
    assert ref["orphan_reason"] == "ambiguous"
    assert ref["candidate_count"] == 2


def test_global_label_index_fallback_links_command_ref() -> None:
    tex = (
        "\\begin{mystery}\\label{m:1}Hidden label.\\end{mystery}\n"
        "\\begin{remark}See \\\\ref{m:1}.\\end{remark}\n"
    )
    statements, ref_objects = _link(tex)
    ref = statements[0]["references"][0]

    assert ref["target_collection"] == "ref_objects"
    assert ref["target_index"] == 0
    assert ref_objects[0]["object_type"] == "label"


def test_textual_reference_emits_confidence_tier() -> None:
    tex = "\\begin{remark}By Theorem 1] we conclude.\\end{remark}\n"
    policy = ReferencePolicy(profile="legacy", textual_absolute_mode="legacy")
    statements, _ = _link(tex, reference_policy=policy)
    ref = statements[0]["references"][0]

    assert ref["confidence_tier"] == "low"
    assert ref["resolution_status"] == "unlinked"


def test_low_confidence_textual_unlinked_can_be_suppressed() -> None:
    tex = "\\begin{remark}By Theorem 1] we conclude.\\end{remark}\n"
    policy = ReferencePolicy(
        profile="legacy",
        textual_absolute_mode="legacy",
        suppress_low_confidence_textual_unlinked=True,
    )
    statements, _ = _link(tex, reference_policy=policy)

    assert statements[0]["references"] == []


def test_non_math_command_ref_marked_out_of_scope() -> None:
    tex = "\\begin{remark}See \\\\ref{fig:main}.\\end{remark}\n"
    statements, _ = _link(tex, non_math_label_scopes={"fig:main": "figure"})
    ref = statements[0]["references"][0]

    assert ref["resolution_status"] == "out_of_scope"
    assert ref["ref_scope"] == "non_math"
    assert ref["out_of_scope_reason"] == "figure"
    assert ref["orphan_reason"] == "out_of_scope"


def test_non_math_command_ref_links_when_scope_all() -> None:
    tex = "\\begin{remark}See \\\\ref{fig:main}.\\end{remark}\n"
    objects = {
        "fig:main": [
            {
                "object_type": "figure",
                "latex_label": "fig:main",
                "source_file": "paper.tex",
                "line_number": 12,
                "line_context": {"prev": "", "line": "line", "next": ""},
                "content_excerpt": "figure context",
            }
        ]
    }
    statements, ref_objects = _link(
        tex,
        reference_policy=ReferencePolicy(reference_scope="all"),
        non_math_label_scopes={"fig:main": "figure"},
        non_math_label_objects=objects,
    )
    ref = statements[0]["references"][0]

    assert ref["target_collection"] == "ref_objects"
    assert ref["target_index"] == 0
    assert ref["ref_scope"] == "non_math"
    assert ref_objects[0]["object_type"] == "figure"


def test_collect_non_math_label_objects_extracts_context() -> None:
    tex = "\\begin{figure}\\caption{A}\\label{fig:main}\\end{figure}"
    objects = collect_non_math_label_objects({"paper.tex": tex})

    assert "fig:main" in objects
    assert objects["fig:main"][0]["object_type"] == "figure"


def test_collect_non_math_labels_ignore_commented_labels() -> None:
    tex = "% \\label{fig:ghost}\n\\label{thm:real}"
    scopes = collect_non_math_label_scopes({"paper.tex": tex})
    objects = collect_non_math_label_objects({"paper.tex": tex})

    assert "fig:ghost" not in scopes
    assert "fig:ghost" not in objects


def test_non_math_prefix_boundary_does_not_match_partial_word() -> None:
    tex = "\\label{fight:main}"
    scopes = collect_non_math_label_scopes({"paper.tex": tex})

    assert "fight:main" not in scopes


def test_equation_number_uses_aux_reverse_mapping_to_label_index() -> None:
    tex = (
        "\\begin{subequations}\\label{eq:sys}\n"
        "\\begin{align}x=y\\end{align}\n"
        "\\end{subequations}\n"
        "\\begin{remark}See (3.1).\\end{remark}\n"
    )
    statements, ref_objects = _link(tex, aux_label_to_number={"eq:sys": "3.1"})
    ref = statements[0]["references"][0]

    assert ref["target_collection"] == "ref_objects"
    assert ref["target_index"] == 0
    assert ref_objects[0]["object_type"] == "label"
    assert ref_objects[0]["latex_label"] == "eq:sys"
