from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

from doc_processing.extraction.statement_location import (
    CanonicalStatementLocation,
    LocatedSpan,
)
from doc_processing.reconciliation import reconcile_statements
from doc_processing.reconciliation.reconciler import _reconcile_admitted_statements
from doc_processing.tex_source.contracts import (
    TexDisplayDiagnostic,
    TexStatementDisplayProjection,
)
from doc_processing.tex_source.extraction import extract_tex_directory
from tests.doc_processing.reconciliation.scenarios import (
    llm_statement,
    tex_result,
    tex_statement,
)


def test_no_tex_preserves_ordinary_llm_statement_identity_and_order() -> None:
    first = "First ordinary LLM statement has enough stable tokens for exact location."
    second = "Second ordinary LLM statement also has enough stable tokens for location."
    markdown = f"{first}\n\n{second}"

    result = reconcile_statements(
        [
            llm_statement(first, 0, statement_type="Lemma", author_label="A"),
            llm_statement(second, 1, statement_type="Remark", author_label="B"),
        ],
        markdown_text=markdown,
        llm_spans={
            0: (0, len(first)),
            1: (len(first) + 2, len(markdown)),
        },
    )

    assert [row["type"] for row in result.statements] == ["Lemma", "Remark"]
    assert [row["author_label"] for row in result.statements] == ["A", "B"]
    assert [row["system_number"] for row in result.statements] == ["1", "2"]
    assert [row.kind for row in result.fragment_decisions] == ["llm", "llm"]


@pytest.mark.parametrize("method", ["bounded_one_sided", "weak_interval"])
def test_unchanged_standalone_best_effort_location_preserves_evidence(
    method: str,
) -> None:
    body = "The standalone LLM statement retains its selected OCR evidence."
    location = LocatedSpan(
        source_span=(7, 7 + len(body)),
        document_span=(0, len(body)),
        location_method=method,  # type: ignore[arg-type]
        start_evidence="prefix_anchor",
        end_evidence="matched_interval",
        structural_bounds=(0, len(body)),
        tie_count=1,
        anomalies=("fixture_evidence",),
    )

    result = _reconcile_admitted_statements(
        [llm_statement(body, 0)],
        markdown_text=body,
        tex_result=None,
        llm_locations={0: location},
    )

    assert result.statement_locations == ((0, location),)
    assert result.statement_locations[0][1] is location
    assert result.fragment_decisions[0].kind == "llm"
    assert result.fragment_decisions[0].reason == "ordinary_llm"
    assert result.statement_text_origins == ("llm",)


def test_definition_observation_regression_replays_cached_extraction() -> None:
    fixture_root = (
        Path(__file__).parents[2]
        / "fixtures"
        / "reconciliation"
        / "definition_observation_regression"
    )
    case = json.loads((fixture_root / "case.json").read_text(encoding="utf-8"))
    markdown = case["markdown"]
    observation = case["llm_statement"]["statement"]
    extraction = extract_tex_directory(fixture_root / "source")
    observation_start = markdown.index(observation)

    result = reconcile_statements(
        [
            llm_statement(
                observation,
                0,
                statement_type=case["llm_statement"]["type"],
                author_label=case["llm_statement"]["author_label"],
            )
        ],
        markdown_text=markdown,
        tex_result=extraction,
        llm_spans={0: (observation_start, len(markdown))},
    )

    assert len(result.statements) == 1
    assert result.statements[0]["type"] == "Definition"
    assert result.statements[0]["author_label"] == "LLM-7"
    assert result.statements[0]["statement"] == markdown
    assert result.render_admission_decisions[0].author_number.state == "unknown"
    assert result.fragment_decisions[0].kind == "paired_containment"
    assert result.fragment_decisions[0].markdown_start_offset == 0
    assert result.fragment_decisions[0].markdown_end_offset == len(markdown)
    assert result.statement_identity_decisions[0].original_llm_type == "Observation"


def test_llm_contains_tex_emits_one_tex_owned_statement() -> None:
    prefix = "Context leading words outside the actual authored statement."
    tex_body = "The central morphism is injective for every compact source object."
    suffix = "Context trailing words outside the actual authored statement."
    markdown = f"{prefix} {tex_body} {suffix}"
    start = len(prefix) + 1
    statement = tex_statement(0, tex_body, statement_type="lemma")

    result = reconcile_statements(
        [llm_statement(markdown, 0, statement_type="Theorem", author_label="9")],
        markdown_text=markdown,
        tex_result=tex_result((statement,)),
        llm_spans={0: (0, len(markdown))},
    )

    assert len(result.statements) == 1
    assert result.statements[0]["type"] == "Lemma"
    assert result.statements[0]["statement"] == tex_body
    fragment = result.fragment_decisions[0]
    assert fragment.kind == "paired_containment"
    assert (fragment.markdown_start_offset, fragment.markdown_end_offset) == (
        start,
        start + len(tex_body),
    )


def test_partial_overlap_retains_baseline_instead_of_fabricating_a_hull() -> None:
    words = [
        "alphaone",
        "betatwo",
        "gammathree",
        "deltafour",
        "epsilonfive",
        "zetasix",
        "etaseven",
        "thetaeight",
        "iotanine",
        "kappaten",
        "lambdaeleven",
        "mutwelve",
    ]
    markdown = " ".join(words)
    tex_body = " ".join(words[:10])
    llm_body = " ".join(words[2:])
    llm_start = markdown.index(words[2])
    statement = tex_statement(0, tex_body, statement_type="proposition")

    result = reconcile_statements(
        [llm_statement(llm_body, 0, statement_type="Claim")],
        markdown_text=markdown,
        tex_result=tex_result((statement,)),
        llm_spans={0: (llm_start, len(markdown))},
    )

    assert len(result.statements) == 1
    assert result.statements[0]["type"] == "Proposition"
    assert result.statements[0]["statement"] == tex_body
    assert result.fragment_decisions[0].kind == "paired_overlap"
    assert (
        result.fragment_decisions[0].markdown_start_offset,
        result.fragment_decisions[0].markdown_end_offset,
    ) == (llm_start, len(markdown))


def test_tex_formatting_correction_retains_the_llm_source_range() -> None:
    ocr_text = "Lemma. The ideal sheaf o f X is coherent."
    tex_text = "Lemma. The ideal sheaf of X is coherent."

    result = reconcile_statements(
        [llm_statement(ocr_text, 0, statement_type="Lemma")],
        markdown_text=ocr_text,
        tex_result=tex_result((tex_statement(0, tex_text, statement_type="lemma"),)),
        llm_spans={0: (0, len(ocr_text))},
    )

    assert result.statements[0]["statement"] == tex_text
    fragment = result.fragment_decisions[0]
    assert (fragment.markdown_start_offset, fragment.markdown_end_offset) == (
        0,
        len(ocr_text),
    )
    assert fragment.reason == "retained_llm_location"


def test_tex_trailing_sentence_extends_a_unique_adjacent_llm_range() -> None:
    baseline = "Lemma. The ideal sheaf is coherent."
    trailing = " It is locally generated by finitely many sections."
    markdown = baseline + trailing

    result = reconcile_statements(
        [llm_statement(baseline, 0, statement_type="Lemma")],
        markdown_text=markdown,
        tex_result=tex_result((tex_statement(0, markdown, statement_type="lemma"),)),
        llm_spans={0: (0, len(baseline))},
    )

    fragment = result.fragment_decisions[0]
    assert result.statements[0]["statement"] == markdown
    assert (fragment.markdown_start_offset, fragment.markdown_end_offset) == (
        0,
        len(markdown),
    )
    assert fragment.reason == "tex_contains_llm"


def test_missing_tex_extension_keeps_the_baseline_range() -> None:
    baseline = "Lemma. The ideal sheaf is coherent."
    tex_text = baseline + " It has a trailing sentence absent from OCR."

    result = reconcile_statements(
        [llm_statement(baseline, 0, statement_type="Lemma")],
        markdown_text=baseline,
        tex_result=tex_result((tex_statement(0, tex_text, statement_type="lemma"),)),
        llm_spans={0: (0, len(baseline))},
    )

    fragment = result.fragment_decisions[0]
    assert result.statements[0]["statement"] == tex_text
    assert (fragment.markdown_start_offset, fragment.markdown_end_offset) == (
        0,
        len(baseline),
    )
    assert fragment.reason == "retained_llm_location"


def test_distant_duplicate_tex_extension_does_not_replace_the_local_baseline() -> None:
    baseline = "Lemma. Every coherent ideal sheaf has a locally finite presentation."
    trailing = " The quotient is coherent as well."
    markdown = f"{baseline}\n\nUnrelated intervening material.\n\n{baseline}{trailing}"

    result = reconcile_statements(
        [llm_statement(baseline, 0, statement_type="Lemma")],
        markdown_text=markdown,
        tex_result=tex_result(
            (tex_statement(0, baseline + trailing, statement_type="lemma"),)
        ),
        llm_spans={0: (0, len(baseline))},
    )

    fragment = result.fragment_decisions[0]
    assert (fragment.markdown_start_offset, fragment.markdown_end_offset) == (
        0,
        len(baseline),
    )
    assert fragment.reason == "retained_llm_location"


def test_unmatched_llm_middle_cut_keeps_most_tokens_then_earliest() -> None:
    left = "leftaaa leftbbb leftccc leftddd"
    reserved = "reservedalpha reservedbeta reservedgamma reserveddelta"
    right = "rightaa rightbb rightcc rightdd"
    markdown = f"{left} {reserved} {right}"
    statement = tex_statement(0, reserved, statement_type="theorem")

    result = reconcile_statements(
        [llm_statement(markdown, 0, statement_type="Remark", author_label="R")],
        markdown_text=markdown,
        tex_result=tex_result((statement,)),
        llm_spans={0: (0, len(markdown))},
    )

    assert len(result.statements) == 2
    [llm_final, tex_final] = result.statements
    assert llm_final["statement"] == left
    assert llm_final["type"] == "Remark"
    assert llm_final["author_label"] == "R"
    assert tex_final["statement"] == reserved
    assert [row.kind for row in result.fragment_decisions] == [
        "llm_truncated",
        "tex_standalone",
    ]
    truncated_location = dict(result.statement_locations)[0]
    assert isinstance(truncated_location, CanonicalStatementLocation)
    assert truncated_location.location.location_method == "exact_raw"
    assert result.statement_text_origins[0] == "ocr"
    assert result.fragment_decisions[0].reason == "largest_token_remainder"


def test_fully_reserved_unpaired_llm_location_is_omitted() -> None:
    reserved = (
        "The compact source object admits a unique coherent extension across every "
        "boundary component."
    )
    unrelated = (
        "An unrelated numerical sequence converges uniformly under a distinct "
        "hypothesis."
    )
    location = LocatedSpan(
        source_span=None,
        document_span=(0, len(reserved)),
        location_method="weak_interval",
        start_evidence="ordered_alignment",
        end_evidence="matched_interval",
    )

    result = _reconcile_admitted_statements(
        [llm_statement(unrelated, 0, statement_type="Remark")],
        markdown_text=reserved,
        tex_result=tex_result((tex_statement(0, reserved, statement_type="theorem"),)),
        llm_locations={0: location},
    )

    assert [statement["statement"] for statement in result.statements] == [reserved]
    assert [row.kind for row in result.fragment_decisions] == ["tex_standalone"]
    assert result.fragment_decisions[0].llm_index is None


def test_render_bad_tex_is_invisible_to_fragment_reservation() -> None:
    body = "The LLM statement remains intact when its corresponding TeX is inexact."
    statement = tex_statement(0, body, statement_type="definition")
    extraction = replace(
        tex_result((statement,)),
        statement_display_projections={
            statement.tex_id: TexStatementDisplayProjection(
                status="best_effort",
                markdown=body,
                diagnostics=(TexDisplayDiagnostic("unsupported_macro", "fixture"),),
            )
        },
    )

    result = reconcile_statements(
        [llm_statement(body, 0, statement_type="Observation", author_label="3")],
        markdown_text=body,
        tex_result=extraction,
        llm_spans={0: (0, len(body))},
    )

    assert len(result.statements) == 1
    assert result.statements[0]["statement"] == body
    assert result.statements[0]["type"] == "Observation"
    assert result.fragment_decisions[0].kind == "llm"
    assert result.tex_to_final_index == ()


def test_ocr_heading_disagreement_never_changes_tex_identity() -> None:
    body = (
        "This authored body has enough unique tokens to pair without heading evidence."
    )
    markdown = f"Lemma OCR-99. {body}"
    start = markdown.index(body)
    statement = tex_statement(0, body, statement_type="definition", display_number="4")

    result = reconcile_statements(
        [llm_statement(body, 0, statement_type="Observation", author_label="OCR-99")],
        markdown_text=markdown,
        tex_result=tex_result((statement,)),
        llm_spans={0: (start, len(markdown))},
    )

    assert result.statements[0]["type"] == "Definition"
    assert result.statements[0]["author_label"] == "4"
