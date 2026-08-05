from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from doc_processing.reconciliation import reconcile_statements
from doc_processing.reconciliation.contracts import ReconciliationResult
from doc_processing.research_pipeline.s06_analysis.evaluate_statement_label_counterfactual import (
    COUNTERFACTUAL_SCHEMA_VERSION,
    _label_relation,
    _mapping_classifications,
    _statement_recoveries,
    aggregate_counterfactual,
    compare_reviewed_proof_policy_decisions,
    evaluate_current_proof_policy_controls,
    evaluate_paper_counterfactual,
    load_reviewed_proof_policy_decisions,
    reviewed_proof_policy_comparison,
)
from doc_processing.tex_source import (
    AuxCompilationResult,
    AuxLabelMappingEvidence,
    extract_tex_directory,
)
from tests.doc_processing.reconciliation.scenarios import (
    llm_statement,
)


def _extract(tmp_path: Path, tex: str, labels: dict[str, str]):
    (tmp_path / "paper.tex").write_text(tex, encoding="utf-8")
    evidence = {
        label: AuxLabelMappingEvidence(
            source_label=label,
            display_number=number,
            origin="fresh_success",
            aux_file="paper.aux",
            compile_target="paper.tex",
            engine="pdflatex",
            attempt_ordinal=1,
            internally_consistent=True,
        )
        for label, number in labels.items()
    }
    return extract_tex_directory(
        tmp_path,
        aux_compiler=lambda _root: AuxCompilationResult(
            status="available",
            attempt_count=1,
            engine="pdflatex",
            label_to_display_number=labels,
            label_mapping_evidence=evidence,
        ),
    )


def test_qualified_policy_corrects_reviewed_theorem_48_identity(
    tmp_path: Path,
) -> None:
    body = "Every admissible extension has a unique minimal representative."
    source = _extract(
        tmp_path,
        rf"\begin{{theorem}}\label{{reviewed:48}}{body}\end{{theorem}}",
        {"reviewed:48": "48"},
    )
    llm_rows = (llm_statement(body, 0, statement_type="Theorem", author_label="46"),)
    markdown = f"Theorem 48. {body}"
    start = markdown.index(body)
    kwargs = {
        "markdown_text": markdown,
        "tex_result": source,
        "llm_spans": {0: (start, start + len(body))},
    }
    current = reconcile_statements(llm_rows, **kwargs)
    baseline = reconcile_statements(llm_rows, **kwargs)

    paper = evaluate_paper_counterfactual(
        paper_id="2012.40081-reviewed-control",
        tex_result=source,
        llm_rows=llm_rows,
        baseline_reconciliation=baseline,
        counterfactual_reconciliation=current,
    )

    assert current.statements[0]["author_label"] == "48"
    assert current.statement_identity_decisions[0].original_llm_author_label == "46"
    policy = paper["authority_policy"]["qualified_production"]
    assert policy["aux_identity"] == {
        "qualified": 1,
        "rejected": 0,
        "by_reason": {"authoritative": 1},
        "by_cohort": {"clean_unique": 1},
    }
    assert policy["statements"]["canonical_label_corrections"] == 1
    assert policy["final_union"]["duplicate_final_mapping_count"] == 0
    assert policy["final_union"]["mapped_tex_statement_count"] == 1
    assert paper["counts"]["strict_veto_rejections"] == 0
    assert paper["counts"]["qualified_policy_rejections"] == 0
    assert paper["counts"]["qualified_links_admitted"] == 0
    assert paper["counts"]["strict_veto_rejections_recovered"] == 0
    assert paper["counterfactual"]["admitted_links"] == 0
    serialized = json.dumps(paper, sort_keys=True)
    assert body not in serialized


def test_unsafe_duplicate_and_non_primary_aux_rows_are_separate_cohorts(
    tmp_path: Path,
) -> None:
    bodies = (
        "Every compact alpha object has the first stable property.",
        "Every compact beta object has the second stable property.",
        "Every compact gamma object has the third stable property.",
        "Every compact delta object has the fourth stable property.",
        "Every compact epsilon object has the fifth stable property.",
    )
    source = _extract(
        tmp_path,
        rf"\begin{{theorem}}\label{{shared:statement}}{bodies[0]}\end{{theorem}}"
        rf"\begin{{theorem}}\label{{shared:statement}}{bodies[1]}\end{{theorem}}"
        rf"\begin{{theorem}}\begin{{equation}}\label{{nested:equation}}x=1"
        rf"\end{{equation}}{bodies[2]}\end{{theorem}}"
        rf"\begin{{theorem}}\label{{shared:figure-statement}}{bodies[3]}"
        rf"\end{{theorem}}\begin{{figure}}\label{{shared:figure-statement}}"
        rf"\end{{figure}}"
        rf"\begin{{theorem}}\label{{ambiguous:one}}\label{{ambiguous:two}}"
        rf"{bodies[4]}\end{{theorem}}",
        {
            "shared:statement": "1",
            "nested:equation": "3",
            "shared:figure-statement": "4",
            "ambiguous:one": "5",
            "ambiguous:two": "5",
        },
    )
    llm_rows = [
        llm_statement(
            body, index, statement_type="Theorem", author_label=str(index + 1)
        )
        for index, body in enumerate(bodies)
    ]
    markdown = "\n\n".join(bodies)
    spans = {
        index: (markdown.index(body), markdown.index(body) + len(body))
        for index, body in enumerate(bodies)
    }
    result = reconcile_statements(
        tuple(llm_rows), markdown_text=markdown, tex_result=source, llm_spans=spans
    )

    paper = evaluate_paper_counterfactual(
        paper_id="unsafe-authority-controls",
        tex_result=source,
        llm_rows=tuple(llm_rows),
        baseline_reconciliation=result,
        counterfactual_reconciliation=result,
    )

    aux = paper["authority_policy"]["qualified_production"]["aux_identity"]
    assert aux["qualified"] == 0
    assert aux["rejected"] == 5
    assert aux["by_cohort"] == {
        "ambiguous_aux_identity": 1,
        "cross_object_label_collision": 1,
        "duplicate_label": 2,
        "non_primary_nested_label": 1,
    }
    assert paper["authority_policy"]["qualified_production"]["statements"][
        "outcomes"
    ] == {"ambiguous": 1, "rejected": 1, "retained": 3}


def test_ocr_number_contradiction_abstains_from_identity_correction(
    tmp_path: Path,
) -> None:
    body = "Every admissible object has a uniquely determined compact closure."
    source = _extract(
        tmp_path,
        rf"\begin{{theorem}}\label{{reviewed:48}}{body}\end{{theorem}}",
        {"reviewed:48": "48"},
    )
    rows = (llm_statement(body, 0, statement_type="Lemma", author_label="46"),)
    markdown = f"Lemma 46. {body}"
    start = markdown.index(body)
    result = reconcile_statements(
        rows,
        markdown_text=markdown,
        tex_result=source,
        llm_spans={0: (start, start + len(body))},
    )

    paper = evaluate_paper_counterfactual(
        paper_id="ocr-contradiction-control",
        tex_result=source,
        llm_rows=rows,
        baseline_reconciliation=result,
        counterfactual_reconciliation=result,
    )

    identity = result.statement_identity_decisions[0]
    assert identity.reason == "ocr_contradiction"
    assert identity.action == "unchanged"
    statements = paper["authority_policy"]["qualified_production"]["statements"]
    assert statements["outcomes"] == {"ambiguous": 1}
    assert statements["canonical_type_corrections"] == 0
    assert statements["canonical_label_corrections"] == 0


def test_aggregate_reports_label_coverage_and_shadow_limitations() -> None:
    paper = {
        "schema_version": COUNTERFACTUAL_SCHEMA_VERSION,
        "paper_id": "paper-a",
        "aux_status": "available",
        "aux_mapping_count": 3,
        "counts": {
            "tex_rows": 6,
            "baseline_definitive_links": 4,
            "qualified_definitive_links": 4,
            "label_relation:equal": 2,
            "label_relation:unequal": 1,
            "label_relation:unavailable": 1,
            "qualified_policy_rejections": 1,
            "qualified_policy_rejections_exact": 0,
            "qualified_policy_rejections_fuzzy": 1,
            "retained_equal_label_type_mismatches": 1,
        },
        "baseline": {
            "mapping_classifications": {
                "definitive_link": 4,
                "ordinary_statement_recovery": 1,
                "reference_alias": 1,
            },
            "body_repair_actions": {"keep": 2, "replace": 2},
            "statement_recoveries": 1,
            "final_statement_count": 5,
        },
        "counterfactual": {
            "mapping_classifications": {
                "definitive_link": 3,
                "ordinary_statement_recovery": 2,
                "reference_alias": 1,
            },
            "body_repair_actions": {"keep": 2, "replace": 1},
            "statement_recoveries": 2,
            "final_statement_count": 5,
        },
        "authority_policy": {
            "previous_strict_veto": {},
            "qualified_production": {},
            "deltas": {},
        },
        "policy_examples": [],
        "rejection_examples": [
            {
                "paper_id": "paper-a",
                "tex_index": 3,
                "tex_id": "tex-3",
            }
        ],
    }
    skipped = {
        "status": "skipped",
        "paper_id": "paper-b",
        "reason_type": "ValueError",
        "reason": "fixture failure",
    }

    report = aggregate_counterfactual(
        ({"status": "evaluated", "paper": paper}, skipped),
        compile_aux=True,
        requested_paper_count=2,
    )

    assert report["schema_version"] == COUNTERFACTUAL_SCHEMA_VERSION
    assert report["scope"]["evaluated_paper_count"] == 1
    assert report["scope"]["skipped_paper_count"] == 1
    assert report["scope"]["papers_with_aux_mappings"] == 1
    assert report["policy"]["historical_proof_heading_implementation_replayed"] is False
    assert report["policy"]["reviewed_historical_proof_decisions_compared"] is True
    assert (
        report["scope"]["coverage_limitations"][
            "historical_proof_heading_implementation_unavailable"
        ]
        is True
    )
    assert report["reviewed_proof_policy"]["case_count"] == 4
    assert report["coverage"]["selected_link_label_coverage"] == 0.75
    assert report["coverage"]["retained_equal_label_type_mismatches"] == 1
    assert report["counterfactual"]["deltas"] == {
        "mapping_classifications": {
            "definitive_link": -1,
            "ordinary_statement_recovery": 1,
            "reference_alias": 0,
        },
        "body_repair_actions": {"keep": 0, "replace": -1},
        "statement_recoveries": 1,
        "mapped_tex_statements": 0,
        "unmapped_tex_statements": 0,
        "final_statements": 0,
    }
    assert report["baseline"]["mapping_classifications"]["reference_alias"] == 1
    assert report["counterfactual"]["statement_recoveries"] == 2
    assert report["policy"]["production_changed"] is True
    assert report["policy"]["reassignment_performed"] is True
    assert report["policy"]["statement_recovery_replayed"] is True

    compact = aggregate_counterfactual(
        ({"status": "evaluated", "paper": paper}, skipped),
        compile_aux=True,
        requested_paper_count=2,
        include_details=False,
    )
    assert compact["coverage"] == report["coverage"]
    assert compact["policy_examples"] == []
    assert compact["rejection_examples"] == []
    assert compact["reviewed_proof_policy"]["examples"] == []
    assert (
        compact["reviewed_proof_policy"]["current_outcomes"]
        == report["reviewed_proof_policy"]["current_outcomes"]
    )
    assert compact["papers"] == []
    assert "reason" not in compact["skipped"][0]

    all_skipped = aggregate_counterfactual(
        (skipped,),
        compile_aux=True,
        requested_paper_count=1,
    )
    assert all_skipped["policy"]["production_changed"] is False
    assert all_skipped["policy"]["reassignment_performed"] is False
    assert all_skipped["policy"]["statement_recovery_replayed"] is False


def test_counterfactual_does_not_treat_malformed_aux_output_as_a_label() -> None:
    assert _label_relation("0.1{section}.1", "0.1") == "noncanonical"
    assert _label_relation("7.8", "7.7") == "unequal"
    assert _label_relation("A", "a") == "equal"


def test_reviewed_proof_policy_controls_report_removed_heading_authority() -> None:
    reviewed = load_reviewed_proof_policy_decisions()
    current = evaluate_current_proof_policy_controls(reviewed)
    assert current == {
        "numbered-heading-no-tex": "abstained",
        "bare-heading-no-tex": "abstained",
        "contradictory-heading-existing-proof": "retained",
        "no-tex-unowned-proof": "abstained",
    }

    report = reviewed_proof_policy_comparison()

    assert report["case_count"] == 4
    assert report["changed_count"] == 4
    assert report["no_tex_recall_loss_count"] == 3
    assert report["controls"] == {
        "bare": 1,
        "contradictory": 1,
        "no_tex": 1,
        "numbered": 1,
    }
    assert report["historical_outcomes"] == {"attached": 3, "rejected": 1}
    assert report["current_outcomes"] == {"abstained": 3, "retained": 1}
    compact = compare_reviewed_proof_policy_decisions(
        reviewed,
        current,
        include_details=False,
    )
    assert compact["examples"] == []
    assert compact["current_outcomes"] == report["current_outcomes"]
    serialized = json.dumps(report, sort_keys=True)
    assert "statement" not in serialized.lower().replace("statement_identity", "")
    assert "raw_tex" not in serialized


@pytest.mark.parametrize(
    "defect",
    (
        "missing_case",
        "duplicate_case_id",
        "wrong_control",
        "non_boolean_tex_available",
        "body_field",
        "non_scalar_label",
        "noncanonical_type",
        "extra_root_key",
    ),
)
def test_reviewed_proof_policy_reader_rejects_non_bounded_fixtures(
    defect: str,
) -> None:
    reviewed = deepcopy(load_reviewed_proof_policy_decisions())
    cases = cast(list[dict[str, object]], reviewed["cases"])
    if defect == "missing_case":
        cases.pop()
    elif defect == "duplicate_case_id":
        cases[-1] = deepcopy(cases[0])
    elif defect == "wrong_control":
        cases[0]["control"] = "bare"
    elif defect == "non_boolean_tex_available":
        cases[0]["tex_available"] = 0
    elif defect == "body_field":
        identity = cast(dict[str, object], cases[0]["statement_identity"])
        identity["raw_tex"] = r"\begin{theorem}hidden body\end{theorem}"
    elif defect == "non_scalar_label":
        identity = cast(dict[str, object], cases[0]["statement_identity"])
        identity["label"] = ["3"]
    elif defect == "noncanonical_type":
        identity = cast(dict[str, object], cases[0]["statement_identity"])
        identity["type"] = "Theorem"
    else:
        reviewed["notes"] = "not part of the bounded schema"

    with pytest.raises(ValueError):
        evaluate_current_proof_policy_controls(reviewed)


def test_aggregate_requires_current_v2_counter_names_and_policy_sections() -> None:
    def paper(paper_id: str, counts: dict[str, int]) -> dict[str, object]:
        return {
            "schema_version": COUNTERFACTUAL_SCHEMA_VERSION,
            "paper_id": paper_id,
            "aux_status": "available",
            "aux_mapping_count": 0,
            "counts": {"tex_rows": 0, **counts},
            "baseline": {
                "mapping_classifications": {},
                "body_repair_actions": {},
                "statement_recoveries": 0,
                "final_statement_count": 0,
            },
            "counterfactual": {
                "mapping_classifications": {},
                "body_repair_actions": {},
                "statement_recoveries": 0,
                "final_statement_count": 0,
            },
            "authority_policy": {
                "previous_strict_veto": {},
                "qualified_production": {},
                "deltas": {},
            },
            "policy_examples": [],
            "rejection_examples": [],
        }

    first = paper(
        "first",
        {
            "baseline_definitive_links": 2,
            "qualified_definitive_links": 2,
            "qualified_policy_rejections": 1,
            "qualified_policy_rejections_exact": 1,
            "qualified_policy_rejections_fuzzy": 0,
        },
    )
    second = paper(
        "second",
        {
            "baseline_definitive_links": 3,
            "qualified_definitive_links": 4,
            "qualified_policy_rejections": 0,
            "qualified_policy_rejections_exact": 0,
            "qualified_policy_rejections_fuzzy": 0,
        },
    )
    current_counterfactual = cast(dict[str, object], second["counterfactual"])
    current_counterfactual["admitted_links"] = 1
    current_counterfactual["strict_veto_rejections_recovered"] = 1

    report = aggregate_counterfactual(
        (
            {"status": "evaluated", "paper": first},
            {"status": "evaluated", "paper": second},
        ),
        compile_aux=False,
        requested_paper_count=2,
    )

    assert report["coverage"]["baseline_definitive_links"] == 5
    assert report["coverage"]["qualified_definitive_links"] == 6
    assert report["counterfactual"]["rejected_links"] == 1
    assert report["counterfactual"]["rejected_exact_links"] == 1
    assert report["policy"]["production_changed"] is True
    assert report["policy"]["reassignment_performed"] is True

    old_counter_names = paper(
        "old-counters",
        {
            "definitive_links": 2,
            "counterfactual_rejections": 1,
            "counterfactual_rejections_exact": 1,
        },
    )
    with pytest.raises(ValueError, match="baseline_definitive_links"):
        aggregate_counterfactual(
            ({"status": "evaluated", "paper": old_counter_names},),
            compile_aux=False,
            requested_paper_count=1,
        )


def test_aggregate_rejects_v1_paper_schema_explicitly() -> None:
    paper = {
        "schema_version": "statement-authority-counterfactual-v1",
        "counts": {},
    }

    with pytest.raises(ValueError, match="current v2 shape"):
        aggregate_counterfactual(
            ({"status": "evaluated", "paper": paper},),
            compile_aux=False,
            requested_paper_count=1,
        )


@pytest.mark.parametrize(
    ("authority_policy", "error"),
    [
        pytest.param(None, "authority_policy must be an object", id="missing-policy"),
        pytest.param([], "authority_policy must be an object", id="non-object-policy"),
        pytest.param(
            {"qualified_production": {}, "deltas": {}},
            "authority_policy.previous_strict_veto",
            id="missing-previous",
        ),
        pytest.param(
            {
                "previous_strict_veto": [],
                "qualified_production": {},
                "deltas": {},
            },
            "authority_policy.previous_strict_veto",
            id="non-object-previous",
        ),
        pytest.param(
            {"previous_strict_veto": {}, "deltas": {}},
            "authority_policy.qualified_production",
            id="missing-qualified",
        ),
        pytest.param(
            {
                "previous_strict_veto": {},
                "qualified_production": [],
                "deltas": {},
            },
            "authority_policy.qualified_production",
            id="non-object-qualified",
        ),
        pytest.param(
            {"previous_strict_veto": {}, "qualified_production": {}},
            "authority_policy.deltas",
            id="missing-deltas",
        ),
        pytest.param(
            {
                "previous_strict_veto": {},
                "qualified_production": {},
                "deltas": [],
            },
            "authority_policy.deltas",
            id="non-object-deltas",
        ),
    ],
)
def test_aggregate_requires_current_v2_authority_policy_sections(
    authority_policy: object,
    error: str,
) -> None:
    paper = {
        "schema_version": COUNTERFACTUAL_SCHEMA_VERSION,
        "authority_policy": authority_policy,
    }

    with pytest.raises(ValueError, match=error):
        aggregate_counterfactual(
            ({"status": "evaluated", "paper": paper},),
            compile_aux=False,
            requested_paper_count=1,
        )


def test_mapping_classification_separates_aliases_from_real_recoveries() -> None:
    result = cast(
        ReconciliationResult,
        SimpleNamespace(
            tex_to_final_index=((0, 0), (1, 1), (2, 2)),
            reference_recovery_decisions=(
                SimpleNamespace(target_tex_index=0, action="aliased"),
                SimpleNamespace(target_tex_index=2, action="admitted"),
            ),
            merged_row_recovery_decisions=(),
            link_decisions=(
                SimpleNamespace(
                    tex_id="tex-alias",
                    outcome="linked",
                    link_method="reference_recovery",
                ),
                SimpleNamespace(
                    tex_id="tex-ordinary",
                    outcome="unlinked",
                    link_method="definitive_alignment",
                ),
                SimpleNamespace(
                    tex_id="tex-admitted",
                    outcome="linked",
                    link_method="reference_recovery",
                ),
            ),
        ),
    )

    classifications = _mapping_classifications(result)

    assert classifications == {
        "reference_alias": 1,
        "ordinary_statement_recovery": 1,
        "reference_admitted": 1,
    }
    assert _statement_recoveries(classifications) == 2
