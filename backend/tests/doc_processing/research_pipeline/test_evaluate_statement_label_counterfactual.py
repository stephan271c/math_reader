from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from typing import cast

import pytest

from doc_processing.reconciliation import reconcile_statements
from doc_processing.research_pipeline.s06_analysis.evaluate_statement_label_counterfactual import (
    CURRENT_EVALUATION_SCHEMA_VERSION,
    _label_relation,
    _mapping_classifications,
    _statement_recoveries,
    aggregate_current_evaluation,
    compare_reviewed_proof_policy_decisions,
    evaluate_corpus,
    evaluate_current_proof_policy_controls,
    evaluate_current_paper,
    load_reviewed_proof_policy_decisions,
    reviewed_proof_policy_comparison,
)
from doc_processing.tex_source import (
    AuxCompilationResult,
    AuxLabelMappingEvidence,
    extract_tex_directory,
)
from doc_processing.tex_source.contracts import (
    TexExtractionResult,
    TexReferenceMention,
    TexReferenceTarget,
    TexStatement,
    TexStatementDisplayProjection,
)
from tests.doc_processing.reconciliation.scenarios import (
    llm_statement,
    source_span,
    tex_result,
    tex_statement,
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


def _tex_result_with_statement_reference(
    source: TexStatement,
    target: TexStatement,
) -> TexExtractionResult:
    reference_target = TexReferenceTarget(
        target_id="target-recovery",
        target_kind="statement",
        latex_label=target.latex_label,
        display_number=target.display_number,
        statement_id=target.tex_id,
    )
    mention = TexReferenceMention(
        mention_id="mention-recovery",
        owner_kind="statement",
        owner_id=source.tex_id,
        raw_tex=r"\ref{thm:1}",
        command="ref",
        labels=("thm:1",),
        span=source_span(40),
        resolution_status="linked",
        target_ids=(reference_target.target_id,),
    )
    return replace(
        tex_result((source, target)),
        reference_mentions=(mention,),
        reference_targets=(reference_target,),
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

    paper = evaluate_current_paper(
        paper_id="2012.40081-reviewed-control",
        tex_result=source,
        llm_rows=llm_rows,
        current_reconciliation=current,
    )

    assert current.statements[0]["author_label"] == "48"
    assert current.statement_identity_decisions[0].original_llm_author_label == "46"
    policy = paper["authority_policy"]["current_production"]
    assert policy["aux_identity"] == {
        "qualified": 1,
        "rejected": 0,
        "by_reason": {"authoritative": 1},
        "by_cohort": {"clean_unique": 1},
    }
    assert policy["statements"]["canonical_label_corrections"] == 1
    assert policy["final_union"]["duplicate_final_mapping_count"] == 0
    assert policy["final_union"]["mapped_tex_statement_count"] == 1
    assert policy["final_union"]["tex_to_final_mapping_sha256"] == (
        "b0d317a3ada5818326ed8cf9a2c369a0833045f2d94f5144cd19ddd7bf978738"
    )
    assert paper["counts"]["current_policy_rejections"] == 0
    assert paper["current"]["rejected_links"] == 0
    assert "baseline" not in paper
    assert "counterfactual" not in paper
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

    paper = evaluate_current_paper(
        paper_id="unsafe-authority-controls",
        tex_result=source,
        llm_rows=tuple(llm_rows),
        current_reconciliation=result,
    )

    aux = paper["authority_policy"]["current_production"]["aux_identity"]
    assert aux["qualified"] == 0
    assert aux["rejected"] == 5
    assert aux["by_cohort"] == {
        "ambiguous_aux_identity": 1,
        "cross_object_label_collision": 1,
        "duplicate_label": 2,
        "non_primary_nested_label": 1,
    }
    assert paper["authority_policy"]["current_production"]["statements"][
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

    paper = evaluate_current_paper(
        paper_id="ocr-contradiction-control",
        tex_result=source,
        llm_rows=rows,
        current_reconciliation=result,
    )

    identity = result.statement_identity_decisions[0]
    assert identity.reason == "ocr_contradiction"
    assert identity.action == "unchanged"
    statements = paper["authority_policy"]["current_production"]["statements"]
    assert statements["outcomes"] == {"ambiguous": 1}
    assert statements["canonical_type_corrections"] == 0
    assert statements["canonical_label_corrections"] == 0


def test_mapping_classification_reports_real_reference_alias() -> None:
    source_body = "Every finite metric space is compact."
    target_tex_body = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    target_llm_body = (
        f"{target_tex_body} and this explanatory paragraph records the useful "
        "consequence for later applications"
    )
    source = tex_statement(0, source_body, display_number="1")
    target = tex_statement(1, target_tex_body, display_number="2")
    markdown = f"# Theorem 1\n{source_body}\n# Theorem 2\n{target_llm_body}"

    result = reconcile_statements(
        (
            llm_statement(source_body, 0, author_label="1"),
            llm_statement(target_llm_body, 1, author_label="2"),
        ),
        markdown_text=markdown,
        tex_result=_tex_result_with_statement_reference(source, target),
        llm_spans={
            0: (
                markdown.index(source_body),
                markdown.index(source_body) + len(source_body),
            ),
            1: (
                markdown.index(target_llm_body),
                markdown.index(target_llm_body) + len(target_llm_body),
            ),
        },
    )

    classifications = _mapping_classifications(result)
    assert dict(classifications) == {
        "definitive_link": 1,
        "reference_alias": 1,
    }
    assert _statement_recoveries(classifications) == 0


def test_mapping_classification_reports_real_reference_admission() -> None:
    source_body = "Every finite metric space is compact."
    target_body = (
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu "
        "nu xi omicron pi rho sigma tau upsilon"
    )
    target_fragment = "alpha beta gamma delta epsilon zeta"
    source = tex_statement(0, source_body, display_number="1")
    target = tex_statement(1, target_body, display_number="2")
    tex_source = _tex_result_with_statement_reference(source, target)
    tex_source = replace(
        tex_source,
        statement_display_projections={
            source.tex_id: TexStatementDisplayProjection("rendered", source_body),
            target.tex_id: TexStatementDisplayProjection("rendered", target_body),
        },
    )
    markdown = f"# Theorem 1\n{source_body}\n# Theorem 2\n{target_fragment}"

    result = reconcile_statements(
        (llm_statement(source_body, 0, author_label="1"),),
        markdown_text=markdown,
        tex_result=tex_source,
        llm_spans={
            0: (
                markdown.index(source_body),
                markdown.index(source_body) + len(source_body),
            )
        },
    )

    classifications = _mapping_classifications(result)
    assert dict(classifications) == {
        "definitive_link": 1,
        "reference_admitted": 1,
    }
    assert _statement_recoveries(classifications) == 1


def test_mapping_classification_reports_real_ordinary_recovery() -> None:
    body = "Every continuous function on a compact set is uniformly continuous."
    markdown = f"# Theorem 1\n{body}"

    result = reconcile_statements(
        (),
        markdown_text=markdown,
        tex_result=tex_result((tex_statement(0, body, display_number="1"),)),
    )

    classifications = _mapping_classifications(result)
    assert dict(classifications) == {"ordinary_statement_recovery": 1}
    assert _statement_recoveries(classifications) == 1


def test_aggregate_reports_label_coverage_and_shadow_limitations() -> None:
    paper = {
        "schema_version": CURRENT_EVALUATION_SCHEMA_VERSION,
        "paper_id": "paper-a",
        "aux_status": "available",
        "aux_mapping_count": 3,
        "counts": {
            "tex_rows": 6,
            "current_definitive_links": 4,
            "label_relation:equal": 2,
            "label_relation:unequal": 1,
            "label_relation:unavailable": 1,
            "current_policy_rejections": 1,
            "current_policy_rejections_exact": 0,
            "current_policy_rejections_fuzzy": 1,
            "retained_equal_label_type_mismatches": 1,
        },
        "current": {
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
            "current_production": {},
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

    report = aggregate_current_evaluation(
        ({"status": "evaluated", "paper": paper}, skipped),
        compile_aux=True,
        requested_paper_count=2,
    )

    assert report["schema_version"] == CURRENT_EVALUATION_SCHEMA_VERSION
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
    assert report["current"]["mapping_classifications"]["reference_alias"] == 1
    assert report["current"]["statement_recoveries"] == 2
    assert report["current"]["rejected_links"] == 1
    assert report["policy"]["corpus_result"] == "current production replay"
    assert report["policy"]["current_statement_reconciliation_evaluated"] is True
    assert "baseline" not in report
    assert "counterfactual" not in report
    serialized = json.dumps(report, sort_keys=True)
    assert "previous_strict_veto" not in serialized
    assert '"deltas"' not in serialized

    compact = aggregate_current_evaluation(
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

    all_skipped = aggregate_current_evaluation(
        (skipped,),
        compile_aux=True,
        requested_paper_count=1,
    )
    assert all_skipped["policy"]["current_statement_reconciliation_evaluated"] is False


def test_current_evaluation_does_not_treat_malformed_aux_output_as_a_label() -> None:
    assert _label_relation("0.1{section}.1", "0.1") == "noncanonical"
    assert _label_relation("7.8", "7.7") == "unequal"
    assert _label_relation("A", "a") == "equal"


def test_reviewed_proof_policy_controls_report_removed_heading_authority() -> None:
    reviewed = load_reviewed_proof_policy_decisions()
    current = evaluate_current_proof_policy_controls(reviewed)
    assert {case_id: row["outcome"] for case_id, row in current.items()} == {
        "numbered-heading-no-tex": "abstained",
        "bare-heading-no-tex": "abstained",
        "contradictory-heading-existing-proof": "retained",
        "no-tex-unowned-proof": "abstained",
    }
    assert {case_id: row["rendered_heading"] for case_id, row in current.items()} == {
        "numbered-heading-no-tex": "Proof of Theorem 3.",
        "bare-heading-no-tex": "Proof.",
        "contradictory-heading-existing-proof": "Proof of Theorem 99.",
        "no-tex-unowned-proof": None,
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


def test_reviewed_heading_identity_mutations_change_the_constructed_heading() -> None:
    reviewed = deepcopy(load_reviewed_proof_policy_decisions())
    cases = cast(list[dict[str, object]], reviewed["cases"])
    heading = cast(dict[str, object], cases[0]["heading_identity"])
    heading["type"] = "lemma"
    heading["label"] = "37"
    cases[0]["tex_available"] = True

    current = evaluate_current_proof_policy_controls(reviewed)

    control = current["numbered-heading-no-tex"]
    assert control["rendered_heading"] == "Proof of Lemma 37."
    assert control["constructed_tex_proof_title"] == "Proof of Lemma 37."
    assert control["proof_candidate_count"] == 1
    assert control["proof_decision"] == "attached"
    assert control["outcome"] == "attached"


def test_null_statement_label_constructs_an_unnumbered_heading() -> None:
    reviewed = deepcopy(load_reviewed_proof_policy_decisions())
    cases = cast(list[dict[str, object]], reviewed["cases"])
    identity = cast(dict[str, object], cases[0]["statement_identity"])
    identity["label"] = None
    cases[0]["tex_available"] = True

    current = evaluate_current_proof_policy_controls(reviewed)

    control = current["numbered-heading-no-tex"]
    assert control["constructed_statement_heading"] == "Theorem."
    assert control["reconciled_author_label"] is None
    assert control["rendered_heading"] == "Proof of Theorem 3."
    assert control["constructed_tex_proof_title"] == "Proof of Theorem 3."
    assert control["attached_candidate_proof"] is True
    serialized = json.dumps(control, sort_keys=True)
    assert "Theorem None." not in serialized
    assert "Every bounded policy control" not in serialized
    assert "proof witness" not in serialized

    numbered = evaluate_current_proof_policy_controls(
        load_reviewed_proof_policy_decisions()
    )["numbered-heading-no-tex"]
    assert numbered["constructed_statement_heading"] == "Theorem 3."
    assert cast(str, numbered["constructed_statement_heading"]).count("3") == 1


def test_null_heading_constructs_no_heading_and_no_owned_proof() -> None:
    reviewed = deepcopy(load_reviewed_proof_policy_decisions())
    cases = cast(list[dict[str, object]], reviewed["cases"])
    cases[0]["heading_identity"] = None
    cases[0]["tex_available"] = True

    current = evaluate_current_proof_policy_controls(reviewed)

    control = current["numbered-heading-no-tex"]
    assert control["rendered_heading"] is None
    assert control["tex_input_status"] == "available"
    assert control["proof_candidate_count"] == 0
    assert control["proof_decision"] is None
    assert control["outcome"] == "abstained"


def test_tex_availability_changes_the_production_input_and_current_outcome() -> None:
    reviewed = load_reviewed_proof_policy_decisions()
    without_tex = evaluate_current_proof_policy_controls(reviewed)[
        "numbered-heading-no-tex"
    ]
    with_tex_fixture = deepcopy(reviewed)
    cases = cast(list[dict[str, object]], with_tex_fixture["cases"])
    cases[0]["tex_available"] = True

    with_tex = evaluate_current_proof_policy_controls(with_tex_fixture)[
        "numbered-heading-no-tex"
    ]

    assert without_tex["tex_input_status"] == "absent"
    assert without_tex["proof_candidate_count"] == 0
    assert without_tex["outcome"] == "abstained"
    assert with_tex["tex_input_status"] == "available"
    assert with_tex["proof_candidate_count"] == 1
    assert with_tex["proof_decision"] == "attached"
    assert with_tex["outcome"] == "attached"


def test_contradictory_control_distinguishes_existing_and_candidate_proofs() -> None:
    reviewed = deepcopy(load_reviewed_proof_policy_decisions())
    cases = cast(list[dict[str, object]], reviewed["cases"])
    contradictory = next(case for case in cases if case["control"] == "contradictory")
    contradictory["tex_available"] = True

    current = evaluate_current_proof_policy_controls(reviewed)[
        "contradictory-heading-existing-proof"
    ]

    assert current["proof_decision"] == "attachment_conflict"
    assert current["retained_existing_proof"] is True
    assert current["attached_candidate_proof"] is False
    assert current["outcome"] == "retained"


def test_evaluate_corpus_reports_one_current_production_replay(
    tmp_path: Path,
) -> None:
    paper_id = "2012.40012"
    statement = "Every compact metric space has a finite epsilon net."
    markdown = f"# Theorem\n\n{statement}\n"
    data_root = tmp_path / "data"
    processed_data_root = tmp_path / "processed_data"
    processed_output_root = tmp_path / "processed_output"
    historical_path = data_root / "101-200" / paper_id / "statements.json"
    source_path = historical_path.parent / f"{paper_id}_source" / f"{paper_id}.tex"
    markdown_path = (
        processed_data_root
        / "101-200"
        / paper_id
        / paper_id
        / paper_id
        / f"{paper_id}.md"
    )
    resolved_path = (
        processed_output_root
        / "101-200"
        / paper_id
        / paper_id
        / paper_id
        / "llm_output"
        / "GLM-5"
        / "resolved_statements.json"
    )
    historical_path.parent.mkdir(parents=True)
    source_path.parent.mkdir(parents=True)
    markdown_path.parent.mkdir(parents=True)
    resolved_path.parent.mkdir(parents=True)
    historical_path.write_text(
        json.dumps(
            {
                "paper_id": paper_id,
                "source_files_rel": [f"{paper_id}.tex"],
                "aux_compile": {
                    "available": False,
                    "engine": None,
                    "attempts": 0,
                    "had_errors": False,
                },
                "statements": [
                    {
                        "type": "theorem",
                        "statement": statement,
                        "display_number": None,
                        "source_file_rel": f"{paper_id}.tex",
                        "line_number": 1,
                        "references": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    source_path.write_text(
        rf"\begin{{theorem}}{statement}\end{{theorem}}",
        encoding="utf-8",
    )
    markdown_path.write_text(markdown, encoding="utf-8")
    statement_start = markdown.index(statement)
    resolved_path.write_text(
        json.dumps(
            {
                "statements": [
                    {
                        "index": 0,
                        "type": "theorem",
                        "author_label": None,
                        "statement": statement,
                        "part_file": "part-0.json",
                        "part_statement_index": 0,
                        "markdown_start_offset": statement_start,
                        "markdown_end_offset": statement_start + len(statement),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    report = evaluate_corpus(
        data_root=data_root,
        processed_data_root=processed_data_root,
        processed_output_root=processed_output_root,
        workers=1,
        compile_aux=False,
    )

    assert report["scope"]["requested_paper_count"] == 1
    assert report["scope"]["evaluated_paper_count"] == 1
    assert report["scope"]["skipped_paper_count"] == 0
    assert report["scope"]["compile_aux"] is False
    assert report["policy"] == {
        "corpus_result": "current production replay",
        "reviewed_comparison_scope": "bounded reviewed proof-policy controls",
        "historical_proof_heading_implementation_replayed": False,
        "reviewed_historical_proof_decisions_compared": True,
        "current_statement_reconciliation_evaluated": True,
    }
    [paper] = cast(list[dict[str, object]], report["papers"])
    assert paper["paper_id"] == paper_id
    assert paper["current"]["mapping_classifications"] == {"definitive_link": 1}
    assert paper["current"]["final_statement_count"] == 1
    paper_policy = paper["authority_policy"]
    assert set(paper_policy) == {"current_production"}
    current_policy = paper_policy["current_production"]
    assert current_policy["final_union"]["mapped_tex_statement_count"] == 1
    assert current_policy["references"]["projection_totals"]["mentions_considered"] == 0
    assert report["current"]["mapping_classifications"] == {"definitive_link": 1}
    assert report["current"]["mapped_tex_statements"] == 1
    assert report["current"]["final_statement_count"] == 1
    assert set(report["authority_policy"]) == {"current_production"}
    assert report["reviewed_proof_policy"]["case_count"] == 4

    def report_keys(value: object) -> set[str]:
        if isinstance(value, dict):
            return set(value).union(*(report_keys(child) for child in value.values()))
        if isinstance(value, list):
            return set().union(*(report_keys(child) for child in value))
        return set()

    assert report_keys(report).isdisjoint(
        {
            "baseline",
            "counterfactual",
            "deltas",
            "previous_strict_veto",
            "qualified_production",
        }
    )
    assert statement not in json.dumps(report, sort_keys=True)


def test_reviewed_fixture_owns_case_ids_and_historical_outcomes() -> None:
    reviewed = deepcopy(load_reviewed_proof_policy_decisions())
    cases = cast(list[dict[str, object]], reviewed["cases"])
    cases[0]["case_id"] = "reviewed-renamed-numbered-control"
    cases[0]["historical_outcome"] = "rejected"

    current = evaluate_current_proof_policy_controls(reviewed)
    report = compare_reviewed_proof_policy_decisions(reviewed, current)

    assert "reviewed-renamed-numbered-control" in current
    example = next(
        row
        for row in cast(list[dict[str, object]], report["examples"])
        if row["case_id"] == "reviewed-renamed-numbered-control"
    )
    assert example["historical_outcome"] == "rejected"
    assert example["current_outcome"] == "abstained"


def test_reviewed_comparison_omits_untrusted_current_control_fields() -> None:
    reviewed = load_reviewed_proof_policy_decisions()
    current = evaluate_current_proof_policy_controls(reviewed)
    current["numbered-heading-no-tex"]["raw_tex"] = "secret proof body"

    report = compare_reviewed_proof_policy_decisions(reviewed, current)

    serialized = json.dumps(report, sort_keys=True)
    assert "secret proof body" not in serialized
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
            "schema_version": CURRENT_EVALUATION_SCHEMA_VERSION,
            "paper_id": paper_id,
            "aux_status": "available",
            "aux_mapping_count": 0,
            "counts": {"tex_rows": 0, **counts},
            "current": {
                "mapping_classifications": {},
                "body_repair_actions": {},
                "statement_recoveries": 0,
                "final_statement_count": 0,
            },
            "authority_policy": {"current_production": {}},
            "policy_examples": [],
            "rejection_examples": [],
        }

    first = paper(
        "first",
        {
            "current_definitive_links": 2,
            "current_policy_rejections": 1,
            "current_policy_rejections_exact": 1,
            "current_policy_rejections_fuzzy": 0,
        },
    )
    second = paper(
        "second",
        {
            "current_definitive_links": 4,
            "current_policy_rejections": 0,
            "current_policy_rejections_exact": 0,
            "current_policy_rejections_fuzzy": 0,
        },
    )

    report = aggregate_current_evaluation(
        (
            {"status": "evaluated", "paper": first},
            {"status": "evaluated", "paper": second},
        ),
        compile_aux=False,
        requested_paper_count=2,
    )

    assert report["coverage"]["current_definitive_links"] == 6
    assert report["current"]["rejected_links"] == 1
    assert report["current"]["rejected_exact_links"] == 1

    old_counter_names = paper(
        "old-counters",
        {
            "definitive_links": 2,
            "qualified_policy_rejections": 1,
            "qualified_policy_rejections_exact": 1,
        },
    )
    with pytest.raises(ValueError, match="current_definitive_links"):
        aggregate_current_evaluation(
            ({"status": "evaluated", "paper": old_counter_names},),
            compile_aux=False,
            requested_paper_count=1,
        )


def test_aggregate_rejects_v1_paper_schema_explicitly() -> None:
    paper = {
        "schema_version": "statement-authority-counterfactual-v1",
        "counts": {},
    }

    with pytest.raises(ValueError, match="current v2 evaluation shape"):
        aggregate_current_evaluation(
            ({"status": "evaluated", "paper": paper},),
            compile_aux=False,
            requested_paper_count=1,
        )


def test_aggregate_rejects_old_v2_baseline_counterfactual_shape() -> None:
    paper = {
        "schema_version": CURRENT_EVALUATION_SCHEMA_VERSION,
        "current": {},
        "baseline": {},
        "counterfactual": {},
        "authority_policy": {
            "previous_strict_veto": {},
            "qualified_production": {},
            "deltas": {},
        },
    }

    with pytest.raises(ValueError, match="cannot contain baseline/counterfactual"):
        aggregate_current_evaluation(
            ({"status": "evaluated", "paper": paper},),
            compile_aux=False,
            requested_paper_count=1,
        )


def test_aggregate_rejects_old_v2_authority_policy_shape_independently() -> None:
    paper = {
        "schema_version": CURRENT_EVALUATION_SCHEMA_VERSION,
        "current": {},
        "authority_policy": {
            "previous_strict_veto": {},
            "qualified_production": {},
            "deltas": {},
        },
    }

    with pytest.raises(ValueError, match="misleading old shape"):
        aggregate_current_evaluation(
            ({"status": "evaluated", "paper": paper},),
            compile_aux=False,
            requested_paper_count=1,
        )
