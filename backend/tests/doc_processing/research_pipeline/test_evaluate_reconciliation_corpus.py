from __future__ import annotations

import copy
import io
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace

import pytest

from doc_processing.evidence_identity import (
    build_decision_identity,
    build_manifest_identity,
    build_review_row_identity,
    build_source_identity,
)
from doc_processing.reconciliation import ReconciliationPolicy
from doc_processing.research_pipeline.s06_analysis.evaluate_reconciliation_corpus import (
    EVALUATION_POLICY_VERSION,
    _assert_output_outside_inputs,
    _assert_shared_virtual_plan,
    build_label_template,
    evaluate_corpus,
    reviewed_recovery_gate,
)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _corpus(tmp_path: Path) -> tuple[Path, Path, Path, tuple[bytes, bytes, bytes]]:
    paper_id = "2012.40012"
    data_root = tmp_path / "data"
    processed_data_root = tmp_path / "processed_data"
    processed_output_root = tmp_path / "processed_output"
    statement = "Every compact metric space has a finite epsilon net."
    markdown = f"# Theorem 2.3\n\n{statement}\n"
    tex_path = data_root / "101-200" / paper_id / "statements.json"
    markdown_path = (
        processed_data_root
        / "101-200"
        / paper_id
        / paper_id
        / paper_id
        / f"{paper_id}.md"
    )
    llm_path = (
        processed_output_root
        / "101-200"
        / paper_id
        / paper_id
        / paper_id
        / "llm_output"
        / "GLM-5"
        / "resolved_statements.json"
    )
    _write_json(
        tex_path,
        {
            "paper_id": paper_id,
            "source_files_rel": [f"{paper_id}.tex"],
            "aux_compile": {"available": True, "engine": "pdflatex"},
            "statements": [
                {
                    "type": "theorem",
                    "statement": statement,
                    "display_number": "2.3",
                    "source_file_rel": f"{paper_id}.tex",
                    "line_number": 10,
                    "proof": "Proof. Choose a finite subcover.",
                    "references": [],
                }
            ],
        },
    )
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(markdown, encoding="utf-8")
    _write_json(llm_path, {"statements": []})
    return (
        data_root,
        processed_data_root,
        processed_output_root,
        (tex_path.read_bytes(), markdown_path.read_bytes(), llm_path.read_bytes()),
    )


def _evaluate(tmp_path: Path) -> tuple[dict, dict]:
    data_root, processed_data_root, processed_output_root, _ = _corpus(tmp_path)
    return evaluate_corpus(
        data_root=data_root,
        processed_data_root=processed_data_root,
        processed_output_root=processed_output_root,
        paper_ids=("2012.40012",),
    )


def _complete_labels(manifest: dict) -> dict:
    labels = build_label_template(manifest)
    for row in labels["rows"]:
        row["review"] = {
            field_name: field_name == "correct" for field_name in row["review"]
        }
    return labels


def _rehash_manifest(manifest: dict) -> None:
    manifest.pop("manifest_hash", None)
    manifest["manifest_hash"] = build_manifest_identity(manifest)


def test_evidence_identities_are_domain_separated_and_stable() -> None:
    source = build_source_identity(
        source_kind="statement", source_payload={"tex_id": "statement-1"}
    )
    decision = build_decision_identity(
        decision_kind="statement",
        plan_identity="plan-1",
        decision_payload={"classification": "recovered"},
    )
    row = build_review_row_identity(
        paper_id="paper-1",
        decision_kind="statement",
        source_identity=source,
        decision_identity=decision,
    )

    assert source == build_source_identity(
        source_kind="statement", source_payload={"tex_id": "statement-1"}
    )
    assert row == build_review_row_identity(
        paper_id="paper-1",
        decision_kind="statement",
        source_identity=source,
        decision_identity=decision,
    )
    assert len({source, decision, row}) == 3
    assert build_manifest_identity({"rows": []}) != row


def test_evaluation_is_bound_deterministic_diagnostics_only_and_non_mutating(
    tmp_path: Path,
) -> None:
    data_root, processed_data_root, processed_output_root, before = _corpus(tmp_path)

    first_report, first_manifest = evaluate_corpus(
        data_root=data_root,
        processed_data_root=processed_data_root,
        processed_output_root=processed_output_root,
        paper_ids=("2012.40012",),
    )
    second_report, second_manifest = evaluate_corpus(
        data_root=data_root,
        processed_data_root=processed_data_root,
        processed_output_root=processed_output_root,
        paper_ids=("2012.40012",),
    )

    assert first_report == second_report
    assert first_manifest == second_manifest
    assert first_report["policy_version"] == EVALUATION_POLICY_VERSION
    assert first_report["automatic_recovery_enabled"] is False
    assert first_manifest["manifest_hash"] == first_report["manifest_hash"]
    assert (
        first_manifest["versions"]["reconciliation_policy"]["version"]
        == ReconciliationPolicy().version
    )
    assert (
        first_manifest["versions"]["evaluation_policy_version"]
        == EVALUATION_POLICY_VERSION
    )
    assert first_manifest["populations"]["proposed_recovery_count"] == 1
    assert first_manifest["rows"][0]["categories"] == ["proposed_recovery"]
    paths = (
        next(data_root.rglob("statements.json")),
        next(processed_data_root.rglob("*.md")),
        next(processed_output_root.rglob("resolved_statements.json")),
    )
    assert tuple(path.read_bytes() for path in paths) == before


def test_legacy_source_root_evidence_is_unknown_not_empty_clean_evidence(
    tmp_path: Path,
) -> None:
    _, manifest = _evaluate(tmp_path)

    source = manifest["papers"][0]["source_graph_evidence"]
    assert source == {
        "state": "unknown",
        "result_status": None,
        "selected_root": None,
        "reachable_files": None,
        "alternative_roots": None,
        "source_tree_hash": None,
        "reason": "historical statement artifact lacks canonical source-root evidence",
    }
    assert manifest["papers"][0]["proof_decision_evidence"] == {
        "state": "not_evaluated",
        "reason": "legacy artifacts do not preserve canonical proof spans or ownership",
    }
    assert all(row["kind"] != "proof" for row in manifest["rows"])


def test_canonical_archive_is_evaluated_without_legacy_statements_json(
    tmp_path: Path,
) -> None:
    data_root, processed_data_root, processed_output_root, _ = _corpus(tmp_path)
    legacy_path = next(data_root.rglob("statements.json"))
    archive_path = legacy_path.parent / "2012.40012_source.tar.gz"
    tex_source = rb"""\documentclass{article}
\newtheorem{theorem}{Theorem}
\begin{document}
\begin{theorem}
Every compact metric space has a finite epsilon net.
\end{theorem}
\end{document}
"""
    with tarfile.open(archive_path, "w:gz") as archive:
        member = tarfile.TarInfo("main.tex")
        member.size = len(tex_source)
        archive.addfile(member, io.BytesIO(tex_source))
    legacy_path.unlink()

    report, manifest = evaluate_corpus(
        data_root=data_root,
        processed_data_root=processed_data_root,
        processed_output_root=processed_output_root,
        paper_ids=("2012.40012",),
    )

    assert report["paper_count"] == 1
    assert report["skipped_count"] == 0
    assert manifest["papers"][0]["source_mode"] == "canonical_archive"
    source_graph = manifest["papers"][0]["source_graph_evidence"]
    assert source_graph["state"] == "actual"
    assert source_graph["result_status"] == "available"
    assert source_graph["selected_root"] == "main.tex"
    artifacts = {artifact["role"]: artifact for artifact in manifest["input_artifacts"]}
    assert artifacts["legacy_tex"]["state"] == "missing"
    assert artifacts["source_archive"]["state"] == "available"
    gate = reviewed_recovery_gate(manifest, _complete_labels(manifest))
    assert gate["passed"] is True


def test_gate_rejects_rehashed_empty_actual_source_root_evidence(
    tmp_path: Path,
) -> None:
    _, manifest = _evaluate(tmp_path)
    source = manifest["papers"][0]["source_graph_evidence"]
    source.update(
        {
            "state": "actual",
            "result_status": "available",
            "selected_root": None,
            "reachable_files": [],
            "alternative_roots": [],
            "source_tree_hash": None,
            "reason": None,
        }
    )
    _rehash_manifest(manifest)

    with pytest.raises(ValueError, match="requires a selected root"):
        reviewed_recovery_gate(manifest, _complete_labels(manifest))


def test_exact_fully_labeled_synthetic_manifest_passes(tmp_path: Path) -> None:
    _, manifest = _evaluate(tmp_path)
    labels = _complete_labels(manifest)

    gate = reviewed_recovery_gate(manifest, labels)

    assert gate["passed"] is True
    assert gate["manifest_hash"] == manifest["manifest_hash"]
    assert gate["proposed_count"] == 1
    assert gate["reviewed_count"] == 1
    assert gate["precision"] == 1.0
    assert gate["unknown_source_evidence_count"] == 1


def test_gate_rejects_unrelated_one_row_label_payload(tmp_path: Path) -> None:
    _, manifest = _evaluate(tmp_path)
    labels = _complete_labels(manifest)
    labels["rows"] = [
        {
            "row_id": "unrelated-row",
            "kind": "statement",
            "review": {
                "correct": True,
                "template_contamination": False,
                "truncated_or_wrong_span": False,
            },
        }
    ]

    with pytest.raises(ValueError, match="unknown review label row ID"):
        reviewed_recovery_gate(manifest, labels)


@pytest.mark.parametrize("field", ["manifest_hash", "evaluator_policy_version"])
def test_gate_rejects_stale_manifest_or_policy(
    tmp_path: Path,
    field: str,
) -> None:
    _, manifest = _evaluate(tmp_path)
    labels = _complete_labels(manifest)
    labels[field] = "stale"

    with pytest.raises(ValueError, match="mismatch|different manifest"):
        reviewed_recovery_gate(manifest, labels)


def test_gate_rejects_rehashed_stale_production_version_bundle(tmp_path: Path) -> None:
    _, manifest = _evaluate(tmp_path)
    manifest["versions"]["reference_projection"]["policy_version"] = "stale"
    _rehash_manifest(manifest)

    with pytest.raises(ValueError, match="production version bundle mismatch"):
        reviewed_recovery_gate(manifest, _complete_labels(manifest))


def test_gate_rejects_rehashed_source_identity_evidence_tampering(
    tmp_path: Path,
) -> None:
    _, manifest = _evaluate(tmp_path)
    manifest["rows"][0]["context"]["source_identity_evidence"][
        "legacy_artifact_sha256"
    ] = "0" * 64
    _rehash_manifest(manifest)

    with pytest.raises(ValueError, match="source identity mismatch"):
        reviewed_recovery_gate(manifest, _complete_labels(manifest))


def test_gate_rejects_rehashed_decision_or_plan_tampering(tmp_path: Path) -> None:
    _, original = _evaluate(tmp_path)

    decision_tampered = copy.deepcopy(original)
    decision_tampered["rows"][0]["decision"]["canonical_type"] = "lemma"
    _rehash_manifest(decision_tampered)
    with pytest.raises(ValueError, match="decision identity mismatch"):
        reviewed_recovery_gate(decision_tampered, _complete_labels(decision_tampered))

    plan_tampered = copy.deepcopy(original)
    plan_tampered["papers"][0]["plan_identity"] = "tampered-plan"
    _rehash_manifest(plan_tampered)
    with pytest.raises(ValueError, match="decision identity mismatch"):
        reviewed_recovery_gate(plan_tampered, _complete_labels(plan_tampered))


def test_gate_rejects_rehashed_review_population_tampering(tmp_path: Path) -> None:
    _, manifest = _evaluate(tmp_path)
    manifest["populations"]["proposed_recovery_count"] += 1
    manifest["populations"]["proposed_recovery_row_ids_hash"] = "0" * 64
    _rehash_manifest(manifest)

    with pytest.raises(ValueError, match="review populations mismatch"):
        reviewed_recovery_gate(manifest, _complete_labels(manifest))


def test_gate_rejects_missing_extra_and_duplicate_row_ids(tmp_path: Path) -> None:
    _, manifest = _evaluate(tmp_path)
    labels = _complete_labels(manifest)

    missing = copy.deepcopy(labels)
    missing["rows"] = []
    with pytest.raises(ValueError, match="missing"):
        reviewed_recovery_gate(manifest, missing)

    extra = copy.deepcopy(labels)
    extra["rows"].append(
        {
            "row_id": "extra",
            "kind": "statement",
            "review": {
                "correct": True,
                "template_contamination": False,
                "truncated_or_wrong_span": False,
            },
        }
    )
    with pytest.raises(ValueError, match="unknown"):
        reviewed_recovery_gate(manifest, extra)

    duplicate = copy.deepcopy(labels)
    duplicate["rows"].append(copy.deepcopy(duplicate["rows"][0]))
    with pytest.raises(ValueError, match="duplicate"):
        reviewed_recovery_gate(manifest, duplicate)


@pytest.mark.parametrize("invalid", [None, 1, "true"])
def test_gate_rejects_incomplete_or_non_boolean_review_fields(
    tmp_path: Path,
    invalid: object,
) -> None:
    _, manifest = _evaluate(tmp_path)
    labels = _complete_labels(manifest)
    labels["rows"][0]["review"]["truncated_or_wrong_span"] = invalid

    with pytest.raises(ValueError, match="must be boolean"):
        reviewed_recovery_gate(manifest, labels)


def test_gate_rejects_missing_required_review_field(tmp_path: Path) -> None:
    _, manifest = _evaluate(tmp_path)
    labels = _complete_labels(manifest)
    del labels["rows"][0]["review"]["template_contamination"]

    with pytest.raises(ValueError, match="incomplete review fields"):
        reviewed_recovery_gate(manifest, labels)


@pytest.mark.parametrize("field", ["template_contamination", "truncated_or_wrong_span"])
def test_gate_rejects_correct_proposal_with_contamination_or_wrong_span(
    tmp_path: Path,
    field: str,
) -> None:
    _, manifest = _evaluate(tmp_path)
    labels = _complete_labels(manifest)
    labels["rows"][0]["review"][field] = True

    assert reviewed_recovery_gate(manifest, labels)["passed"] is False


def test_changed_input_changes_manifest_hash(tmp_path: Path) -> None:
    _, first = _evaluate(tmp_path)
    first_labels = _complete_labels(first)
    markdown_path = next((tmp_path / "processed_data").rglob("*.md"))
    markdown_path.write_text(markdown_path.read_text() + "\n", encoding="utf-8")

    second_report, second = evaluate_corpus(
        data_root=tmp_path / "data",
        processed_data_root=tmp_path / "processed_data",
        processed_output_root=tmp_path / "processed_output",
        paper_ids=("2012.40012",),
    )

    assert second_report["manifest_hash"] == second["manifest_hash"]
    assert first["manifest_hash"] != second["manifest_hash"]
    with pytest.raises(ValueError, match="different manifest"):
        reviewed_recovery_gate(second, first_labels)


def test_virtual_plan_mismatch_is_fatal() -> None:
    diagnostic = SimpleNamespace(
        plan_identity="plan",
        proposed_statements=({"index": 0, "statement": "first"},),
        proposed_tex_index_to_final_index=((0, 0),),
        tex_results=(),
        unowned_proofs=(),
    )
    enabled = SimpleNamespace(
        plan_identity="plan",
        proposed_statements=({"index": 0, "statement": "different"},),
        proposed_tex_index_to_final_index=((0, 0),),
        tex_results=(),
        unowned_proofs=(),
    )

    with pytest.raises(ValueError, match="plans differ"):
        _assert_shared_virtual_plan(diagnostic, enabled)


def test_evaluation_outputs_cannot_be_written_into_corpus(tmp_path: Path) -> None:
    corpus = tmp_path / "data"
    corpus.mkdir()
    with pytest.raises(ValueError, match="outside corpus input roots"):
        _assert_output_outside_inputs(corpus / "report.json", (corpus,))
