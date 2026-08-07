from __future__ import annotations

from doc_processing.reconciliation import reconcile_statements
from doc_processing.reconciliation.observability import (
    ReconciliationObservabilitySummary,
)
from tests.doc_processing.reconciliation.scenarios import (
    llm_statement,
    tex_proof,
    tex_result,
    tex_statement,
)


def test_observability_reports_admission_pairing_number_and_fragment_counts() -> None:
    body = "A visible theorem has enough stable tokens for exact reconciliation."
    statement = tex_statement(0, body, display_number="2.4")
    reconciliation = reconcile_statements(
        [llm_statement(body, 0)],
        markdown_text=body,
        tex_result=tex_result((statement,)),
        llm_spans={0: (0, len(body))},
    )

    summary = ReconciliationObservabilitySummary.from_results(
        reconciliation,
        projection=None,
    )
    payload = summary.to_payload()

    assert payload["render_admission_counts"] == {
        "total": 1,
        "usable": 1,
        "ignored": 0,
        "by_reason": {"usable": 1},
    }
    assert payload["author_number_counts"] == {
        "total": 1,
        "known": 1,
        "unnumbered": 0,
        "unknown": 0,
    }
    assert summary.pair_counts.paired == 1
    assert summary.fragment_counts.located == 1
    assert payload["canonical_proof_counts"] == {
        "total": 1,
        "by_origin": {"none": 1},
    }
    assert payload["search_bound_counts"]["by_kind"] == {"global": 1}
    assert summary.reference_projection_outcome == "no_tex"


def test_observability_reports_proof_admission_origin_and_bounded_failure() -> None:
    body = "The observed theorem has exact stable tokens for source reconciliation."
    proof_text = "The source proof is admitted even though OCR omitted the proof body."
    statement = tex_statement(0, body)
    proof = tex_proof(0, proof_text, owner_id=statement.tex_id)
    reconciliation = reconcile_statements(
        [llm_statement(body, 0, proof="An LLM proof exists as provenance.")],
        markdown_text=body,
        tex_result=tex_result((statement,), (proof,)),
        llm_spans={0: (0, len(body))},
    )

    payload = ReconciliationObservabilitySummary.from_results(
        reconciliation,
        projection=None,
    ).to_payload()

    assert payload["proof_admission_counts"] == {
        "total": 1,
        "usable": 1,
        "ignored": 0,
        "by_reason": {"usable": 1},
    }
    assert payload["canonical_proof_counts"] == {
        "total": 1,
        "by_origin": {"projected_tex": 1},
    }
    assert payload["search_bound_counts"] == {
        "total": 2,
        "bounded_failures": 1,
        "order_conflicts": 0,
        "by_kind": {"global": 1, "preceding_only": 1},
    }


def test_observability_reports_residual_geometry_abstention_count() -> None:
    body = "Repeated LLM geometry has enough stable exact content for admission."
    reconciliation = reconcile_statements(
        [llm_statement(body, index) for index in range(3)],
        markdown_text=body,
        llm_spans={index: (0, len(body)) for index in range(3)},
    )

    summary = ReconciliationObservabilitySummary.from_results(
        reconciliation,
        projection=None,
    )

    assert summary.to_payload()["residual_geometry_abstention_count"] == 3
    assert (
        summary.reconciliation_diagnostic_fields()["residual_geometry_abstention_count"]
        == 3
    )
