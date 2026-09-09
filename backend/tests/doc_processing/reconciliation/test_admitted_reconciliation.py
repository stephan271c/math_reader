"""Public reconciliation boundaries preserve the caller's location authority."""

import pytest

from doc_processing.extraction.prepared_statement_search import (
    extraction_part_source_scope,
)
from doc_processing.extraction.statement_location import (
    SpanLocationEvidence,
    StatementLocationRequest,
    locate_statement_rows_joint,
)
from doc_processing.reconciliation import (
    reconcile_admitted_statements,
    reconcile_statements,
)
from tests.doc_processing.reconciliation.scenarios import llm_statement


@pytest.mark.parametrize(
    "locations",
    [{}, {0: None}],
)
def test_admitted_missing_locations_are_final_while_raw_rows_are_searched(
    locations: dict[int, SpanLocationEvidence | None],
) -> None:
    body = "Every compact source admits a unique continuous extension to its closure."
    statements = [llm_statement(body, 0)]

    admitted = reconcile_admitted_statements(
        statements,
        markdown_text=body,
        tex_result=None,
        llm_locations=locations,
    )
    raw = reconcile_statements(statements, markdown_text=body)

    assert admitted.statements[0]["statement"] == body
    assert admitted.fragment_decisions[0].markdown_start_offset is None
    assert admitted.fragment_decisions[0].markdown_end_offset is None
    assert raw.fragment_decisions[0].markdown_start_offset == 0
    assert raw.fragment_decisions[0].markdown_end_offset == len(body)


def test_part_local_rejection_is_not_relocated_to_another_part() -> None:
    part = "Unrelated introductory material contains no mathematical assertion."
    body = "Every compact source admits a unique continuous extension to its closure."
    markdown = f"{part}\n\n{body}"
    source_scope = extraction_part_source_scope(
        part_name="part.json",
        source_chunk_id="part",
        raw_text=part,
        document_start=0,
        document_end=len(part),
        document_markdown=markdown,
    )
    [row] = locate_statement_rows_joint(
        [StatementLocationRequest(body, source_scope)],
        document_markdown=markdown,
    )
    assert row.location.document_span is None

    admitted = reconcile_admitted_statements(
        [llm_statement(body, 0)],
        markdown_text=markdown,
        tex_result=None,
        llm_locations={0: row.canonical_location},
        llm_location_results={0: row},
    )
    raw = reconcile_statements(
        [llm_statement(body, 0)],
        markdown_text=markdown,
        llm_spans={0: (0, len(part))},
    )

    assert admitted.statements[0]["statement"] == body
    assert admitted.fragment_decisions[0].markdown_start_offset is None
    assert admitted.fragment_decisions[0].markdown_end_offset is None
    assert raw.fragment_decisions[0].markdown_start_offset == len(part) + 2
    assert raw.fragment_decisions[0].markdown_end_offset == len(markdown)


def test_admitted_proof_hazard_suppression_survives_reconciliation() -> None:
    body = "Alpha beta gamma delta epsilon zeta eta theta."
    proof = f"Proof. We restate that {body} Then the argument finishes."
    [row] = locate_statement_rows_joint(
        [StatementLocationRequest(body, None, proof)],
        document_markdown=proof,
    )
    assert row.suppresses_llm_only_row

    result = reconcile_admitted_statements(
        [llm_statement(body, 0, proof=proof)],
        markdown_text=proof,
        tex_result=None,
        llm_locations={0: row.canonical_location},
        llm_location_results={0: row},
    )

    assert result.statements == ()
    assert result.statement_locations == ()
    assert result.fragment_decisions == ()
