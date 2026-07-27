from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import hashlib
from uuid import uuid4

import pytest

from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.statement_index.builder import StatementIndexInput, build_statement_row_drafts
from app.statement_index.contracts import StatementIndexContractError
from app.statement_index.repository import (
    StatementIndexRepository,
    serialize_statement_index_record,
)
from app.statement_index.sanitization import AppResolvedStatements
from doc_processing.reconciliation.statement_body_repair import (
    STATEMENT_BODY_REPAIR_VERSION,
)
from doc_processing.reconciliation import reconcile_statements
from doc_processing.reconciliation.statement_linker import STATEMENT_LINKER_VERSION
from doc_processing.tex_source.contracts import (
    TexDisplayDiagnostic,
    TexStatementDisplayProjection,
)
from tests.doc_processing.reconciliation.scenarios import (
    llm_statement,
    tex_result,
    tex_statement,
)


def _payload(*, original: str, final: str, start: int, end: int) -> dict[str, object]:
    span_id = hashlib.sha256(f"{start}:{end}:{final}".encode()).hexdigest()
    return {
        "schema_version": 1,
        "action": "replace_from_ocr",
        "tex_row_id": "statement:0",
        "llm_row_id": "part.json#0",
        "linker_version": STATEMENT_LINKER_VERSION,
        "repair_version": STATEMENT_BODY_REPAIR_VERSION,
        "original_body": original,
        "final_ocr_body": final,
        "accepted_ocr_span": {
            "span_id": span_id,
            "start_offset": start,
            "end_offset": end,
        },
    }


def _statement(
    *, text: str, provenance: object, origin: str = "ocr"
) -> dict[str, object]:
    statement: dict[str, object] = {
        "index": 0,
        "type": "Lemma",
        "author_label": "1",
        "system_number": "1",
        "statement": text,
        "statement_text_origin": origin,
        "body_repair": provenance,
    }
    if provenance is not None:
        statement["markdown_start_offset"] = 0
        statement["markdown_end_offset"] = len(text)
    return statement


def test_whole_body_ocr_provenance_survives_admission_and_draft_building() -> None:
    markdown = "Before\nComplete OCR body.\nAfter"
    final = "Complete OCR body."
    start = markdown.index(final)
    end = start + len(final)
    provenance = _payload(
        original="Incomplete body.", final=final, start=start, end=end
    )
    admitted = AppResolvedStatements.from_pipeline_payload(
        {
            "statements": [
                {
                    **_statement(text=final, provenance=provenance),
                    "markdown_start_offset": start,
                    "markdown_end_offset": end,
                }
            ]
        }
    )

    assert admitted.as_dict()["statements"][0]["body_repair"] == provenance
    row = admitted.statement_rows()[0]
    assert row.body_repair is not None
    with pytest.raises(FrozenInstanceError):
        row.body_repair.final_ocr_body = "changed"  # type: ignore[misc]
    draft = build_statement_row_drafts(
        StatementIndexInput(app_resolved_statements=admitted, ocr_markdown=markdown)
    )[0]
    assert draft.statement_text_origin == "ocr"
    assert draft.body_repair is not None
    assert draft.body_repair.to_payload() == provenance


def test_best_effort_tex_origin_survives_index_admission_and_serialization() -> None:
    authored = (
        "Every compact metric space admits one finite epsilon net and every "
        "sequence has a convergent subsequence in the space."
    )
    tex_body = authored.replace("epsilon net and", r"epsilon net \unknown{} and")
    partial = "Every compact metric space admits one finite epsilon net"
    statement = tex_statement(0, tex_body, statement_type="lemma", display_number="1")
    reconciliation = reconcile_statements(
        [llm_statement(partial, 0, statement_type="Lemma", author_label="1")],
        markdown_text=partial,
        tex_result=replace(
            tex_result((statement,)),
            statement_display_projections={
                statement.tex_id: TexStatementDisplayProjection(
                    "best_effort",
                    tex_body,
                    diagnostics=(
                        TexDisplayDiagnostic(
                            "unsupported_command",
                            r"unsupported text command \unknown",
                        ),
                    ),
                )
            },
        ),
        llm_spans={0: (0, len(partial))},
    )
    pipeline_statement = dict(reconciliation.statements[0])
    pipeline_statement["statement_text_origin"] = reconciliation.statement_text_origins[
        0
    ]
    admitted = AppResolvedStatements.from_pipeline_payload(
        {"statements": [pipeline_statement]}
    )

    row = admitted.statement_rows()[0]
    assert (
        reconciliation.body_repair_decisions[0].tex_projection_status == "best_effort"
    )
    assert row.statement_text_origin == "tex"
    assert row.body_repair is None
    assert admitted.as_dict()["statements"][0]["statement_text_origin"] == "tex"
    assert admitted.as_dict()["statements"][0]["statement"] == tex_body
    [draft] = build_statement_row_drafts(
        StatementIndexInput(app_resolved_statements=admitted, ocr_markdown=partial)
    )
    assert draft.statement_text == tex_body
    assert draft.statement_text_origin == "tex"


@pytest.mark.parametrize(
    "mutate,origin,match",
    [
        (lambda payload: payload.update(outcome="legacy"), "ocr", "field vocabulary"),
        (lambda payload: payload.update(action="replace_from_tex"), "ocr", "action"),
        (
            lambda payload: payload.update(final_ocr_body="other"),
            "ocr",
            "span identity",
        ),
        (lambda payload: None, "llm", "only valid for OCR-origin"),
    ],
)
def test_body_repair_admission_rejects_legacy_partial_or_non_ocr_payloads(
    mutate,
    origin: str,
    match: str,
) -> None:
    final = "Complete OCR body."
    payload = _payload(original="Incomplete.", final=final, start=0, end=len(final))
    mutate(payload)
    with pytest.raises(StatementIndexContractError, match=match):
        AppResolvedStatements.from_pipeline_payload(
            {"statements": [_statement(text=final, provenance=payload, origin=origin)]}
        )


def test_source_recovered_ocr_row_needs_no_body_repair_provenance() -> None:
    admitted = AppResolvedStatements.from_pipeline_payload(
        {"statements": [_statement(text="OCR body.", provenance=None)]}
    )
    assert admitted.statement_rows()[0].body_repair is None


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("linker_version", "statement-linker-v0", "linker_version is not current"),
        (
            "repair_version",
            "statement-body-ocr-repair-v0",
            "repair_version is not current",
        ),
    ],
)
def test_body_repair_admission_rejects_non_current_production_versions(
    field: str,
    value: str,
    match: str,
) -> None:
    final = "Complete OCR body."
    provenance = _payload(original="Incomplete.", final=final, start=0, end=len(final))
    provenance[field] = value

    with pytest.raises(StatementIndexContractError, match=match):
        AppResolvedStatements.from_pipeline_payload(
            {"statements": [_statement(text=final, provenance=provenance)]}
        )


def test_body_repair_admission_rejects_missing_or_different_canonical_offsets() -> None:
    final = "Complete OCR body."
    provenance = _payload(original="Incomplete.", final=final, start=1, end=20)
    different_offsets = _statement(text=final, provenance=provenance)

    with pytest.raises(StatementIndexContractError, match="canonical statement"):
        AppResolvedStatements.from_pipeline_payload({"statements": [different_offsets]})

    missing_offsets = _statement(
        text=final,
        provenance=_payload(
            original="Incomplete.", final=final, start=0, end=len(final)
        ),
    )
    missing_offsets.pop("markdown_start_offset")
    missing_offsets.pop("markdown_end_offset")
    with pytest.raises(StatementIndexContractError, match="requires canonical OCR"):
        AppResolvedStatements.from_pipeline_payload({"statements": [missing_offsets]})


def test_body_repair_admission_rejects_unchanged_body_provenance() -> None:
    body = "Complete OCR body."
    provenance = _payload(original=body, final=body, start=0, end=len(body))

    with pytest.raises(StatementIndexContractError, match="changed whole body"):
        AppResolvedStatements.from_pipeline_payload(
            {"statements": [_statement(text=body, provenance=provenance)]}
        )


def test_body_repair_draft_rejects_final_body_outside_canonical_ocr_slice() -> None:
    final = "Complete OCR body."
    provenance = _payload(original="Incomplete.", final=final, start=0, end=len(final))
    admitted = AppResolvedStatements.from_pipeline_payload(
        {"statements": [_statement(text=final, provenance=provenance)]}
    )

    with pytest.raises(StatementIndexContractError, match="canonical OCR slice"):
        build_statement_row_drafts(
            StatementIndexInput(
                app_resolved_statements=admitted,
                ocr_markdown="Different OCR body!!",
            )
        )


@pytest.mark.asyncio
async def test_repository_round_trips_canonical_body_repair_payload(
    session_factory,
) -> None:
    final = "Complete OCR body."
    provenance = _payload(original="Incomplete.", final=final, start=0, end=len(final))
    admitted = AppResolvedStatements.from_pipeline_payload(
        {"statements": [_statement(text=final, provenance=provenance)]}
    )
    document_id = uuid4()

    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Body repair",
                original_filename="body-repair.pdf",
                file_size=1,
                checksum_sha256="a" * 64,
                status=DocumentStatus.statements_ready,
            )
        )
        session.add(
            DocumentArtifact(
                document_id=document_id,
                ocr_markdown=final,
                ocr_blocks_json=[],
            )
        )
        await session.flush()
        repository = StatementIndexRepository(session)
        await repository.replace_for_document(
            document_id=document_id,
            app_resolved_statements=admitted,
            ocr_markdown=final,
        )
        await session.commit()

    async with session_factory() as session:
        stored = await StatementIndexRepository(session).get_statement(
            document_id=document_id,
            statement_index=0,
        )
        assert stored is not None
        assert stored.body_repair_json == provenance
        record = serialize_statement_index_record(stored)

    assert record.statement_text_origin == "ocr"
    assert record.body_repair == provenance


@pytest.mark.asyncio
async def test_repository_round_trips_tex_origin_without_ocr_repair_provenance(
    session_factory,
) -> None:
    tex_text = r"Every compact metric space admits a finite $\varepsilon$-net."
    ocr_markdown = "Every compact metric space admits a finite epsilon net."
    admitted = AppResolvedStatements.from_pipeline_payload(
        {"statements": [_statement(text=tex_text, provenance=None, origin="tex")]}
    )
    document_id = uuid4()

    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="TeX statement origin",
                original_filename="tex-statement.pdf",
                file_size=1,
                checksum_sha256="b" * 64,
                status=DocumentStatus.statements_ready,
            )
        )
        session.add(
            DocumentArtifact(
                document_id=document_id,
                ocr_markdown=ocr_markdown,
                ocr_blocks_json=[],
            )
        )
        await session.flush()
        repository = StatementIndexRepository(session)
        await repository.replace_for_document(
            document_id=document_id,
            app_resolved_statements=admitted,
            ocr_markdown=ocr_markdown,
        )
        await session.commit()

    async with session_factory() as session:
        stored = await StatementIndexRepository(session).get_statement(
            document_id=document_id,
            statement_index=0,
        )
        assert stored is not None
        assert stored.statement_text_origin == "tex"
        assert stored.statement_text == tex_text
        assert stored.body_repair_json is None
        record = serialize_statement_index_record(stored)

    assert record.statement_text_origin == "tex"
    assert record.statement_text == tex_text
    assert record.body_repair is None
