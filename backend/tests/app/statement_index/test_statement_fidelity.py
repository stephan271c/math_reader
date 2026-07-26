from __future__ import annotations

from copy import deepcopy
from typing import cast
from uuid import uuid4

import pytest

from app.documents.enums import DocumentStatus
from app.documents.models import Document
import app.statement_index.repository as statement_index_repository
from app.statement_index.contracts import (
    StatementIndexContractError,
    StatementIndexStorageInvariantError,
)
from app.statement_index.models import DocumentStatement
from app.statement_index.repository import (
    StatementIndexRepository,
    serialize_statement_index_record,
)
from app.statement_index.sanitization import (
    AppResolvedStatements,
    StatementFidelityProvenance,
    admit_statement_fidelity_payload,
)
from doc_processing.reconciliation.contracts import StatementTextOrigin


def _fidelity_payload(action: str) -> tuple[dict[str, object], str, str]:
    outcome_by_action = {
        "keep_llm": "equivalent",
        "replace_from_ocr": "llm_incomplete_ocr_complete",
        "replace_from_tex": "ocr_incomplete_tex_complete",
        "abstain": "ambiguous",
    }
    origin_by_action = {
        "keep_llm": "llm",
        "replace_from_ocr": "ocr",
        "replace_from_tex": "tex",
        "abstain": "llm",
    }
    final_text_by_action = {
        "keep_llm": "LLM statement kept.",
        "replace_from_ocr": "OCR canonical statement.",
        "replace_from_tex": "TeX canonical statement.",
        "abstain": "Ambiguous LLM statement kept.",
    }
    payload: dict[str, object] = {
        "schema_version": 1,
        "outcome": outcome_by_action[action],
        "action": action,
        "reason_codes": [f"{action}_reason"],
        "tex_statement_id": f"statement:{action}",
        "tex_source_tree_hash": "source-tree-v1",
    }
    if action in {"replace_from_ocr", "replace_from_tex"}:
        payload["original_statement_text"] = "Original LLM statement."
    if action == "replace_from_ocr":
        payload["visible_ocr_spans"] = [{"start_offset": 0, "end_offset": 24}]
    return payload, final_text_by_action[action], origin_by_action[action]


@pytest.mark.parametrize(
    ("payload", "final_text", "origin", "match"),
    [
        (
            {
                **_fidelity_payload("keep_llm")[0],
                "unexpected": True,
            },
            _fidelity_payload("keep_llm")[1],
            "llm",
            "field vocabulary",
        ),
        (
            {
                **_fidelity_payload("keep_llm")[0],
                "outcome": "ambiguous",
            },
            _fidelity_payload("keep_llm")[1],
            "llm",
            "incompatible",
        ),
        (
            _fidelity_payload("replace_from_tex")[0],
            _fidelity_payload("replace_from_tex")[1],
            "llm",
            "statement_text_origin",
        ),
        (
            {
                **_fidelity_payload("replace_from_tex")[0],
                "original_statement_text": _fidelity_payload("replace_from_tex")[1],
            },
            _fidelity_payload("replace_from_tex")[1],
            "tex",
            "must change",
        ),
        (
            {
                key: value
                for key, value in _fidelity_payload("replace_from_ocr")[0].items()
                if key != "visible_ocr_spans"
            },
            _fidelity_payload("replace_from_ocr")[1],
            "ocr",
            "OCR evidence span",
        ),
    ],
)
def test_raw_fidelity_admission_rejects_semantic_contract_violations(
    payload: dict[str, object],
    final_text: str,
    origin: str,
    match: str,
) -> None:
    with pytest.raises(StatementIndexContractError, match=match):
        admit_statement_fidelity_payload(
            payload,
            final_statement_text=final_text,
            statement_text_origin=cast(StatementTextOrigin, origin),
            statement_index=7,
        )


async def test_every_fidelity_action_round_trips_admission_storage_and_hydration(
    session_factory,
) -> None:
    document_id = uuid4()
    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Fidelity",
                original_filename="fidelity.pdf",
                file_size=8,
                checksum_sha256="f" * 64,
                status=DocumentStatus.statements_ready,
            )
        )
        await session.commit()

    actions = ("keep_llm", "replace_from_ocr", "replace_from_tex", "abstain")
    statements: list[dict[str, object]] = []
    admitted_payloads: list[dict[str, object]] = []
    for index, action in enumerate(actions):
        fidelity, final_text, origin = _fidelity_payload(action)
        statement: dict[str, object] = {
            "index": index,
            "type": "Lemma",
            "author_label": str(index + 1),
            "system_number": str(index + 1),
            "statement": final_text,
            "statement_text_origin": origin,
            "fidelity": fidelity,
        }
        if action == "replace_from_ocr":
            statement.update(
                {
                    "markdown_start_offset": 0,
                    "markdown_end_offset": len(final_text),
                }
            )
        statements.append(statement)
        admitted_payloads.append(deepcopy(fidelity))

    admitted = AppResolvedStatements.from_pipeline_payload({"statements": statements})
    async with session_factory() as session:
        repository = StatementIndexRepository(session)
        await repository.replace_for_document(
            document_id=document_id,
            app_resolved_statements=admitted,
            ocr_markdown="OCR canonical statement.",
        )
        await session.commit()

    async with session_factory() as session:
        records = await StatementIndexRepository(
            session
        ).list_document_statement_records(document_id=document_id)

    assert [record.statement.fidelity for record in records] == admitted_payloads


def _stored_statement(fidelity_json: object) -> DocumentStatement:
    statement = DocumentStatement(
        id=uuid4(),
        document_id=uuid4(),
        statement_index=5,
        statement_type="Lemma",
        author_label="5",
        system_number="5",
        statement_text="Canonical statement.",
        statement_text_origin="llm",
        fidelity_json=fidelity_json,
        page_indices_json=[],
        pdf_regions_json=[],
        line_regions_json=[],
        proof_page_indices_json=[],
        proof_pdf_regions_json=[],
        proof_line_regions_json=[],
        equations=[],
        references=[],
        used_by=[],
    )
    statement.labels = []
    return statement


@pytest.mark.parametrize(
    "fidelity_json",
    [
        {**_fidelity_payload("keep_llm")[0], "schema_version": 999},
        {**_fidelity_payload("keep_llm")[0], "reason_codes": "not-a-list"},
        {**_fidelity_payload("keep_llm")[0], "outcome": "unknown"},
        {**_fidelity_payload("keep_llm")[0], "action": "unknown"},
        {
            **_fidelity_payload("keep_llm")[0],
            "original_statement_text": None,
        },
        {**_fidelity_payload("keep_llm")[0], "renderer_version": None},
    ],
)
def test_canonical_fidelity_decode_failures_retain_repository_context(
    fidelity_json: dict[str, object],
) -> None:
    statement = _stored_statement(fidelity_json)

    with pytest.raises(StatementIndexStorageInvariantError) as exc_info:
        serialize_statement_index_record(statement)

    message = str(exc_info.value)
    assert str(statement.document_id) in message
    assert "statement_index=5" in message


def test_repository_read_path_uses_canonical_fidelity_hydration_codec(
    monkeypatch,
) -> None:
    payload, _, _ = _fidelity_payload("keep_llm")
    hydrated = StatementFidelityProvenance(
        outcome="equivalent",
        action="keep_llm",
        reason_codes=("codec-used",),
        tex_statement_id="statement:codec",
        tex_source_tree_hash="source-tree-codec",
    )
    calls: list[object] = []

    def hydrate(value: object) -> StatementFidelityProvenance:
        calls.append(value)
        return hydrated

    monkeypatch.setattr(
        statement_index_repository,
        "hydrate_statement_fidelity_from_canonical_payload",
        hydrate,
    )

    record = serialize_statement_index_record(_stored_statement(payload))

    assert calls == [payload]
    assert record.fidelity == hydrated.to_payload()
