from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

from alembic import command
import pytest
from sqlalchemy import inspect, text

from app.statement_index.location_evidence import (
    StatementLocationEvidence,
    StatementLocationEvidencePayload,
)
from tests.app.db.migration_test_support import migration_database


def _v4_atom(
    *,
    source_kind: str,
    start: int,
    end: int,
    canonical: bool = False,
    source_order: int = 0,
    anomalies: list[str] | None = None,
    tie_count: int = 1,
    candidate_truncated: bool = False,
    pdf_regions: list[dict[str, object]] | None = None,
    line_regions: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    return {
        "source_kind": source_kind,
        "span": {"start_offset": start, "end_offset": end},
        "method": "exact_raw" if canonical else "weak_interval",
        "boundary_evidence": {
            "start": "raw_exact" if canonical else "matched_interval",
            "end": "raw_exact" if canonical else "matched_interval",
        },
        "canonical": canonical,
        "fragment_shape": None if canonical else "internal",
        "source_order": source_order,
        "anomalies": anomalies or [],
        "tie_count": tie_count,
        "candidate_truncated": candidate_truncated,
        "atomic_chunk_protection": (
            not anomalies and tie_count <= 1 and not candidate_truncated
        ),
        "pdf_regions": pdf_regions or [],
        "line_regions": line_regions or [],
    }


def _v4(*atoms: dict[str, object]) -> dict[str, object]:
    return {
        "schema_version": "statement-location-v4",
        "policy_id": "statement-location-ordered-v1",
        "atoms": list(atoms),
    }


def _seed_document(connection: Any, *, document_id: str) -> None:
    connection.execute(
        text(
            """
            INSERT INTO documents (
                id, pipeline_generation_id, title, original_filename,
                file_size, checksum_sha256, status
            ) VALUES (
                :id, :generation_id, 'Location migration', 'paper.pdf', 10,
                :checksum, 'statements_ready'
            )
            """
        ),
        {
            "id": document_id,
            "generation_id": uuid4().hex,
            "checksum": "c" * 64,
        },
    )


def _json_value(value: object) -> object:
    return json.loads(value) if isinstance(value, str) else value


def _assert_v5_round_trip(value: object) -> None:
    assert isinstance(value, dict)
    evidence = StatementLocationEvidence.from_canonical_payload(
        cast(StatementLocationEvidencePayload, value)
    )
    assert evidence.to_payload() == value


def test_statement_location_evidence_migration_is_nullable_and_reversible(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "statement-location-evidence.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, "0045_harden_statement_identity")
        document_id = uuid4().hex
        statement_id = uuid4().hex
        with engine.begin() as connection:
            connection.execute(
                text(
                    """
                    INSERT INTO documents (
                        id, title, original_filename, file_size,
                        checksum_sha256, status
                    ) VALUES (
                        :document_id, 'Location migration', 'paper.pdf', 10,
                        :checksum, 'statements_ready'
                    )
                    """
                ),
                {"document_id": document_id, "checksum": "b" * 64},
            )
            connection.execute(
                text(
                    """
                    INSERT INTO document_statements (
                        id, document_id, statement_index, statement_type,
                        system_number, statement_text
                    ) VALUES (
                        :statement_id, :document_id, 0, 'Lemma', '1', 'Legacy.'
                    )
                    """
                ),
                {"statement_id": statement_id, "document_id": document_id},
            )

        command.upgrade(config, "0046_statement_location")
        columns = {
            column["name"]: column
            for column in inspect(engine).get_columns("document_statements")
        }
        assert columns["statement_location_json"]["nullable"] is True
        assert columns["proof_location_json"]["nullable"] is True
        with engine.connect() as connection:
            row = connection.execute(
                text(
                    """
                    SELECT statement_location_json, proof_location_json
                    FROM document_statements WHERE id = :statement_id
                    """
                ),
                {"statement_id": statement_id},
            ).one()
        assert row == (None, None)

        command.downgrade(config, "0045_harden_statement_identity")
        downgraded = {
            column["name"]
            for column in inspect(engine).get_columns("document_statements")
        }
        assert "statement_location_json" not in downgraded
        assert "proof_location_json" not in downgraded


def test_v4_locations_migrate_to_coarse_v5_without_widening_or_losing_geometry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "statement-location-v5.sqlite3",
    ) as (_, config, engine):
        # Revision 0068 adds a PostgreSQL-only ALTER constraint.  The focused
        # SQLite migration harness follows the established post-0068 pattern.
        command.upgrade(config, "0067_stable_thread_anchor")
        command.stamp(config, "0068_statement_extraction_lease")
        command.upgrade(config, "0075_index_wikipedia")
        document_id = uuid4().hex
        canonical_id = uuid4().hex
        islands_id = uuid4().hex
        empty_id = uuid4().hex
        partial_geometry_id = uuid4().hex
        null_id = uuid4().hex
        statement_geometry = json.dumps(
            [{"page_index": 8, "bbox_2d": [0.0, 0.0, 8.0, 8.0]}]
        )
        proof_geometry = json.dumps(
            [{"page_index": 9, "bbox_2d": [1.0, 1.0, 9.0, 9.0]}]
        )
        canonical_statement = _v4(
            _v4_atom(
                source_kind="statement",
                start=10,
                end=40,
                canonical=True,
                pdf_regions=[{"page_index": 1, "bbox_2d": [1.0, 2.0, 3.0, 4.0]}],
            ),
            _v4_atom(
                source_kind="statement",
                start=12,
                end=18,
                source_order=1,
                line_regions=[
                    {
                        "page_index": 1,
                        "bbox_2d": [1.0, 2.0, 3.0, 4.0],
                        "global_line_index": 7,
                    }
                ],
            ),
            _v4_atom(
                source_kind="statement",
                start=24,
                end=30,
                source_order=2,
                pdf_regions=[{"page_index": 2, "bbox_2d": [5.0, 6.0, 7.0, 8.0]}],
            ),
        )
        canonical_proof = _v4(
            _v4_atom(
                source_kind="proof",
                start=50,
                end=80,
                canonical=True,
            )
        )
        best_effort = _v4(
            _v4_atom(
                source_kind="statement",
                start=100,
                end=108,
                source_order=4,
                pdf_regions=[{"page_index": 3, "bbox_2d": [0.0, 1.0, 2.0, 3.0]}],
            ),
            _v4_atom(
                source_kind="statement",
                start=130,
                end=138,
                source_order=5,
                line_regions=[
                    {
                        "page_index": 4,
                        "bbox_2d": [1.0, 2.0, 3.0, 4.0],
                        "global_line_index": 12,
                    }
                ],
            ),
            _v4_atom(
                source_kind="statement",
                start=115,
                end=120,
                source_order=6,
                anomalies=["structural_page_gap"],
                pdf_regions=[{"page_index": 9, "bbox_2d": [0.0, 0.0, 1.0, 1.0]}],
            ),
        )
        partial_geometry = _v4(
            _v4_atom(
                source_kind="statement",
                start=200,
                end=260,
                canonical=True,
            ),
            _v4_atom(
                source_kind="statement",
                start=210,
                end=220,
                source_order=1,
                pdf_regions=[{"page_index": 5, "bbox_2d": [0.0, 1.0, 2.0, 3.0]}],
            ),
            _v4_atom(
                source_kind="statement",
                start=240,
                end=250,
                source_order=2,
                line_regions=[
                    {
                        "page_index": 6,
                        "bbox_2d": [4.0, 5.0, 6.0, 7.0],
                        "global_line_index": 18,
                    }
                ],
            ),
        )
        with engine.begin() as connection:
            _seed_document(connection, document_id=document_id)
            connection.execute(
                text(
                    """
                    INSERT INTO document_statements (
                        id, document_id, statement_index, statement_type,
                        system_number, statement_text, proof_text,
                        markdown_start_offset, markdown_end_offset,
                        markdown_start_line, markdown_end_line,
                        proof_markdown_start_offset, proof_markdown_end_offset,
                        proof_markdown_start_line, proof_markdown_end_line,
                        pdf_regions_json, proof_pdf_regions_json,
                        statement_location_json,
                        proof_location_json
                    ) VALUES (
                        :id, :document_id, 0, 'Lemma', '1', 'Canonical.', 'Proof.',
                        10, 40, 1, 1, 50, 80, 2, 2,
                        :row_geometry, :proof_row_geometry,
                        :statement_location, :proof_location
                    )
                    """
                ),
                {
                    "id": canonical_id,
                    "document_id": document_id,
                    "row_geometry": statement_geometry,
                    "proof_row_geometry": proof_geometry,
                    "statement_location": json.dumps(canonical_statement),
                    "proof_location": json.dumps(canonical_proof),
                },
            )
            connection.execute(
                text(
                    """
                    INSERT INTO document_statements (
                        id, document_id, statement_index, statement_type,
                        system_number, statement_text, statement_location_json
                    ) VALUES (
                        :id, :document_id, 1, 'Lemma', '2', 'Islands.', :location
                    )
                    """
                ),
                {
                    "id": islands_id,
                    "document_id": document_id,
                    "location": json.dumps(best_effort),
                },
            )
            connection.execute(
                text(
                    """
                    INSERT INTO document_statements (
                        id, document_id, statement_index, statement_type,
                        system_number, statement_text, statement_location_json
                    ) VALUES (
                        :id, :document_id, 2, 'Lemma', '3', 'Empty.', :location
                    )
                    """
                ),
                {
                    "id": empty_id,
                    "document_id": document_id,
                    "location": json.dumps(_v4()),
                },
            )
            connection.execute(
                text(
                    """
                    INSERT INTO document_statements (
                        id, document_id, statement_index, statement_type,
                        system_number, statement_text,
                        markdown_start_offset, markdown_end_offset,
                        markdown_start_line, markdown_end_line,
                        statement_location_json
                    ) VALUES (
                        :id, :document_id, 3, 'Lemma', '4', 'Partial geometry.',
                        200, 260, 7, 8, :location
                    )
                    """
                ),
                {
                    "id": partial_geometry_id,
                    "document_id": document_id,
                    "location": json.dumps(partial_geometry),
                },
            )
            connection.execute(
                text(
                    """
                    INSERT INTO document_statements (
                        id, document_id, statement_index, statement_type,
                        system_number, statement_text
                    ) VALUES (
                        :id, :document_id, 4, 'Lemma', '5', 'Null locations.'
                    )
                    """
                ),
                {"id": null_id, "document_id": document_id},
            )

        command.upgrade(config, "0076_statement_location_v5")

        with engine.connect() as connection:
            canonical_row = connection.execute(
                text(
                    """
                    SELECT statement_location_json, proof_location_json,
                           statement_text, proof_text,
                           markdown_start_offset, markdown_end_offset,
                           proof_markdown_start_offset,
                           proof_markdown_end_offset,
                           pdf_regions_json, proof_pdf_regions_json
                    FROM document_statements WHERE id = :id
                    """
                ),
                {"id": canonical_id},
            ).one()
            islands_payload = _json_value(
                connection.scalar(
                    text(
                        "SELECT statement_location_json FROM document_statements "
                        "WHERE id = :id"
                    ),
                    {"id": islands_id},
                )
            )
            empty_payload = _json_value(
                connection.scalar(
                    text(
                        "SELECT statement_location_json FROM document_statements "
                        "WHERE id = :id"
                    ),
                    {"id": empty_id},
                )
            )
            partial_geometry_payload = _json_value(
                connection.scalar(
                    text(
                        "SELECT statement_location_json FROM document_statements "
                        "WHERE id = :id"
                    ),
                    {"id": partial_geometry_id},
                )
            )
            null_locations = connection.execute(
                text(
                    """
                    SELECT statement_location_json, proof_location_json
                    FROM document_statements WHERE id = :id
                    """
                ),
                {"id": null_id},
            ).one()

        statement_payload = _json_value(canonical_row.statement_location_json)
        proof_payload = _json_value(canonical_row.proof_location_json)
        assert isinstance(statement_payload, dict)
        assert statement_payload["schema_version"] == "statement-location-v5"
        assert statement_payload["text_locations"] == [
            {
                "source_kind": "statement",
                "span": {"start_offset": 10, "end_offset": 40},
                "role": "canonical",
                "source_order": 0,
                "navigation": True,
                "atomic_chunk_protection": True,
            }
        ]
        assert [item["span"] for item in statement_payload["geometry_slices"]] == [
            {"start_offset": 10, "end_offset": 40},
            {"start_offset": 12, "end_offset": 18},
            {"start_offset": 24, "end_offset": 30},
        ]
        assert (
            statement_payload["geometry_slices"][1]["line_regions"][0][
                "global_line_index"
            ]
            == 7
        )
        assert proof_payload == {
            "schema_version": "statement-location-v5",
            "text_locations": [
                {
                    "source_kind": "proof",
                    "span": {"start_offset": 50, "end_offset": 80},
                    "role": "canonical",
                    "source_order": 0,
                    "navigation": True,
                    "atomic_chunk_protection": True,
                }
            ],
            "geometry_slices": [],
        }
        assert isinstance(islands_payload, dict)
        assert [item["span"] for item in islands_payload["text_locations"]] == [
            {"start_offset": 100, "end_offset": 108},
            {"start_offset": 130, "end_offset": 138},
        ]
        assert [
            item["atomic_chunk_protection"]
            for item in islands_payload["text_locations"]
        ] == [True, True]
        assert [
            item["text_location_index"] for item in islands_payload["geometry_slices"]
        ] == [0, 1]
        assert [item["span"] for item in islands_payload["geometry_slices"]] == [
            {"start_offset": 100, "end_offset": 108},
            {"start_offset": 130, "end_offset": 138},
        ]
        assert empty_payload == {
            "schema_version": "statement-location-v5",
            "text_locations": [],
            "geometry_slices": [],
        }
        assert isinstance(partial_geometry_payload, dict)
        assert [
            item["span"] for item in partial_geometry_payload["geometry_slices"]
        ] == [
            {"start_offset": 210, "end_offset": 220},
            {"start_offset": 240, "end_offset": 250},
        ]
        assert {"start_offset": 200, "end_offset": 260} not in [
            item["span"] for item in partial_geometry_payload["geometry_slices"]
        ]
        assert null_locations == (None, None)
        for payload in (
            statement_payload,
            proof_payload,
            islands_payload,
            empty_payload,
            partial_geometry_payload,
        ):
            _assert_v5_round_trip(payload)
        assert canonical_row.statement_text == "Canonical."
        assert canonical_row.proof_text == "Proof."
        assert canonical_row.markdown_start_offset == 10
        assert canonical_row.markdown_end_offset == 40
        assert canonical_row.proof_markdown_start_offset == 50
        assert canonical_row.proof_markdown_end_offset == 80
        assert _json_value(canonical_row.pdf_regions_json) == json.loads(
            statement_geometry
        )
        assert _json_value(canonical_row.proof_pdf_regions_json) == json.loads(
            proof_geometry
        )

        command.downgrade(config, "0075_index_wikipedia")
        with engine.connect() as connection:
            downgraded = connection.execute(
                text(
                    """
                    SELECT statement_location_json, proof_location_json,
                           statement_text, proof_text,
                           markdown_start_offset, markdown_end_offset,
                           proof_markdown_start_offset,
                           proof_markdown_end_offset,
                           pdf_regions_json, proof_pdf_regions_json
                    FROM document_statements WHERE id = :id
                    """
                ),
                {"id": canonical_id},
            ).one()
        assert downgraded.statement_location_json is None
        assert downgraded.proof_location_json is None
        assert downgraded.statement_text == "Canonical."
        assert downgraded.proof_text == "Proof."
        assert downgraded.markdown_start_offset == 10
        assert downgraded.markdown_end_offset == 40
        assert downgraded.proof_markdown_start_offset == 50
        assert downgraded.proof_markdown_end_offset == 80
        assert _json_value(downgraded.pdf_regions_json) == json.loads(
            statement_geometry
        )
        assert _json_value(downgraded.proof_pdf_regions_json) == json.loads(
            proof_geometry
        )


def test_v4_migration_rejects_malformed_payload_before_any_row_is_written(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "statement-location-v5-malformed.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, "0067_stable_thread_anchor")
        command.stamp(config, "0068_statement_extraction_lease")
        command.upgrade(config, "0075_index_wikipedia")
        document_id = uuid4().hex
        valid_id = uuid4().hex
        invalid_id = uuid4().hex
        valid = _v4(_v4_atom(source_kind="statement", start=1, end=4))
        invalid = _v4(_v4_atom(source_kind="proof", start=5, end=9))
        with engine.begin() as connection:
            _seed_document(connection, document_id=document_id)
            for statement_id, index, payload in (
                (valid_id, 0, valid),
                (invalid_id, 1, invalid),
            ):
                connection.execute(
                    text(
                        """
                        INSERT INTO document_statements (
                            id, document_id, statement_index, statement_type,
                            system_number, statement_text, statement_location_json
                        ) VALUES (
                            :id, :document_id, :statement_index, 'Lemma',
                            :system_number, 'Legacy.', :location
                        )
                        """
                    ),
                    {
                        "id": statement_id,
                        "document_id": document_id,
                        "statement_index": index,
                        "system_number": str(index + 1),
                        "location": json.dumps(payload),
                    },
                )

        with pytest.raises(RuntimeError, match="source_kind disagrees"):
            command.upgrade(config, "0076_statement_location_v5")

        with engine.connect() as connection:
            stored = connection.scalar(
                text(
                    "SELECT statement_location_json FROM document_statements "
                    "WHERE id = :id"
                ),
                {"id": valid_id},
            )
        assert _json_value(stored) == valid
