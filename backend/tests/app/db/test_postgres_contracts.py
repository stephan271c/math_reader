from __future__ import annotations

import asyncio
import hashlib
from uuid import uuid4

import pytest
import sqlalchemy as sa
from pgvector.sqlalchemy import Vector
from sqlalchemy import MetaData, Table, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.arxiv.models import ArxivDocumentSource
from app.db.types import (
    NulStrippingIntegerList,
    NulStrippingJSON,
    NulStrippingString,
    NulStrippingStringList,
    NulStrippingText,
)
from app.documents.enums import DocumentStatus
from app.documents.models import Document
from app.observability.contracts import CorrelationSnapshot, DiagnosticEvent
from app.observability.diagnostics import DiagnosticRecorder
from app.observability.models import ObservabilityEvent
from app.projects.models import Project
from doc_processing.arxiv import ArxivSourceMagicType
from tests.safety import test_settings as make_test_settings


pytestmark = pytest.mark.postgres


async def test_postgres_contract_proves_dialect_extension_and_declared_indexes(
    postgres_database,
) -> None:
    async with postgres_database.engine.connect() as connection:
        dialect = connection.dialect.name
        vector_version = (
            await connection.execute(
                text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            )
        ).scalar_one()
        pg_textsearch_version = (
            await connection.execute(
                text(
                    "SELECT extversion FROM pg_extension "
                    "WHERE extname = 'pg_textsearch'"
                )
            )
        ).scalar_one()
        preload_setting = (
            await connection.execute(
                text("SELECT current_setting('shared_preload_libraries')")
            )
        ).scalar_one()
        indexes = set(
            (
                await connection.execute(
                    text(
                        "SELECT indexname FROM pg_indexes "
                        "WHERE schemaname = :schema_name"
                    ),
                    {"schema_name": postgres_database.schema},
                )
            ).scalars()
        )

    assert dialect == "postgresql"
    assert vector_version
    assert pg_textsearch_version == "1.3.1"
    assert "pg_textsearch" in {
        library.strip() for library in preload_setting.split(",")
    }
    assert "ix_document_chunks_embedding_hnsw_ip" in indexes
    assert "ix_document_chunks_search_text_english_bm25" in indexes
    assert "ix_document_chunks_search_text_english_gin" not in indexes


async def test_postgres_types_round_trip_nul_jsonb_arrays_uuid_and_vector(
    postgres_database,
) -> None:
    metadata = MetaData()
    contracts = Table(
        "postgres_type_contracts",
        metadata,
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("name", NulStrippingString(255), nullable=False),
        sa.Column("body", NulStrippingText(), nullable=False),
        sa.Column("payload_json", NulStrippingJSON(), nullable=False),
        sa.Column("labels", NulStrippingStringList(), nullable=False),
        sa.Column("positions", NulStrippingIntegerList(), nullable=False),
        sa.Column("embedding", Vector(3), nullable=False),
    )
    async with postgres_database.engine.begin() as connection:
        await connection.run_sync(metadata.create_all)

    row_id = uuid4()
    async with postgres_database.engine.begin() as connection:
        await connection.execute(
            contracts.insert().values(
                id=row_id,
                name="na\x00me",
                body="bo\x00dy",
                payload_json={"bad\x00key": ["va\x00lue", {"nested": "x\x00y"}]},
                labels=["a\x00b", "c"],
                positions=[1, 3],
                embedding=[0.25, 0.5, 0.75],
            )
        )

    async with postgres_database.engine.connect() as connection:
        row = (await connection.execute(select(contracts))).mappings().one()
        type_names = (
            await connection.execute(
                text(
                    "SELECT pg_typeof(payload_json)::text, "
                    "pg_typeof(labels)::text, pg_typeof(positions)::text, "
                    "pg_typeof(embedding)::text FROM postgres_type_contracts"
                )
            )
        ).one()

    assert row["id"] == row_id
    assert row["name"] == "name"
    assert row["body"] == "body"
    assert row["payload_json"] == {"badkey": ["value", {"nested": "xy"}]}
    assert row["labels"] == ["ab", "c"]
    assert row["positions"] == [1, 3]
    assert list(row["embedding"]) == pytest.approx([0.25, 0.5, 0.75])
    assert tuple(type_names) == ("jsonb", "text[]", "integer[]", "vector")


async def test_arxiv_source_magic_is_native_enum_and_round_trips(
    postgres_database,
    postgres_session_factory,
) -> None:
    async with postgres_database.engine.connect() as connection:
        column_type = (
            await connection.execute(
                text(
                    "SELECT data_type, udt_name FROM information_schema.columns "
                    "WHERE table_schema = :schema_name "
                    "AND table_name = 'arxiv_document_sources' "
                    "AND column_name = 'source_magic_type'"
                ),
                {"schema_name": postgres_database.schema},
            )
        ).one()
        labels = tuple(
            (
                await connection.execute(
                    text(
                        "SELECT e.enumlabel FROM pg_type AS t "
                        "JOIN pg_enum AS e ON e.enumtypid = t.oid "
                        "JOIN pg_namespace AS n ON n.oid = t.typnamespace "
                        "WHERE n.nspname = :schema_name "
                        "AND t.typname = 'arxiv_source_magic_type' "
                        "ORDER BY e.enumsortorder"
                    ),
                    {"schema_name": postgres_database.schema},
                )
            ).scalars()
        )

    assert column_type == ("USER-DEFINED", "arxiv_source_magic_type")
    assert labels == tuple(member.value for member in ArxivSourceMagicType)

    document_id = uuid4()
    payload = b"native enum source"
    async with postgres_session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Native source enum",
                original_filename="native-enum.pdf",
                file_size=1,
                checksum_sha256="a" * 64,
                status=DocumentStatus.uploaded,
            )
        )
        await session.flush()
        session.add(
            ArxivDocumentSource(
                document_id=document_id,
                base_id="2012.34567",
                requested_version=None,
                resolved_arxiv_id="2012.34567v2",
                resolved_version=2,
                abstract_url="https://arxiv.org/abs/2012.34567v2",
                pdf_url="https://arxiv.org/pdf/2012.34567v2.pdf",
                source_url="https://arxiv.org/e-print/2012.34567v2",
                metadata_title="Native enum",
                license_uri=None,
                source_fetch_status="downloaded",
                source_fetch_diagnostic="source_downloaded",
                source_archive=payload,
                source_size=len(payload),
                source_magic_type=ArxivSourceMagicType.gzip_tar,
                source_sha256=hashlib.sha256(payload).hexdigest(),
            )
        )
        await session.commit()
        session.expire_all()

        persisted = await session.get(ArxivDocumentSource, document_id)

    assert persisted is not None
    assert persisted.source_magic_type is ArxivSourceMagicType.gzip_tar


async def test_production_commit_is_rolled_back_by_outer_test_transaction(
    postgres_database,
) -> None:
    connection = await postgres_database.engine.connect()
    outer = await connection.begin()
    factory = async_sessionmaker(
        bind=connection,
        expire_on_commit=False,
        join_transaction_mode="create_savepoint",
    )
    project_id = uuid4()
    try:
        async with factory() as session:
            session.add(Project(id=project_id, name="committed inside savepoint"))
            await session.commit()
        assert (
            await connection.scalar(
                select(sa.func.count())
                .select_from(Project)
                .where(Project.id == project_id)
            )
        ) == 1
    finally:
        await outer.rollback()
        await connection.close()

    async with postgres_database.engine.connect() as independent:
        assert (
            await independent.scalar(
                select(sa.func.count())
                .select_from(Project)
                .where(Project.id == project_id)
            )
        ) == 0


async def test_observability_savepoint_failure_preserves_domain_transaction(
    monkeypatch: pytest.MonkeyPatch,
    postgres_session_factory,
) -> None:
    project_id = uuid4()

    def invalid_diagnostic_row(*_args, **_kwargs) -> Project:
        return Project(id=uuid4(), name=None)  # type: ignore[arg-type]

    monkeypatch.setattr(
        "app.observability.diagnostics._event_row",
        invalid_diagnostic_row,
    )
    recorder = DiagnosticRecorder(
        postgres_session_factory,
        make_test_settings(diagnostic_event_persistence_enabled=True),
    )

    async with postgres_session_factory() as session:
        session.add(Project(id=project_id, name="domain transaction survives"))
        await session.flush()
        await recorder.record_in_session(
            session=session,
            event=DiagnosticEvent(
                event_name="test.savepoint",
                message="this insert fails inside the savepoint",
                correlation=CorrelationSnapshot(project_id=project_id),
            ),
        )
        await session.commit()

    async with postgres_session_factory() as verification_session:
        assert await verification_session.get(Project, project_id) is not None
        assert (
            await verification_session.scalar(
                select(sa.func.count()).select_from(ObservabilityEvent)
            )
        ) == 0


async def test_independent_sessions_coordinate_unique_admission_without_sleeps(
    postgres_database,
) -> None:
    owner_flushed = asyncio.Event()
    contender_attempting = asyncio.Event()
    owner_id = uuid4()
    contender_id = uuid4()

    async def own_admission() -> str:
        async with AsyncSession(postgres_database.engine) as session:
            session.add(Project(id=owner_id, name="one admitted project"))
            await session.flush()
            owner_flushed.set()
            await contender_attempting.wait()
            await session.commit()
            return "admitted"

    async def contend_for_admission() -> str:
        await owner_flushed.wait()
        async with AsyncSession(postgres_database.engine) as session:
            session.add(Project(id=contender_id, name="one admitted project"))
            contender_attempting.set()
            try:
                await session.flush()
                await session.commit()
            except IntegrityError:
                await session.rollback()
                return "rejected"
            return "admitted"

    assert await asyncio.gather(own_admission(), contend_for_admission()) == [
        "admitted",
        "rejected",
    ]

    async with postgres_database.engine.connect() as connection:
        count = await connection.scalar(
            select(sa.func.count())
            .select_from(Project)
            .where(Project.name == "one admitted project")
        )
    assert count == 1
