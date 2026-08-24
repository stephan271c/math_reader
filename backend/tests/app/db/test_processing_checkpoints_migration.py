from __future__ import annotations

from datetime import UTC, datetime

import sqlalchemy as sa

from doc_processing.extraction.contracts import ExtractionConfig
from doc_processing.extraction.extraction_runner import build_extraction_run_key
from doc_processing.llm_io.jobs import load_prompt_file
from tests.app.db.migration_test_support import load_migration_module


def test_legacy_checkpoint_promotion_reconstructs_exact_active_run_key() -> None:
    module = load_migration_module("0085_processing_checkpoints.py")
    markdown = "# Document\n\nTheorem text."
    config = {
        "ocr_markdown": markdown,
        "provider": "openrouter",
        "model": "provider/model-a",
        "base_url": "https://provider.test/v1",
        "chunk_limit": 12_000,
        "reasoning_effort": "medium",
    }

    migrated = module._legacy_run_key_for_config(config)  # noqa: SLF001
    runtime = build_extraction_run_key(
        markdown_text=markdown,
        chunk_limit=12_000,
        system_prompt=load_prompt_file(ExtractionConfig().prompt_file),
        config=ExtractionConfig(
            provider="llm",
            custom_llm_provider="openrouter",
            model="provider/model-a",
            base_url="https://provider.test/v1",
            reasoning_effort="medium",
        ),
    )

    assert migrated == runtime


def test_legacy_checkpoint_promotion_discards_ambiguous_run_keys() -> None:
    module = load_migration_module("0085_processing_checkpoints.py")

    assert module._unambiguous_run_keys(  # noqa: SLF001
        {
            "compatible": {"run-a"},
            "ambiguous": {"run-a", "run-b"},
            "missing": set(),
        }
    ) == {"compatible": "run-a"}


def test_legacy_checkpoint_promotion_admits_one_unambiguous_environment_run() -> None:
    module = load_migration_module("0085_processing_checkpoints.py")
    metadata = sa.MetaData()
    documents = sa.Table(
        "documents",
        metadata,
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("status", sa.String(), nullable=False),
    )
    artifacts = sa.Table(
        "document_artifacts",
        metadata,
        sa.Column("document_id", sa.String(), primary_key=True),
        sa.Column("ocr_markdown", sa.Text()),
    )
    configs = sa.Table(
        "extraction_pipeline_configs",
        metadata,
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("document_id", sa.String(), nullable=False),
        sa.Column("provider", sa.String(), nullable=False),
        sa.Column("model", sa.String(), nullable=False),
        sa.Column("base_url", sa.String(), nullable=False),
        sa.Column("chunk_limit", sa.Integer(), nullable=False),
        sa.Column("reasoning_effort", sa.String()),
        sa.Column("consumed_at", sa.DateTime(timezone=True)),
    )
    parts = sa.Table(
        "document_statement_extraction_parts",
        metadata,
        sa.Column("document_id", sa.String(), nullable=False),
        sa.Column("run_key", sa.String(64), nullable=False),
    )
    engine = sa.create_engine("sqlite://")
    metadata.create_all(engine)
    now = datetime.now(UTC)
    with engine.begin() as connection:
        connection.execute(
            documents.insert(),
            [
                {"id": "single", "status": "statements_pending"},
                {"id": "ambiguous", "status": "statements_pending"},
                {"id": "environment", "status": "statements_pending"},
                {
                    "id": "environment-ambiguous",
                    "status": "statements_pending",
                },
                {"id": "inactive-environment", "status": "indexed"},
            ],
        )
        connection.execute(
            artifacts.insert(),
            [
                {"document_id": "single", "ocr_markdown": "Single markdown"},
                {
                    "document_id": "ambiguous",
                    "ocr_markdown": "Ambiguous markdown",
                },
                {"document_id": "environment", "ocr_markdown": "Environment"},
                {
                    "document_id": "environment-ambiguous",
                    "ocr_markdown": "Environment ambiguous",
                },
                {
                    "document_id": "inactive-environment",
                    "ocr_markdown": "Inactive",
                },
            ],
        )
        connection.execute(
            configs.insert(),
            [
                {
                    "id": "single-consumed",
                    "document_id": "single",
                    "provider": "openai",
                    "model": "model-a",
                    "base_url": "https://provider.test/v1",
                    "chunk_limit": 12_000,
                    "reasoning_effort": None,
                    "consumed_at": now,
                },
                {
                    "id": "single-unconsumed",
                    "document_id": "single",
                    "provider": "openai",
                    "model": "ignored-model",
                    "base_url": "https://provider.test/v1",
                    "chunk_limit": 12_000,
                    "reasoning_effort": None,
                    "consumed_at": None,
                },
                {
                    "id": "ambiguous-a",
                    "document_id": "ambiguous",
                    "provider": "openai",
                    "model": "model-a",
                    "base_url": "https://provider.test/v1",
                    "chunk_limit": 12_000,
                    "reasoning_effort": None,
                    "consumed_at": now,
                },
                {
                    "id": "ambiguous-b",
                    "document_id": "ambiguous",
                    "provider": "openai",
                    "model": "model-b",
                    "base_url": "https://provider.test/v1",
                    "chunk_limit": 12_000,
                    "reasoning_effort": None,
                    "consumed_at": now,
                },
            ],
        )
        connection.execute(
            parts.insert(),
            [
                {"document_id": "single", "run_key": "f" * 64},
                {"document_id": "environment", "run_key": "a" * 64},
                {"document_id": "environment", "run_key": "a" * 64},
                {
                    "document_id": "environment-ambiguous",
                    "run_key": "a" * 64,
                },
                {
                    "document_id": "environment-ambiguous",
                    "run_key": "b" * 64,
                },
                {"document_id": "inactive-environment", "run_key": "c" * 64},
            ],
        )

        compatible = module._compatible_active_run_keys(  # noqa: SLF001
            connection,
            documents=documents,
            artifacts=artifacts,
            configs=configs,
            parts=parts,
        )

    assert set(compatible) == {"single", "environment"}
    assert compatible["environment"] == "a" * 64


def test_legacy_tex_promotion_requires_resumable_statement_work() -> None:
    module = load_migration_module("0085_processing_checkpoints.py")
    metadata = sa.MetaData()
    documents = sa.Table(
        "documents",
        metadata,
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("pipeline_generation_id", sa.String(), nullable=False),
        sa.Column("status", sa.String(), nullable=False),
    )
    sources = sa.Table(
        "arxiv_document_sources",
        metadata,
        sa.Column("document_id", sa.String(), primary_key=True),
        sa.Column("source_archive", sa.LargeBinary()),
        sa.Column("source_magic_type", sa.String()),
        sa.Column("source_sha256", sa.String()),
    )
    checkpoints = sa.Table(
        "document_tex_source_checkpoints",
        metadata,
        sa.Column("document_id", sa.String(), primary_key=True),
        sa.Column("pipeline_generation_id", sa.String(), primary_key=True),
        sa.Column("input_fingerprint", sa.String(64), nullable=False),
        sa.Column("source_archive", sa.LargeBinary(), nullable=False),
        sa.Column("source_magic_type", sa.String(), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
    )
    engine = sa.create_engine("sqlite://")
    metadata.create_all(engine)
    statuses = {
        "ocr-pending": "ocr_pending",
        "ocr-ready": "ocr_ready",
        "statement-pending": "statements_pending",
        "statement-failed": "statement_failed",
        "indexed": "indexed",
    }
    with engine.begin() as connection:
        connection.execute(
            documents.insert(),
            [
                {
                    "id": document_id,
                    "pipeline_generation_id": f"generation-{document_id}",
                    "status": status,
                }
                for document_id, status in statuses.items()
            ],
        )
        connection.execute(
            sources.insert(),
            [
                {
                    "document_id": document_id,
                    "source_archive": f"source-{document_id}".encode(),
                    "source_magic_type": "tex",
                    "source_sha256": None,
                }
                for document_id in statuses
            ],
        )

        module._copy_active_tex_inputs(  # noqa: SLF001
            connection,
            expires_at=datetime.now(UTC),
        )

        promoted = set(
            connection.execute(
                sa.select(
                    checkpoints.c.document_id,
                    checkpoints.c.pipeline_generation_id,
                )
            ).all()
        )

    assert promoted == {
        ("statement-pending", "generation-statement-pending"),
        ("statement-failed", "generation-statement-failed"),
    }
