from __future__ import annotations

from alembic.migration import MigrationContext
from alembic.operations import Operations
import sqlalchemy as sa

from tests.app.db.migration_test_support import load_migration_module


def test_projection_invalidation_migration_forces_one_proven_full_reconciliation() -> (
    None
):
    metadata = sa.MetaData()
    states = sa.Table(
        "external_source_sync_states",
        metadata,
        sa.Column("source", sa.String(32), primary_key=True),
        sa.Column("upstream_commit", sa.String(256)),
        sa.Column("next_run_at", sa.DateTime(timezone=True)),
        sa.Column("lease_token", sa.Uuid()),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True)),
        sa.Column("last_error_code", sa.String(64)),
    )
    sa.Table(
        "external_source_documents",
        metadata,
        sa.Column("id", sa.Uuid(), primary_key=True),
    )
    engine = sa.create_engine("sqlite://")
    metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(
            states.insert().values(source="nlab", upstream_commit="a" * 40)
        )
        module = load_migration_module(
            "0091_external_source_projection_invalidation.py"
        )
        module.op = Operations(MigrationContext.configure(connection))
        module.upgrade()

        migrated = connection.execute(
            sa.text(
                "SELECT upstream_commit, completed_index_fingerprint, "
                "reconciliation_incomplete, next_run_at "
                "FROM external_source_sync_states WHERE source = 'nlab'"
            )
        ).one()
        assert migrated.upstream_commit == "a" * 40
        assert migrated.completed_index_fingerprint is None
        assert migrated.reconciliation_incomplete
        assert migrated.next_run_at is not None
        assert {
            "external_source_catalog_identities",
            "external_source_resolution_dependencies",
            "external_source_projection_stale",
            "external_source_projection_generations",
        }.issubset(sa.inspect(connection).get_table_names())
