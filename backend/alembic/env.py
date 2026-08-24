from __future__ import annotations

from logging.config import fileConfig

from alembic import context
from sqlalchemy import (
    Column,
    Enum,
    MetaData,
    PrimaryKeyConstraint,
    String,
    Table,
    engine_from_config,
    inspect,
    pool,
    text,
)
from sqlalchemy.dialects import postgresql
from sqlalchemy.engine import Connection, make_url

import app.db.models  # noqa: F401
from app.core.config import get_settings
from app.db.base import Base
from app.db.schema_ownership import SHARED_SCHEMA_TABLES
from app.db.types import NulStrippingJSON

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)

config.set_main_option("sqlalchemy.url", get_settings().alembic_database_url)
target_metadata = Base.metadata

ALEMBIC_VERSION_COLUMN_LENGTH = 255


def ensure_repository_width_version_table(connection: Connection) -> None:
    """Create or widen Alembic's table for this repository's revision IDs."""

    if connection.dialect.name != "postgresql":
        raise RuntimeError("Math Reader migrations require PostgreSQL.")

    metadata = MetaData()
    Table(
        "alembic_version",
        metadata,
        Column(
            "version_num",
            String(length=ALEMBIC_VERSION_COLUMN_LENGTH),
            nullable=False,
        ),
        PrimaryKeyConstraint("version_num", name="alembic_version_pkc"),
    )
    metadata.create_all(connection)

    version_column = next(
        column
        for column in inspect(connection).get_columns("alembic_version")
        if column["name"] == "version_num"
    )
    current_length = getattr(version_column["type"], "length", None)
    if current_length is not None and current_length < ALEMBIC_VERSION_COLUMN_LENGTH:
        connection.execute(
            text(
                "ALTER TABLE alembic_version ALTER COLUMN version_num TYPE VARCHAR(255)"
            )
        )


def compare_type(
    migration_context,
    inspected_column,
    metadata_column,
    inspected_type,
    metadata_type,
):
    del migration_context, inspected_column, metadata_column
    if (
        isinstance(metadata_type, Enum)
        and metadata_type.native_enum is False
        and isinstance(inspected_type, String)
    ):
        return False
    if isinstance(metadata_type, NulStrippingJSON):
        return not isinstance(inspected_type, postgresql.JSONB)
    return None


def include_object(object_, name, type_, reflected, compare_to):
    del object_
    if type_ == "table" and reflected and compare_to is None:
        return name not in SHARED_SCHEMA_TABLES
    return True


def run_migrations_offline() -> None:
    url = config.get_main_option("sqlalchemy.url")
    if make_url(url).get_backend_name() != "postgresql":
        raise RuntimeError("Math Reader migrations require PostgreSQL.")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=compare_type,
        include_object=include_object,
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        with connection.begin():
            ensure_repository_width_version_table(connection)
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=compare_type,
            include_object=include_object,
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
