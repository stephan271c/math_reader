from __future__ import annotations

from logging.config import fileConfig

from alembic import context
from sqlalchemy import Enum, JSON, String, engine_from_config, pool
from sqlalchemy.dialects import postgresql

import app.db.models  # noqa: F401
from app.core.config import get_settings
from app.db.base import Base
from app.db.types import NulStrippingJSON

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)

config.set_main_option("sqlalchemy.url", get_settings().alembic_database_url)
target_metadata = Base.metadata

EXTERNAL_TABLES = {
    "checkpoint_blobs",
    "checkpoint_migrations",
    "checkpoint_writes",
    "checkpoints",
}


def compare_type(
    migration_context,
    inspected_column,
    metadata_column,
    inspected_type,
    metadata_type,
):
    del inspected_column, metadata_column
    if (
        isinstance(metadata_type, Enum)
        and metadata_type.native_enum is False
        and isinstance(inspected_type, String)
    ):
        return False
    if isinstance(metadata_type, NulStrippingJSON):
        if migration_context.dialect.name == "postgresql":
            return not isinstance(inspected_type, postgresql.JSONB)
        return not isinstance(inspected_type, JSON)
    return None


def include_object(object_, name, type_, reflected, compare_to):
    del object_
    if type_ == "table" and reflected and compare_to is None:
        return name not in EXTERNAL_TABLES
    return True


def run_migrations_offline() -> None:
    url = config.get_main_option("sqlalchemy.url")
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
