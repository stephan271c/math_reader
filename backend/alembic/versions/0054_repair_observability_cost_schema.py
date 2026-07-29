"""repair observability cost schema drift

Revision ID: 0054_repair_observability_cost
Revises: 0053_rag_indexing_authority
"""

from __future__ import annotations

from typing import Any

from alembic import op
import sqlalchemy as sa


revision = "0054_repair_observability_cost"
down_revision = "0053_rag_indexing_authority"
branch_labels = None
depends_on = None


_TABLE_NAME = "llm_usage_events"
_COST_TYPE = sa.Numeric(18, 8)
_CURRENCY_TYPE = sa.String(length=3)


def upgrade() -> None:
    bind = op.get_bind()
    columns = _columns_by_name(bind)
    has_cost = "cost" in columns
    has_cost_usd = "cost_usd" in columns
    has_currency = "currency" in columns

    if has_cost and has_cost_usd:
        _fail("both cost and cost_usd exist; refusing to choose or discard data")
    if not has_cost and not has_cost_usd:
        _fail("neither cost nor cost_usd exists; no cost column can be repaired")

    if has_cost:
        if has_currency:
            _fail("currency exists alongside canonical cost")
        _validate_nullable_cost(columns["cost"], name="cost")
        return

    if not has_currency:
        _fail("cost_usd exists without the required legacy currency column")

    _validate_nullable_cost(columns["cost_usd"], name="cost_usd")
    _validate_legacy_currency(columns["currency"])
    invalid_currency_row = bind.execute(
        sa.text(
            "SELECT currency FROM llm_usage_events "
            "WHERE currency IS NULL OR currency <> 'USD' LIMIT 1"
        )
    ).first()
    if invalid_currency_row is not None:
        invalid_currency = invalid_currency_row[0]
        _fail(
            "legacy currency contains a non-USD value "
            f"({invalid_currency!r}); refusing to erase currency meaning"
        )

    with op.batch_alter_table(_TABLE_NAME) as batch_op:
        batch_op.alter_column(
            "cost_usd",
            new_column_name="cost",
            existing_type=_COST_TYPE,
            existing_nullable=True,
        )
        batch_op.drop_column("currency")


def downgrade() -> None:
    bind = op.get_bind()
    columns = _columns_by_name(bind)
    has_cost = "cost" in columns
    has_cost_usd = "cost_usd" in columns
    has_currency = "currency" in columns

    if has_cost and has_cost_usd:
        _fail("both cost and cost_usd exist; refusing to downgrade ambiguous data")
    if not has_cost:
        _fail("canonical cost column is missing; downgrade cannot preserve costs")
    if has_cost_usd:
        _fail("cost_usd already exists; downgrade cannot rename cost safely")
    if has_currency:
        _fail("currency already exists alongside canonical cost")
    _validate_nullable_cost(columns["cost"], name="cost")

    with op.batch_alter_table(_TABLE_NAME) as batch_op:
        batch_op.alter_column(
            "cost",
            new_column_name="cost_usd",
            existing_type=_COST_TYPE,
            existing_nullable=True,
        )
        batch_op.add_column(
            sa.Column(
                "currency",
                _CURRENCY_TYPE,
                nullable=True,
                server_default="USD",
            )
        )

    bind.execute(
        sa.text("UPDATE llm_usage_events SET currency = 'USD' WHERE currency IS NULL")
    )
    with op.batch_alter_table(_TABLE_NAME) as batch_op:
        batch_op.alter_column(
            "currency",
            existing_type=_CURRENCY_TYPE,
            nullable=False,
            existing_server_default="USD",
        )


def _columns_by_name(bind: Any) -> dict[str, dict[str, Any]]:
    inspector = sa.inspect(bind)
    if _TABLE_NAME not in inspector.get_table_names():
        _fail(f"required table {_TABLE_NAME} does not exist")
    return {
        str(column["name"]): column for column in inspector.get_columns(_TABLE_NAME)
    }


def _validate_nullable_cost(column: dict[str, Any], *, name: str) -> None:
    column_type = column["type"]
    if not (
        isinstance(column_type, sa.Numeric)
        and column_type.precision == 18
        and column_type.scale == 8
    ):
        _fail(
            f"{name} must be NUMERIC(18, 8), found {column_type}; "
            "automatic conversion could lose cost data"
        )
    if column.get("nullable") is not True:
        _fail(f"{name} must be nullable to match the observability cost contract")


def _validate_legacy_currency(column: dict[str, Any]) -> None:
    column_type = column["type"]
    if not (isinstance(column_type, sa.String) and column_type.length == 3):
        _fail(f"currency must be VARCHAR(3), found {column_type}")
    if column.get("nullable") is not False:
        _fail("legacy currency must be non-nullable")
    if not _is_usd_default(column.get("default")):
        _fail("legacy currency must have the historical USD server default")


def _is_usd_default(default: object) -> bool:
    if default is None:
        return False
    value = str(default).strip()
    while value.startswith("(") and value.endswith(")"):
        value = value[1:-1].strip()
    value = value.split("::", maxsplit=1)[0].strip().strip("'\"")
    return value == "USD"


def _fail(detail: str) -> None:
    raise RuntimeError(f"0054 observability cost schema repair failed: {detail}")
