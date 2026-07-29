"""add and backfill human-owned turn context snapshots

Revision ID: 0049_human_turn_context
Revises: 0048_chat_thread_creation
"""

from collections import Counter, defaultdict
import math
from typing import Annotated, Any, Literal, Self
from uuid import UUID

from alembic import op
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_serializer,
    model_validator,
)
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "0049_human_turn_context"
down_revision = "0048_chat_thread_creation"
branch_labels = None
depends_on = None

_EVENT_ORDER = {
    "project_document_added": 0,
    "project_document_changed": 1,
    "reading_position": 2,
    "mentioned_statements": 3,
    "active_selections": 4,
}
_CANONICAL_EVENT_BY_STORED_EVENT = {
    **{event: event for event in _EVENT_ORDER},
    # The ordered-collections refactor renamed this persisted event without a
    # data migration. Preserve the already-rendered bytes and source selection
    # on the human message while treating the legacy sidecar as canonical.
    "active_selection": "active_selections",
}
StrictInt = Annotated[int, Field(strict=True)]
NonNegativeInt = Annotated[int, Field(strict=True, ge=0)]
StrictString = Annotated[str, Field(strict=True)]


# These migration-local DTOs freeze only the JSON shapes consumed by 0049. In
# particular, selection models ignore unknown nested keys because migration
# 0047 intentionally retained them, while the V1 projection emits known keys.
class _LegacySelectionModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


class _SelectionRect(_LegacySelectionModel):
    x0: float
    y0: float
    x1: float
    y1: float

    @field_validator("x0", "y0", "x1", "y1", mode="before")
    @classmethod
    def validate_coordinate(cls, value: object) -> object:
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(float(value))
        ):
            raise ValueError("selection coordinates must be finite numbers")
        return value

    @model_validator(mode="after")
    def validate_area(self) -> Self:
        if self.x1 <= self.x0 or self.y1 <= self.y0:
            raise ValueError("selection rectangles must have positive area")
        return self


class _SelectionPage(_LegacySelectionModel):
    page_index: NonNegativeInt
    rects: tuple[_SelectionRect, ...] = Field(min_length=1)


class _SelectionOffset(_LegacySelectionModel):
    start: NonNegativeInt | None
    end: NonNegativeInt | None

    @model_validator(mode="after")
    def validate_range(self) -> Self:
        if self.start is None and self.end is None:
            return self
        if self.start is None or self.end is None or self.end <= self.start:
            raise ValueError("selection offsets must satisfy start < end")
        return self

    @model_serializer
    def serialize(self) -> dict[str, int | None]:
        return {"start": self.start, "end": self.end}


class _SelectionMarkdownLocation(_LegacySelectionModel):
    start_line: StrictInt | None = None
    end_line: StrictInt | None = None
    start_offset: StrictInt | None = None
    end_offset: StrictInt | None = None

    @model_serializer
    def serialize(self) -> dict[str, int | None]:
        return {
            "start_line": self.start_line,
            "end_line": self.end_line,
            "start_offset": self.start_offset,
            "end_offset": self.end_offset,
        }


class _SelectionStatementLabel(_LegacySelectionModel):
    kind: StrictString
    type: StrictString
    label: StrictString


class _SelectionStatement(_LegacySelectionModel):
    statement_index: StrictInt
    name: StrictString
    statement_type: StrictString | None = None
    author_label: StrictString | None = None
    system_number: StrictString | None = None
    labels: tuple[_SelectionStatementLabel, ...] | None = None
    references: tuple[StrictInt, ...] | None = None
    used_by: tuple[StrictInt, ...] | None = None
    reference_names: tuple[StrictString, ...] | None = None
    used_by_names: tuple[StrictString, ...] | None = None
    matched_parts: tuple[StrictString, ...] | None = None
    coverage: float | None = None
    markdown_location: _SelectionMarkdownLocation | None = None
    proof_markdown_location: _SelectionMarkdownLocation | None = None

    @field_validator("coverage", mode="before")
    @classmethod
    def validate_coverage(cls, value: object) -> object:
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int | float)
        ):
            raise ValueError("selection statement coverage must be numeric")
        return value


class _SelectionExpansion(_LegacySelectionModel):
    original_offsets: _SelectionOffset
    expanded_offsets: _SelectionOffset
    threshold: float
    expanded_statement_indices: tuple[NonNegativeInt, ...]
    expanded_statement_names: tuple[StrictString, ...] | None = None

    @field_validator("threshold", mode="before")
    @classmethod
    def validate_threshold(cls, value: object) -> object:
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(float(value))
        ):
            raise ValueError("selection expansion threshold must be finite")
        return value


class _Selection(_LegacySelectionModel):
    document_id: UUID
    pages: tuple[_SelectionPage, ...] = Field(min_length=1)
    text: StrictString
    document_title: StrictString | None = None
    raw_pdf_text: StrictString | None = None
    source_offsets: _SelectionOffset | None = None
    sentence_indices: tuple[NonNegativeInt, ...] | None = None
    statements: tuple[_SelectionStatement, ...] | None = None
    selection_expansion: _SelectionExpansion | None = None


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _ProjectSnapshot(_FrozenModel):
    id: StrictString
    title: StrictString
    status: StrictString
    checksum_sha256: StrictString | None
    source_pdf_sha256: StrictString | None
    ocr_markdown_sha256: StrictString | None
    ocr_blocks_sha256: StrictString | None


class _ProjectEvent(_FrozenModel):
    snapshot: _ProjectSnapshot
    model_status: Literal[
        "no_ocr_markdown",
        "ocr_markdown_no_rag_chunks",
        "fully_indexed",
    ]


class _MentionedStatement(_FrozenModel):
    statement_index: StrictInt
    name: StrictString
    reference_names: tuple[StrictString, ...]
    used_by_names: tuple[StrictString, ...]
    markdown_start_line: StrictInt | None
    markdown_end_line: StrictInt | None
    proof_markdown_start_line: StrictInt | None
    proof_markdown_end_line: StrictInt | None


class _MentionedStatements(_FrozenModel):
    document_id: StrictString
    document_title: StrictString
    mentioned_statements: tuple[_MentionedStatement, ...] = Field(min_length=1)


class _CurrentPdfWindow(_FrozenModel):
    start_line: Annotated[int, Field(strict=True, ge=1)]
    end_line: Annotated[int, Field(strict=True, ge=1)]
    confidence: Literal["high", "medium"]

    @model_validator(mode="after")
    def validate_range(self) -> Self:
        if self.end_line < self.start_line:
            raise ValueError("current PDF markdown window is reversed")
        return self


class _CurrentPdfPage(_FrozenModel):
    page_index: NonNegativeInt
    markdown_window: _CurrentPdfWindow | None


class _CurrentPdf(_FrozenModel):
    name: StrictString | None
    document_id: StrictString | None
    page: _CurrentPdfPage | None

    @model_validator(mode="after")
    def validate_page_owner(self) -> Self:
        if self.page is not None and self.document_id is None:
            raise ValueError("current PDF page requires a document ID")
        return self


def _json_type(dialect_name: str) -> sa.types.TypeEngine[Any]:
    return postgresql.JSONB() if dialect_name == "postgresql" else sa.JSON()


def _messages(
    json_type: sa.types.TypeEngine[Any],
    *,
    include_turn_context: bool,
) -> sa.TableClause:
    columns = [
        sa.column("id", sa.Uuid()),
        sa.column("thread_id", sa.Uuid()),
        sa.column("role", sa.String(length=16)),
        sa.column("content", sa.Text()),
        sa.column("metadata_json", json_type),
        sa.column("turn_id", sa.Uuid()),
        sa.column("is_generated_context", sa.Boolean()),
        sa.column("context_event", sa.String(length=64)),
        sa.column("context_human_message_id", sa.Uuid()),
        sa.column("created_at", sa.DateTime(timezone=True)),
    ]
    if include_turn_context:
        columns.append(sa.column("turn_context_json", json_type))
    return sa.table("chat_messages", *columns)


def _human_selections(metadata: object) -> list[dict[str, Any]]:
    if metadata is None:
        return []
    if not isinstance(metadata, dict):
        raise TypeError("human metadata must be an object")
    raw = metadata.get("selections", [])
    if not isinstance(raw, list):
        raise TypeError("human selections must be an array")
    return [
        _Selection.model_validate(value).model_dump(mode="json", exclude_none=True)
        for value in raw
    ]


def _decode_sidecar(event: str, metadata: object) -> object:
    if not isinstance(metadata, dict):
        raise TypeError("generated context metadata must be an object")
    if event in {"project_document_added", "project_document_changed"}:
        if set(metadata) != {"project_document_events"}:
            raise TypeError("project document context has invalid keys")
        raw = metadata["project_document_events"]
        if not isinstance(raw, list) or not raw:
            raise TypeError("project document context must be non-empty")
        return [
            _ProjectEvent.model_validate(value).model_dump(mode="json") for value in raw
        ]
    if event == "mentioned_statements":
        return _MentionedStatements.model_validate(metadata).model_dump(mode="json")
    if event == "reading_position":
        if set(metadata) != {"current_pdf"}:
            raise TypeError("reading position context has invalid keys")
        return _CurrentPdf.model_validate(metadata["current_pdf"]).model_dump(
            mode="json"
        )
    raise TypeError(f"unsupported sidecar event {event!r}")


def _raise_anomalies(anomalies: list[str]) -> None:
    if anomalies:
        sample = "; ".join(anomalies[:25])
        raise RuntimeError(
            f"turn-context backfill preflight found {len(anomalies)} anomalies: {sample}"
        )


def upgrade() -> None:
    bind = op.get_bind()
    json_type = _json_type(bind.dialect.name)
    columns = {
        column["name"] for column in sa.inspect(bind).get_columns("chat_messages")
    }
    has_turn_context = "turn_context_json" in columns
    # SQLite can retain this column after an interrupted Alembic run. Reading it
    # when present lets the same revision validate and finish missing rows.
    messages = _messages(json_type, include_turn_context=has_turn_context)
    rows = list(
        bind.execute(
            sa.select(messages).order_by(
                messages.c.thread_id, messages.c.created_at, messages.c.id
            )
        ).mappings()
    )
    humans = {
        row["id"]: row
        for row in rows
        if row["role"] == "human" and row["is_generated_context"] is False
    }
    generated = [
        row
        for row in rows
        if row["is_generated_context"] is True or row["role"] == "context"
    ]
    anomalies: list[str] = []
    sidecars_by_human: dict[object, list[dict[str, Any]]] = defaultdict(list)
    canonical_events_by_message: dict[object, str] = {}
    for row in generated:
        message_id = row["id"]
        owner_id = row["context_human_message_id"]
        owner = humans.get(owner_id)
        canonical_event = _CANONICAL_EVENT_BY_STORED_EVENT.get(row["context_event"])
        if row["role"] != "context" or row["is_generated_context"] is not True:
            anomalies.append(f"message={message_id} field=generated_role")
        elif owner is None:
            anomalies.append(f"message={message_id} owner={owner_id} field=owner")
        elif owner["thread_id"] != row["thread_id"]:
            anomalies.append(f"message={message_id} owner={owner_id} field=thread_id")
        elif owner["turn_id"] is None or owner["turn_id"] != row["turn_id"]:
            anomalies.append(f"message={message_id} owner={owner_id} field=turn_id")
        elif canonical_event is None:
            anomalies.append(f"message={message_id} field=context_event")
        else:
            canonical_events_by_message[message_id] = canonical_event
            sidecars_by_human[owner_id].append(row)

    decoded_by_human: dict[object, dict[str, object]] = {}
    for human_id, sidecars in sidecars_by_human.items():
        counts = Counter(canonical_events_by_message[row["id"]] for row in sidecars)
        for event, count in counts.items():
            if count > 1:
                anomalies.append(
                    f"human={human_id} field=context_event event={event} count={count}"
                )
        decoded: dict[str, object] = {}
        for row in sidecars:
            event = canonical_events_by_message[row["id"]]
            if event == "active_selections":
                continue
            try:
                decoded[event] = _decode_sidecar(event, row["metadata_json"])
            except (TypeError, ValueError) as exc:
                anomalies.append(
                    f"message={row['id']} field=metadata_json error={type(exc).__name__}"
                )
        decoded_by_human[human_id] = decoded

    selections_by_human: dict[object, list[dict[str, Any]]] = {}
    for human_id, human in humans.items():
        try:
            selections_by_human[human_id] = _human_selections(human["metadata_json"])
        except (TypeError, ValueError) as exc:
            anomalies.append(
                f"human={human_id} field=metadata_json.selections error={type(exc).__name__}"
            )
    _raise_anomalies(anomalies)

    eligible = populated = empty = consumed = already_valid = 0
    updates: list[tuple[object, dict[str, Any]]] = []
    humans_by_thread: dict[object, list[dict[str, Any]]] = defaultdict(list)
    for human in humans.values():
        humans_by_thread[human["thread_id"]].append(human)
    for thread_humans in humans_by_thread.values():
        last_announced: object = None
        for human in sorted(
            thread_humans, key=lambda row: (row["created_at"], str(row["id"]))
        ):
            eligible += 1
            human_id = human["id"]
            sidecars = sorted(
                sidecars_by_human.get(human_id, []),
                key=lambda row: (
                    _EVENT_ORDER[canonical_events_by_message[row["id"]]],
                    str(row["id"]),
                ),
            )
            decoded = decoded_by_human.get(human_id, {})
            emitted = decoded.get("reading_position")
            if emitted is not None:
                last_announced = emitted
            snapshot = {
                "version": 1,
                "frozen_model_context": "\n\n".join(row["content"] for row in sidecars),
                "selections": selections_by_human[human_id],
                "project_documents_added": decoded.get("project_document_added", []),
                "project_documents_changed": decoded.get(
                    "project_document_changed", []
                ),
                "mentioned_statements": decoded.get("mentioned_statements"),
                "emitted_reading_position": emitted,
                "last_announced_reading_position": last_announced,
            }
            existing = human["turn_context_json"] if has_turn_context else None
            if existing is None:
                updates.append((human_id, snapshot))
            elif existing == snapshot:
                # Exact equality to the freshly validated frozen projection is
                # both validation and conflict detection; no runtime codec is needed.
                already_valid += 1
            else:
                anomalies.append(
                    f"human={human_id} field=turn_context_json malformed_or_conflicting"
                )
            populated += bool(sidecars)
            empty += not sidecars
            consumed += len(sidecars)
    _raise_anomalies(anomalies)

    if not has_turn_context:
        op.add_column(
            "chat_messages", sa.Column("turn_context_json", json_type, nullable=True)
        )
    messages_with_context = _messages(json_type, include_turn_context=True)
    for human_id, snapshot in updates:
        result = bind.execute(
            messages_with_context.update()
            .where(
                messages_with_context.c.id == human_id,
                messages_with_context.c.turn_context_json.is_(None),
            )
            .values(turn_context_json=snapshot)
        )
        if result.rowcount != 1:
            raise RuntimeError(
                f"turn-context backfill could not populate human={human_id}"
            )

    print(
        "turn-context backfill: "
        f"eligible_humans={eligible} populated_snapshots={populated} "
        f"empty_snapshots={empty} consumed_sidecars={consumed} "
        f"already_valid={already_valid} anomalies=0"
    )


def downgrade() -> None:
    op.drop_column("chat_messages", "turn_context_json")
