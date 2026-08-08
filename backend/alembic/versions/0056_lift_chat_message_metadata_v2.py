"""lift visible chat message metadata to schema version two

Revision ID: 0056_chat_metadata_v2
Revises: 0055_use_english_rag_fts
"""

from __future__ import annotations

from typing import Any
from alembic import op
from pydantic import ValidationError
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from app.chat.context.selection_types import (
    ChatSelectionDecodeError,
    chat_selections_from_storage_v1,
)


revision = "0056_chat_metadata_v2"
down_revision = "0055_use_english_rag_fts"
branch_labels = None
depends_on = None

_VERSION_KEY = "message_schema_version"
_SELECTION_KEYS = frozenset(
    {
        "document_id",
        "document_title",
        "pages",
        "text",
        "raw_pdf_text",
        "source_offsets",
        "sentence_indices",
        "statements",
        "selection_expansion",
    }
)
_PAGE_KEYS = frozenset({"page_index", "rects"})
_RECT_KEYS = frozenset({"x0", "y0", "x1", "y1"})
_OFFSET_KEYS = frozenset({"start", "end"})
_STATEMENT_KEYS = frozenset(
    {
        "statement_index",
        "name",
        "statement_type",
        "author_label",
        "system_number",
        "labels",
        "references",
        "used_by",
        "reference_names",
        "used_by_names",
        "matched_parts",
        "coverage",
        "markdown_location",
        "proof_markdown_location",
    }
)
_LABEL_KEYS = frozenset({"kind", "type", "label"})
_LOCATION_KEYS = frozenset({"start_line", "end_line", "start_offset", "end_offset"})
_EXPANSION_KEYS = frozenset(
    {
        "original_offsets",
        "expanded_offsets",
        "threshold",
        "expanded_statement_indices",
        "expanded_statement_names",
    }
)

# Supported V1 history was bounded from structural evidence on 2026-07-29.
# The retained revision-0056 database held two application-written selections:
# optional selection members were either omitted or non-null, while required
# offset/location members used their canonical nullable spelling. Checked-in
# stored-chat migration fixtures show the same boundary. Explicit-null optional
# members accepted speculatively by 0047 are therefore unsupported. The one
# observed assistant exception remains an omitted statement-search
# ``name_resolution``; assistant storage hydration intentionally preserves it.
# Because the retained database had already passed 0047, narrowing 0047 only
# clarifies fresh migration chains and does not claim to repair committed rows.


def _json_type(dialect_name: str) -> sa.types.TypeEngine[Any]:
    return postgresql.JSONB() if dialect_name == "postgresql" else sa.JSON()


def _messages(json_type: sa.types.TypeEngine[Any]) -> sa.TableClause:
    return sa.table(
        "chat_messages",
        sa.column("id", sa.Uuid()),
        sa.column("role", sa.String(length=16)),
        sa.column("metadata_json", json_type),
    )


def _object(value: object, *, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be a JSON object")
    return value


def _array(value: object, *, path: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"{path} must be a JSON array")
    return value


def _known_object(
    value: object,
    *,
    keys: frozenset[str],
    path: str,
) -> dict[str, Any]:
    return {key: item for key, item in _object(value, path=path).items() if key in keys}


def _normalize_offset(value: object, *, path: str) -> dict[str, Any]:
    return _known_object(value, keys=_OFFSET_KEYS, path=path)


def _normalize_location(value: object, *, path: str) -> dict[str, Any]:
    return _known_object(value, keys=_LOCATION_KEYS, path=path)


def _normalize_statement(value: object, *, path: str) -> dict[str, Any]:
    normalized = _known_object(value, keys=_STATEMENT_KEYS, path=path)
    if "labels" in normalized:
        normalized["labels"] = [
            _known_object(item, keys=_LABEL_KEYS, path=f"{path}.labels[{index}]")
            for index, item in enumerate(
                _array(normalized["labels"], path=f"{path}.labels")
            )
        ]
    for field in ("markdown_location", "proof_markdown_location"):
        if field in normalized:
            normalized[field] = _normalize_location(
                normalized[field],
                path=f"{path}.{field}",
            )
    return normalized


def _normalize_expansion(value: object, *, path: str) -> dict[str, Any]:
    normalized = _known_object(value, keys=_EXPANSION_KEYS, path=path)
    for field in ("original_offsets", "expanded_offsets"):
        if field in normalized:
            normalized[field] = _normalize_offset(
                normalized[field],
                path=f"{path}.{field}",
            )
    return normalized


def _normalize_selection(value: object, *, path: str) -> dict[str, Any]:
    normalized = _known_object(value, keys=_SELECTION_KEYS, path=path)
    if "pages" in normalized:
        pages: list[dict[str, Any]] = []
        for page_index, item in enumerate(
            _array(normalized["pages"], path=f"{path}.pages")
        ):
            page_path = f"{path}.pages[{page_index}]"
            page = _known_object(item, keys=_PAGE_KEYS, path=page_path)
            if "rects" in page:
                page["rects"] = [
                    _known_object(
                        rect,
                        keys=_RECT_KEYS,
                        path=f"{page_path}.rects[{rect_index}]",
                    )
                    for rect_index, rect in enumerate(
                        _array(page["rects"], path=f"{page_path}.rects")
                    )
                ]
            pages.append(page)
        normalized["pages"] = pages
    if "source_offsets" in normalized:
        normalized["source_offsets"] = _normalize_offset(
            normalized["source_offsets"],
            path=f"{path}.source_offsets",
        )
    if "statements" in normalized:
        normalized["statements"] = [
            _normalize_statement(item, path=f"{path}.statements[{index}]")
            for index, item in enumerate(
                _array(normalized["statements"], path=f"{path}.statements")
            )
        ]
    if "selection_expansion" in normalized:
        normalized["selection_expansion"] = _normalize_expansion(
            normalized["selection_expansion"],
            path=f"{path}.selection_expansion",
        )
    return normalized


def _normalize_human_v2(metadata: dict[str, Any]) -> dict[str, Any]:
    if "selections" not in metadata:
        raise ValueError("versioned human metadata has no selections")
    selections = [
        _normalize_selection(item, path=f"selections[{index}]")
        for index, item in enumerate(_array(metadata["selections"], path="selections"))
    ]
    chat_selections_from_storage_v1(
        selections,
        require_non_empty=True,
    )
    normalized = dict(metadata)
    normalized["selections"] = selections
    return normalized


def _validate_v1_assistant_semantics(metadata: dict[str, Any]) -> None:
    parts = metadata.get("ui_parts")
    if not isinstance(parts, list):
        return
    for index, part in enumerate(parts):
        if isinstance(part, dict) and part.get("type") in {"text", "reasoning"}:
            raise ValueError(
                f"ui_parts[{index}].type is not supported by schema version 1"
            )


_V2_ASSISTANT_PART_TYPES = frozenset(
    {
        "step-start",
        "tool-list_project_documents",
        "tool-retrieve_project_context",
        "tool-read_file",
        "tool-statement_search",
        "data-statement-search-source",
        "data-rag-sources",
    }
)


def _validate_v2_assistant_semantics(metadata: dict[str, Any]) -> None:
    """Validate the frozen schema-v2 boundary without importing live codecs."""

    if metadata.get(_VERSION_KEY) != 2:
        raise ValueError("message_schema_version must be the integer 2")
    for optional_name in ("empty_response", "citation_context", "canonical_checkpoint"):
        if optional_name in metadata and metadata[optional_name] is None:
            raise ValueError(f"{optional_name} must be omitted rather than null")
    if "empty_response" in metadata and metadata["empty_response"] is not True:
        raise ValueError("empty_response must be the boolean true")

    parts = metadata.get("ui_parts", ())
    if not isinstance(parts, list) or not parts:
        if parts != ():
            raise ValueError("ui_parts must be a non-empty JSON array")
        return
    for index, value in enumerate(parts):
        path = f"ui_parts.{index}"
        if not isinstance(value, dict):
            raise ValueError(f"{path}: validation error")
        part_type = value.get("type")
        if part_type not in _V2_ASSISTANT_PART_TYPES:
            raise ValueError(f"{path}: validation error")
        if part_type == "step-start":
            continue
        if part_type.startswith("data-"):
            if not isinstance(value.get("data"), dict):
                raise ValueError(f"{path}.data: validation error")
            if "id" in value and not isinstance(value["id"], str):
                raise ValueError(f"{path}.id: validation error")
            continue

        for field in ("toolCallId", "title", "state"):
            if not isinstance(value.get(field), str):
                raise ValueError(f"{path}.{field}: validation error")
        state = value["state"]
        if state not in {"input-available", "output-available", "output-error"}:
            raise ValueError(f"{path}.state: validation error")
        if not isinstance(value.get("input"), dict):
            raise ValueError(f"{path}.input: validation error")
        if state == "output-available" and "output" not in value:
            raise ValueError(f"{path}.output: validation error")
        if state == "output-error" and not isinstance(value.get("errorText"), str):
            raise ValueError(f"{path}.errorText: validation error")
        if part_type == "tool-statement_search" and state == "output-available":
            output = value["output"]
            if output is not None and not isinstance(output, dict):
                raise ValueError(f"{path}.output: validation error")
            if isinstance(output, dict) and not isinstance(
                output.get("equations"), list
            ):
                raise ValueError(f"{path}.output.equations: validation error")


def _safe_failure_detail(exc: BaseException) -> str:
    current: BaseException | None = exc
    while current is not None:
        if isinstance(current, ChatSelectionDecodeError) and current.path:
            path = ".".join(str(item) for item in current.path)
            return f"{path}: unsupported historical selection structure"
        if isinstance(current, ValidationError):
            error = current.errors(
                include_url=False,
                include_context=False,
                include_input=False,
            )[0]
            path = ".".join(str(item) for item in error["loc"])
            return f"{path}: validation error ({error['type']})"
        current = current.__cause__
    return str(exc)


def upgrade() -> None:
    bind = op.get_bind()
    messages = _messages(_json_type(bind.dialect.name))
    rows = list(
        bind.execute(
            sa.select(messages.c.id, messages.c.role, messages.c.metadata_json).where(
                messages.c.role.in_(("human", "ai"))
            )
        )
    )

    updates: list[tuple[object, dict[str, Any]]] = []
    for row in rows:
        metadata = row.metadata_json
        if not isinstance(metadata, dict):
            continue
        version = metadata.get(_VERSION_KEY)
        if type(version) is not int or version != 1:
            continue
        lifted = dict(metadata)
        lifted[_VERSION_KEY] = 2
        try:
            if row.role == "human":
                lifted = _normalize_human_v2(lifted)
            else:
                _validate_v1_assistant_semantics(metadata)
                _validate_v2_assistant_semantics(lifted)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"chat message {row.id} role {row.role}: schema-version-1 metadata "
                f"cannot be lifted: {_safe_failure_detail(exc)}"
            ) from exc
        updates.append((row.id, lifted))

    # Every candidate is audited before the first write.
    for message_id, metadata in updates:
        bind.execute(
            messages.update()
            .where(messages.c.id == message_id)
            .values(metadata_json=metadata)
        )


def downgrade() -> None:
    raise RuntimeError("0056_chat_metadata_v2 is a forward-only data migration")
