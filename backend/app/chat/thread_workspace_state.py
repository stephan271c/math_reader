"""Canonical per-thread PDF workspace state stored in chat thread metadata."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.exceptions import ChatWorkspaceStateInvalidError

THREAD_WORKSPACE_STATE_METADATA_KEY = "thread_workspace_state"
THREAD_WORKSPACE_STATE_SCHEMA_VERSION = 1
CURRENT_PDF_STATE_METADATA_KEY = "current_pdf_state"


@dataclass(frozen=True, slots=True)
class ThreadWorkspaceState:
    """Canonical per-thread PDF workspace state persisted in thread metadata."""

    schema_version: int
    open_document_ids: tuple[UUID, ...]
    active_document_id: UUID | None
    page_by_document_id: dict[UUID, int]


@dataclass(frozen=True, slots=True)
class ThreadWorkspaceStateResult:
    workspace_state: ThreadWorkspaceState
    repaired: bool


def empty_thread_workspace_state() -> ThreadWorkspaceState:
    return ThreadWorkspaceState(
        schema_version=THREAD_WORKSPACE_STATE_SCHEMA_VERSION,
        open_document_ids=(),
        active_document_id=None,
        page_by_document_id={},
    )


def thread_metadata_dict(raw_metadata: object) -> dict[str, Any]:
    if not isinstance(raw_metadata, dict):
        return {}
    return deepcopy(raw_metadata)


def workspace_state_from_input(
    *,
    open_document_ids: Sequence[UUID],
    active_document_id: UUID | None,
    page_by_document_id: Mapping[UUID, int],
    valid_document_ids: Collection[UUID],
) -> ThreadWorkspaceState:
    normalized_open_document_ids = tuple(
        _uuid_from_input(document_id, field_name="openDocumentIds")
        for document_id in open_document_ids
    )
    open_document_id_set = set(normalized_open_document_ids)
    if len(open_document_id_set) != len(normalized_open_document_ids):
        raise ChatWorkspaceStateInvalidError(
            details={"reason": "openDocumentIds must not contain duplicates."}
        )

    invalid_open_document_ids = [
        str(document_id)
        for document_id in normalized_open_document_ids
        if document_id not in valid_document_ids
    ]
    if invalid_open_document_ids:
        raise ChatWorkspaceStateInvalidError(
            details={
                "reason": "Workspace document is not linked to the thread project.",
                "document_ids": invalid_open_document_ids,
            }
        )

    normalized_active_document_id = (
        None
        if active_document_id is None
        else _uuid_from_input(active_document_id, field_name="activeDocumentId")
    )
    if (
        normalized_active_document_id is not None
        and normalized_active_document_id not in open_document_id_set
    ):
        raise ChatWorkspaceStateInvalidError(
            details={"reason": "activeDocumentId must be one of openDocumentIds."}
        )

    normalized_page_by_document_id: dict[UUID, int] = {}
    unopened_page_document_ids: list[str] = []
    for raw_document_id, raw_page_number in page_by_document_id.items():
        document_id = _uuid_from_input(
            raw_document_id,
            field_name="pageByDocumentId",
        )
        if document_id not in open_document_id_set:
            unopened_page_document_ids.append(str(document_id))
            continue
        if not _is_positive_strict_int(raw_page_number):
            raise ChatWorkspaceStateInvalidError(
                details={"reason": "Workspace page values must be positive integers."}
            )
        normalized_page_by_document_id[document_id] = raw_page_number
    if unopened_page_document_ids:
        raise ChatWorkspaceStateInvalidError(
            details={
                "reason": "pageByDocumentId keys must be in openDocumentIds.",
                "document_ids": unopened_page_document_ids,
            }
        )

    if not normalized_open_document_ids:
        return empty_thread_workspace_state()

    return ThreadWorkspaceState(
        schema_version=THREAD_WORKSPACE_STATE_SCHEMA_VERSION,
        open_document_ids=normalized_open_document_ids,
        active_document_id=normalized_active_document_id,
        page_by_document_id={
            document_id: normalized_page_by_document_id[document_id]
            for document_id in normalized_open_document_ids
            if document_id in normalized_page_by_document_id
        },
    )


def workspace_state_from_metadata(
    raw_workspace_state: object,
    *,
    valid_document_ids: Collection[UUID],
) -> ThreadWorkspaceState:
    if not isinstance(raw_workspace_state, Mapping):
        return empty_thread_workspace_state()
    schema_version = raw_workspace_state.get("schema_version")
    if schema_version != THREAD_WORKSPACE_STATE_SCHEMA_VERSION or isinstance(
        schema_version,
        bool,
    ):
        return empty_thread_workspace_state()

    open_document_ids: list[UUID] = []
    seen_document_ids: set[UUID] = set()
    raw_open_document_ids = raw_workspace_state.get("open_document_ids")
    if isinstance(raw_open_document_ids, list):
        for raw_document_id in raw_open_document_ids:
            document_id = _uuid_from_metadata(raw_document_id)
            if (
                document_id is None
                or document_id not in valid_document_ids
                or document_id in seen_document_ids
            ):
                continue
            open_document_ids.append(document_id)
            seen_document_ids.add(document_id)

    open_document_id_set = set(open_document_ids)
    active_document_id = _uuid_from_metadata(
        raw_workspace_state.get("active_document_id")
    )
    if active_document_id not in open_document_id_set:
        active_document_id = None

    page_by_document_id: dict[UUID, int] = {}
    raw_page_by_document_id = raw_workspace_state.get("page_by_document_id")
    if isinstance(raw_page_by_document_id, Mapping):
        for raw_document_id, raw_page_number in raw_page_by_document_id.items():
            document_id = _uuid_from_metadata(raw_document_id)
            if (
                document_id is None
                or document_id not in open_document_id_set
                or not _is_positive_strict_int(raw_page_number)
            ):
                continue
            page_by_document_id[document_id] = raw_page_number

    return ThreadWorkspaceState(
        schema_version=THREAD_WORKSPACE_STATE_SCHEMA_VERSION,
        open_document_ids=tuple(open_document_ids),
        active_document_id=active_document_id,
        page_by_document_id={
            document_id: page_by_document_id[document_id]
            for document_id in open_document_ids
            if document_id in page_by_document_id
        },
    )


def workspace_state_to_metadata(
    workspace_state: ThreadWorkspaceState,
) -> dict[str, Any]:
    return {
        "schema_version": THREAD_WORKSPACE_STATE_SCHEMA_VERSION,
        "open_document_ids": [
            str(document_id) for document_id in workspace_state.open_document_ids
        ],
        "active_document_id": (
            None
            if workspace_state.active_document_id is None
            else str(workspace_state.active_document_id)
        ),
        "page_by_document_id": {
            str(document_id): workspace_state.page_by_document_id[document_id]
            for document_id in workspace_state.open_document_ids
            if document_id in workspace_state.page_by_document_id
        },
    }


def preserved_current_pdf_state_for_workspace(
    raw_current_pdf_state: object,
    *,
    workspace_state: ThreadWorkspaceState,
) -> CurrentPdfContext | None:
    active_document_id = workspace_state.active_document_id
    if active_document_id is None:
        return None

    current_pdf = CurrentPdfContext.from_metadata(raw_current_pdf_state)
    if current_pdf is None:
        return None

    active_document_id_text = str(active_document_id)
    current_document_id = current_pdf.document_id
    if current_document_id is None and current_pdf.page is not None:
        current_document_id = current_pdf.page["document_id"]
    if current_document_id != active_document_id_text:
        return None

    workspace_page_number = workspace_state.page_by_document_id.get(active_document_id)
    if workspace_page_number is None:
        return current_pdf if current_pdf.page is None else None
    if current_pdf.page is None:
        return None
    if current_pdf.page["document_id"] != active_document_id_text:
        return None
    if current_pdf.page["page_number"] != workspace_page_number:
        return None
    if current_pdf.page["page_index"] != workspace_page_number - 1:
        return None
    return current_pdf


def _uuid_from_input(value: object, *, field_name: str) -> UUID:
    if isinstance(value, UUID):
        return value
    try:
        return UUID(str(value))
    except (TypeError, ValueError) as exc:
        raise ChatWorkspaceStateInvalidError(
            details={"reason": f"{field_name} must contain valid document IDs."}
        ) from exc


def _uuid_from_metadata(value: object) -> UUID | None:
    if isinstance(value, UUID):
        return value
    if not isinstance(value, str):
        return None
    try:
        return UUID(value)
    except ValueError:
        return None


def _is_positive_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0
