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


class ThreadWorkspaceStateInvariantError(RuntimeError):
    """Raised when canonical persisted workspace metadata cannot be hydrated."""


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
    canonical_open_document_ids = tuple(open_document_ids)
    open_document_id_set = set(canonical_open_document_ids)
    if len(open_document_id_set) != len(canonical_open_document_ids):
        raise ChatWorkspaceStateInvalidError(
            details={"reason": "openDocumentIds must not contain duplicates."}
        )

    invalid_open_document_ids = [
        str(document_id)
        for document_id in canonical_open_document_ids
        if document_id not in valid_document_ids
    ]
    if invalid_open_document_ids:
        raise ChatWorkspaceStateInvalidError(
            details={
                "reason": "Workspace document is not linked to the thread project.",
                "document_ids": invalid_open_document_ids,
            }
        )

    if (
        active_document_id is not None
        and active_document_id not in open_document_id_set
    ):
        raise ChatWorkspaceStateInvalidError(
            details={"reason": "activeDocumentId must be one of openDocumentIds."}
        )

    unopened_page_document_ids = [
        str(document_id)
        for document_id in page_by_document_id
        if document_id not in open_document_id_set
    ]
    if unopened_page_document_ids:
        raise ChatWorkspaceStateInvalidError(
            details={
                "reason": "pageByDocumentId keys must be in openDocumentIds.",
                "document_ids": unopened_page_document_ids,
            }
        )

    if not canonical_open_document_ids:
        return empty_thread_workspace_state()

    return ThreadWorkspaceState(
        schema_version=THREAD_WORKSPACE_STATE_SCHEMA_VERSION,
        open_document_ids=canonical_open_document_ids,
        active_document_id=active_document_id,
        page_by_document_id={
            document_id: page_by_document_id[document_id]
            for document_id in canonical_open_document_ids
            if document_id in page_by_document_id
        },
    )


def workspace_state_from_metadata(
    raw_workspace_state: object,
) -> ThreadWorkspaceState:
    """Mechanically hydrate the exact application-written schema-v1 shape."""

    try:
        if not isinstance(raw_workspace_state, Mapping):
            raise TypeError("workspace state metadata must be an object")
        schema_version = raw_workspace_state["schema_version"]
        if not (
            isinstance(schema_version, int)
            and not isinstance(schema_version, bool)
            and schema_version == THREAD_WORKSPACE_STATE_SCHEMA_VERSION
        ):
            raise ValueError(f"unsupported schema version {schema_version!r}")

        raw_open_document_ids = raw_workspace_state["open_document_ids"]
        if not isinstance(raw_open_document_ids, list) or not all(
            isinstance(document_id, str) for document_id in raw_open_document_ids
        ):
            raise TypeError("open document IDs must be a list of UUID strings")
        open_document_ids = tuple(
            UUID(document_id) for document_id in raw_open_document_ids
        )

        raw_active_document_id = raw_workspace_state["active_document_id"]
        if raw_active_document_id is not None and not isinstance(
            raw_active_document_id,
            str,
        ):
            raise TypeError("active document ID must be a UUID string or null")
        active_document_id = (
            None if raw_active_document_id is None else UUID(raw_active_document_id)
        )

        raw_page_by_document_id = raw_workspace_state["page_by_document_id"]
        if not isinstance(raw_page_by_document_id, Mapping) or not all(
            isinstance(document_id, str)
            and isinstance(page_number, int)
            and not isinstance(page_number, bool)
            for document_id, page_number in raw_page_by_document_id.items()
        ):
            raise TypeError(
                "page map must have UUID-string keys and strict integer values"
            )
        page_by_document_id = {
            UUID(document_id): page_number
            for document_id, page_number in raw_page_by_document_id.items()
        }
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ThreadWorkspaceStateInvariantError(
            "Persisted thread workspace state metadata is invalid."
        ) from exc

    return ThreadWorkspaceState(
        schema_version=THREAD_WORKSPACE_STATE_SCHEMA_VERSION,
        open_document_ids=open_document_ids,
        active_document_id=active_document_id,
        page_by_document_id=page_by_document_id,
    )


def reconcile_project_documents(
    workspace_state: ThreadWorkspaceState,
    *,
    valid_document_ids: Collection[UUID],
) -> ThreadWorkspaceState:
    """Project historical workspace state onto current membership without writing."""

    linked_document_ids = set(valid_document_ids)
    open_document_ids = tuple(
        document_id
        for document_id in workspace_state.open_document_ids
        if document_id in linked_document_ids
    )
    return ThreadWorkspaceState(
        schema_version=workspace_state.schema_version,
        open_document_ids=open_document_ids,
        active_document_id=(
            workspace_state.active_document_id
            if workspace_state.active_document_id in linked_document_ids
            else None
        ),
        page_by_document_id={
            document_id: workspace_state.page_by_document_id[document_id]
            for document_id in open_document_ids
            if document_id in workspace_state.page_by_document_id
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
    current_pdf: CurrentPdfContext,
    *,
    workspace_state: ThreadWorkspaceState,
) -> CurrentPdfContext | None:
    active_document_id = workspace_state.active_document_id
    if active_document_id is None:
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
