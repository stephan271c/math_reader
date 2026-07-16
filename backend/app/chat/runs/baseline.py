"""Create and validate the persisted baseline for PDF chat context.

The baseline is thread metadata: it freezes the initial project document
manifest and current-PDF state so later turns can describe only meaningful
changes from that starting point.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final, cast

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.metadata_coercion import (
    coerce_current_pdf_page_context,
    is_strict_int,
)
from app.chat.context.project_document_context_types import (
    ProjectDocumentsContext,
    project_documents_context_from_metadata,
)
from app.chat.context.project_documents import build_project_documents_context
from app.chat.context.selection_types import SelectionInput, SelectionInputs
from app.chat.context.types import CurrentPdfPageContext, PdfChatContextBaseline
from app.chat.models import ChatThread
from app.chat.repository import ChatRepository
from app.chat.runs.document_loader import ProjectDocumentLoader
from app.projects.snapshots import (
    ProjectDocumentSnapshot,
    project_document_snapshots_from_metadata,
)

MAX_SELECTION_DOCUMENT_TITLE_CHARS = 255
CONTEXT_BASELINE_SCHEMA_VERSION: Final = 1
_CONTEXT_BASELINE_V1_REQUIRED_KEYS = frozenset(
    (
        "schemaVersion",
        "projectDocuments",
        "projectDocumentSnapshots",
        "initialCurrentPdfName",
        "initialCurrentPdfDocumentId",
        "initialCurrentPdfPage",
    )
)


class ChatContextBaselineInvalidError(RuntimeError):
    """Raised when persisted chat context baseline metadata is malformed."""


async def ensure_context_baseline(
    *,
    repository: ChatRepository,
    thread: ChatThread,
    current_pdf: CurrentPdfContext,
    current_page: CurrentPdfPageContext | None,
    document_loader: ProjectDocumentLoader,
) -> PdfChatContextBaseline:
    """Return the thread baseline, creating the versioned metadata if absent."""

    stored_metadata = (
        thread.metadata_json if isinstance(thread.metadata_json, dict) else {}
    )
    if "context_baseline" in stored_metadata:
        existing_baseline = pdf_chat_context_baseline_from_metadata(
            stored_metadata.get("context_baseline")
        )
        if existing_baseline is None:
            raise ChatContextBaselineInvalidError(
                "Persisted chat context baseline metadata is invalid."
            )
        return existing_baseline

    documents = await document_loader.list()
    baseline = PdfChatContextBaseline(
        schema_version=CONTEXT_BASELINE_SCHEMA_VERSION,
        project_documents=build_project_documents_context(
            documents=documents,
            current_document_id=current_pdf.document_id,
        ),
        project_document_snapshots=tuple(documents),
        initial_current_pdf_name=current_pdf.name,
        initial_current_pdf_document_id=current_pdf.document_id,
        initial_current_pdf_page=current_page,
    )
    repository.set_thread_context_baseline(
        thread,
        baseline=baseline,
    )
    await document_loader.session.flush()
    return baseline


def pdf_chat_context_baseline_from_metadata(
    raw_baseline: object,
) -> PdfChatContextBaseline | None:
    """Parse supported versioned baseline schemas; unversioned legacy schemas fail."""
    if not isinstance(raw_baseline, Mapping):
        return None
    schema_version = raw_baseline.get("schemaVersion")
    if not is_strict_int(schema_version):
        return None
    if schema_version == CONTEXT_BASELINE_SCHEMA_VERSION:
        return _pdf_chat_context_baseline_v1_from_metadata(raw_baseline)
    return None


def _pdf_chat_context_baseline_v1_from_metadata(
    raw_baseline: Mapping[object, object],
) -> PdfChatContextBaseline | None:
    if not _CONTEXT_BASELINE_V1_REQUIRED_KEYS <= frozenset(raw_baseline):
        return None

    project_documents = project_documents_context_from_metadata(
        raw_baseline.get("projectDocuments")
    )
    if project_documents is None:
        return None

    snapshots = project_document_snapshots_from_metadata(
        raw_baseline.get("projectDocumentSnapshots")
    )
    if snapshots is None:
        return None

    current_pdf_name = raw_baseline.get("initialCurrentPdfName")
    if current_pdf_name is not None and not isinstance(current_pdf_name, str):
        return None

    current_pdf_document_id = raw_baseline.get("initialCurrentPdfDocumentId")
    if current_pdf_document_id is not None and not isinstance(
        current_pdf_document_id, str
    ):
        return None

    raw_page = raw_baseline.get("initialCurrentPdfPage")
    if raw_page is None:
        current_pdf_page = None
    else:
        current_pdf_page = coerce_current_pdf_page_context(raw_page)
        if current_pdf_page is None:
            return None

    if not _is_valid_project_document_baseline(
        project_documents=project_documents,
        snapshots=snapshots,
        current_pdf_document_id=current_pdf_document_id,
        page=current_pdf_page,
    ):
        return None

    return PdfChatContextBaseline(
        schema_version=CONTEXT_BASELINE_SCHEMA_VERSION,
        project_documents=project_documents,
        project_document_snapshots=tuple(snapshots),
        initial_current_pdf_name=current_pdf_name,
        initial_current_pdf_document_id=current_pdf_document_id,
        initial_current_pdf_page=current_pdf_page,
    )


def _is_valid_project_document_baseline(
    *,
    project_documents: ProjectDocumentsContext,
    snapshots: list[ProjectDocumentSnapshot],
    current_pdf_document_id: str | None,
    page: CurrentPdfPageContext | None,
) -> bool:
    """Validate that stored manifest, snapshots, and initial PDF agree."""

    total_count = project_documents["total_count"]
    rendered_count = project_documents["rendered_count"]
    items = project_documents["items"]
    truncated = project_documents["truncated"]

    if total_count < 0 or rendered_count < 0:
        return False
    if rendered_count != len(items):
        return False
    if rendered_count > total_count:
        return False
    if not truncated and rendered_count != total_count:
        return False
    if truncated and rendered_count >= total_count:
        return False

    snapshot_by_id: dict[str, ProjectDocumentSnapshot] = {}
    for snapshot in snapshots:
        if snapshot.id in snapshot_by_id:
            return False
        snapshot_by_id[snapshot.id] = snapshot

    manifest_item_ids: set[str] = set()
    current_item_ids: list[str] = []
    for item in items:
        item_id = item["id"]
        if item_id in manifest_item_ids:
            return False
        manifest_item_ids.add(item_id)

        if item_id not in snapshot_by_id:
            return False

        if item["is_current"]:
            current_item_ids.append(item_id)

    if (
        current_pdf_document_id is not None
        and current_pdf_document_id not in snapshot_by_id
    ):
        return False
    if page is not None and current_pdf_document_id is None:
        return False
    if (
        page is not None
        and current_pdf_document_id is not None
        and page["document_id"] != current_pdf_document_id
    ):
        return False
    if len(current_item_ids) > 1:
        return False
    if current_pdf_document_id is None:
        return not current_item_ids
    if current_item_ids and current_item_ids[0] != current_pdf_document_id:
        return False
    if (
        current_pdf_document_id in manifest_item_ids
        and current_pdf_document_id not in current_item_ids
    ):
        return False
    return True


def selections_with_trusted_document_titles(
    selections: SelectionInputs,
    baseline: PdfChatContextBaseline,
) -> SelectionInputs:
    """Enrich every ordered member independently from baseline snapshots."""

    return [
        _selection_with_trusted_document_title(selection, baseline)
        for selection in selections
    ]


def _selection_with_trusted_document_title(
    selection: SelectionInput,
    baseline: PdfChatContextBaseline,
) -> SelectionInput:
    document_title = _trusted_selection_document_title(
        selection,
        baseline,
    ) or _normalize_selection_document_title(selection.get("document_title"))
    enriched = dict(selection)
    if document_title is None:
        enriched.pop("document_title", None)
    else:
        enriched["document_title"] = document_title
    return cast(SelectionInput, enriched)


def _normalize_selection_document_title(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    title = " ".join(value.split())
    if not title:
        return None
    return title[:MAX_SELECTION_DOCUMENT_TITLE_CHARS]


def _trusted_selection_document_title(
    selection: SelectionInput,
    baseline: PdfChatContextBaseline,
) -> str | None:
    for snapshot in baseline.project_document_snapshots:
        if snapshot.id == selection["document_id"]:
            return _normalize_selection_document_title(snapshot.title)
    return None
