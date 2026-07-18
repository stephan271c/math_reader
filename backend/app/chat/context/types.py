"""Core chat context types shared by request handling, metadata, and rendering."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar, Literal, NotRequired, TypedDict

from app.chat.context.metadata_coercion import (
    coerce_current_pdf_page_context,
    is_strict_int,
)
from app.chat.context.model_document_status import is_model_document_status
from app.chat.context.project_document_context_types import (
    ProjectDocumentContextItem,
    ProjectDocumentsContext,
)
from app.chat.context.selection_types import ChatSelectionSnapshot
from app.projects.snapshots import (
    PROJECT_DOCUMENT_SNAPSHOT_DIGEST_KEYS,
    ProjectDocumentSnapshot,
    ProjectDocumentSnapshotMetadata,
)


_CONTEXT_BASELINE_V1_KEYS = frozenset(
    (
        "schemaVersion",
        "projectDocuments",
        "projectDocumentSnapshots",
        "initialCurrentPdfName",
        "initialCurrentPdfDocumentId",
        "initialCurrentPdfPage",
    )
)
_PROJECT_DOCUMENTS_CONTEXT_KEYS = frozenset(
    ("total_count", "rendered_count", "truncated", "items")
)
_PROJECT_DOCUMENT_CONTEXT_ITEM_KEYS = frozenset(("id", "title", "status", "is_current"))
_PROJECT_DOCUMENT_SNAPSHOT_KEYS = frozenset(
    ("id", "title", "status", *PROJECT_DOCUMENT_SNAPSHOT_DIGEST_KEYS)
)
_CURRENT_PDF_PAGE_REQUIRED_KEYS = frozenset(
    ("document_id", "page_index", "page_number")
)
_CURRENT_PDF_PAGE_OPTIONAL_KEYS = frozenset(
    (
        "markdown_start_line",
        "markdown_end_line",
        "mapping_method",
        "confidence",
    )
)


class ChatContextBaselineInvalidError(RuntimeError):
    """Raised when a present persisted context baseline cannot be hydrated."""


def _require_exact_metadata_keys(
    raw_metadata: Mapping[object, object],
    *,
    expected: frozenset[str],
    label: str,
) -> None:
    actual = frozenset(raw_metadata)
    if actual == expected:
        return

    details: list[str] = []
    missing = expected - actual
    if missing:
        details.append(f"missing keys {sorted(missing)!r}")
    unexpected = actual - expected
    if unexpected:
        details.append(f"unexpected keys {sorted((repr(key) for key in unexpected))!r}")
    raise ValueError(f"{label} has {' and '.join(details)}")


class CurrentPdfPageContext(TypedDict):
    """Zero-based PDF page identity plus optional one-indexed markdown window."""

    document_id: str
    page_index: int
    page_number: int
    markdown_start_line: NotRequired[int | None]
    markdown_end_line: NotRequired[int | None]
    mapping_method: NotRequired[str | None]
    confidence: NotRequired[str | None]


class PdfChatContextBaselineMetadata(TypedDict):
    schemaVersion: Literal[1]
    projectDocuments: ProjectDocumentsContext
    projectDocumentSnapshots: list[ProjectDocumentSnapshotMetadata]
    initialCurrentPdfName: str | None
    initialCurrentPdfDocumentId: str | None
    initialCurrentPdfPage: CurrentPdfPageContext | None


@dataclass(frozen=True, slots=True)
class PdfChatContextBaseline:
    """Persisted baseline used to detect context changes across chat turns."""

    SCHEMA_VERSION: ClassVar[Literal[1]] = 1

    schema_version: Literal[1]
    project_documents: ProjectDocumentsContext
    project_document_snapshots: tuple[ProjectDocumentSnapshot, ...]
    initial_current_pdf_name: str | None
    initial_current_pdf_document_id: str | None
    initial_current_pdf_page: CurrentPdfPageContext | None

    def to_metadata(self) -> PdfChatContextBaselineMetadata:
        return {
            "schemaVersion": self.schema_version,
            "projectDocuments": self.project_documents,
            "projectDocumentSnapshots": [
                snapshot.to_metadata() for snapshot in self.project_document_snapshots
            ],
            "initialCurrentPdfName": self.initial_current_pdf_name,
            "initialCurrentPdfDocumentId": self.initial_current_pdf_document_id,
            "initialCurrentPdfPage": self.initial_current_pdf_page,
        }

    @classmethod
    def from_metadata(cls, raw_baseline: object) -> "PdfChatContextBaseline":
        """Hydrate one supported app-written baseline representation."""

        if not isinstance(raw_baseline, Mapping):
            raise ChatContextBaselineInvalidError(
                "Persisted chat context baseline metadata is invalid: "
                "the present value must be an object."
            )

        schema_version = raw_baseline.get("schemaVersion")
        if type(schema_version) is not int or schema_version != cls.SCHEMA_VERSION:
            raise ChatContextBaselineInvalidError(
                "Persisted chat context baseline metadata is invalid: "
                f"unsupported schema version {schema_version!r}."
            )

        try:
            _require_exact_metadata_keys(
                raw_baseline,
                expected=_CONTEXT_BASELINE_V1_KEYS,
                label="version 1 baseline",
            )

            raw_project_documents = raw_baseline["projectDocuments"]
            if not isinstance(raw_project_documents, Mapping):
                raise TypeError("projectDocuments must be an object")
            _require_exact_metadata_keys(
                raw_project_documents,
                expected=_PROJECT_DOCUMENTS_CONTEXT_KEYS,
                label="projectDocuments",
            )

            raw_items = raw_project_documents["items"]
            if not isinstance(raw_items, list):
                raise TypeError("projectDocuments.items must be an array")
            items: list[ProjectDocumentContextItem] = []
            for index, raw_item in enumerate(raw_items):
                if not isinstance(raw_item, Mapping):
                    raise TypeError(
                        f"projectDocuments.items[{index}] must be an object"
                    )
                _require_exact_metadata_keys(
                    raw_item,
                    expected=_PROJECT_DOCUMENT_CONTEXT_ITEM_KEYS,
                    label=f"projectDocuments.items[{index}]",
                )
                document_id = raw_item["id"]
                title = raw_item["title"]
                status = raw_item["status"]
                is_current = raw_item["is_current"]
                if not isinstance(document_id, str):
                    raise TypeError(
                        f"projectDocuments.items[{index}].id must be a string"
                    )
                if not isinstance(title, str):
                    raise TypeError(
                        f"projectDocuments.items[{index}].title must be a string"
                    )
                if not is_model_document_status(status):
                    raise TypeError(
                        f"projectDocuments.items[{index}].status must be a "
                        "model document status"
                    )
                if not isinstance(is_current, bool):
                    raise TypeError(
                        f"projectDocuments.items[{index}].is_current must be a boolean"
                    )
                items.append(
                    {
                        "id": document_id,
                        "title": title,
                        "status": status,
                        "is_current": is_current,
                    }
                )
            total_count = raw_project_documents["total_count"]
            rendered_count = raw_project_documents["rendered_count"]
            truncated = raw_project_documents["truncated"]
            if not is_strict_int(total_count):
                raise TypeError("projectDocuments.total_count must be an integer")
            if not is_strict_int(rendered_count):
                raise TypeError("projectDocuments.rendered_count must be an integer")
            if not isinstance(truncated, bool):
                raise TypeError("projectDocuments.truncated must be a boolean")
            project_documents: ProjectDocumentsContext = {
                "total_count": total_count,
                "rendered_count": rendered_count,
                "truncated": truncated,
                "items": items,
            }

            raw_snapshots = raw_baseline["projectDocumentSnapshots"]
            if not isinstance(raw_snapshots, list):
                raise TypeError("projectDocumentSnapshots must be an array")
            snapshots: list[ProjectDocumentSnapshot] = []
            for index, raw_snapshot in enumerate(raw_snapshots):
                if not isinstance(raw_snapshot, Mapping):
                    raise TypeError(
                        f"projectDocumentSnapshots[{index}] must be an object"
                    )
                _require_exact_metadata_keys(
                    raw_snapshot,
                    expected=_PROJECT_DOCUMENT_SNAPSHOT_KEYS,
                    label=f"projectDocumentSnapshots[{index}]",
                )
                snapshot = ProjectDocumentSnapshot.from_metadata(raw_snapshot)
                if snapshot is None:
                    raise TypeError(
                        f"projectDocumentSnapshots[{index}] has invalid scalar fields"
                    )
                snapshots.append(snapshot)

            raw_page = raw_baseline["initialCurrentPdfPage"]
            current_pdf_page: CurrentPdfPageContext | None
            if raw_page is None:
                current_pdf_page = None
            else:
                if not isinstance(raw_page, Mapping):
                    raise TypeError("initialCurrentPdfPage must be an object or null")
                page_keys = frozenset(raw_page)
                missing_page_keys = _CURRENT_PDF_PAGE_REQUIRED_KEYS - page_keys
                unexpected_page_keys = page_keys - (
                    _CURRENT_PDF_PAGE_REQUIRED_KEYS | _CURRENT_PDF_PAGE_OPTIONAL_KEYS
                )
                if missing_page_keys or unexpected_page_keys:
                    details: list[str] = []
                    if missing_page_keys:
                        details.append(f"missing keys {sorted(missing_page_keys)!r}")
                    if unexpected_page_keys:
                        details.append(
                            "unexpected keys "
                            f"{sorted((repr(key) for key in unexpected_page_keys))!r}"
                        )
                    raise ValueError(
                        f"initialCurrentPdfPage has {' and '.join(details)}"
                    )
                current_pdf_page = coerce_current_pdf_page_context(raw_page)
                if current_pdf_page is None:
                    raise TypeError("initialCurrentPdfPage has invalid scalar fields")

            initial_current_pdf_name = raw_baseline["initialCurrentPdfName"]
            if initial_current_pdf_name is not None and not isinstance(
                initial_current_pdf_name, str
            ):
                raise TypeError("initialCurrentPdfName must be a string or null")
            initial_current_pdf_document_id = raw_baseline[
                "initialCurrentPdfDocumentId"
            ]
            if initial_current_pdf_document_id is not None and not isinstance(
                initial_current_pdf_document_id, str
            ):
                raise TypeError("initialCurrentPdfDocumentId must be a string or null")

            return cls(
                schema_version=cls.SCHEMA_VERSION,
                project_documents=project_documents,
                project_document_snapshots=tuple(snapshots),
                initial_current_pdf_name=initial_current_pdf_name,
                initial_current_pdf_document_id=initial_current_pdf_document_id,
                initial_current_pdf_page=current_pdf_page,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ChatContextBaselineInvalidError(
                "Persisted chat context baseline metadata is invalid: "
                f"version 1 is mechanically undecodable ({exc})."
            ) from exc


class PdfChatContext(TypedDict):
    project_id: str
    selections: list[ChatSelectionSnapshot]
    currentPdfName: str | None
    currentPdfDocumentId: str | None
    currentPdfPage: CurrentPdfPageContext | None
    contextBaseline: PdfChatContextBaselineMetadata
    agentModel: str | None
    agentApiKey: str | None
    agentProvider: str | None
    agentBaseUrl: str | None
    agentReasoningEffort: str | None


class PdfChatObservabilityContext(TypedDict):
    observabilityRequestId: str
    observabilityThreadId: str
    observabilityChatMessageId: str
    observabilityChatTurnId: str


class PdfChatModelCallContext(PdfChatContext, PdfChatObservabilityContext):
    pass
