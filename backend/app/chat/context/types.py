"""Core chat context types shared by request handling, metadata, and rendering."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar, Literal, TypedDict

from app.chat.context.current_pdf import (
    CurrentPdfContext,
    CurrentPdfContextMetadata,
    CurrentPdfStateInvariantError,
)
from app.chat.context.metadata_coercion import is_strict_int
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


_CONTEXT_BASELINE_V2_KEYS = frozenset(
    (
        "schemaVersion",
        "projectDocuments",
        "projectDocumentSnapshots",
        "initialCurrentPdf",
    )
)
_PROJECT_DOCUMENTS_CONTEXT_KEYS = frozenset(
    ("total_count", "rendered_count", "truncated", "items")
)
_PROJECT_DOCUMENT_CONTEXT_ITEM_KEYS = frozenset(("id", "title", "status", "is_current"))
_PROJECT_DOCUMENT_SNAPSHOT_KEYS = frozenset(
    ("id", "title", "status", *PROJECT_DOCUMENT_SNAPSHOT_DIGEST_KEYS)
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


class PdfChatContextBaselineMetadata(TypedDict):
    schemaVersion: Literal[2]
    projectDocuments: ProjectDocumentsContext
    projectDocumentSnapshots: list[ProjectDocumentSnapshotMetadata]
    initialCurrentPdf: CurrentPdfContextMetadata


@dataclass(frozen=True, slots=True)
class PdfChatContextBaseline:
    """Persisted baseline used to detect context changes across chat turns."""

    SCHEMA_VERSION: ClassVar[Literal[2]] = 2

    schema_version: Literal[2]
    project_documents: ProjectDocumentsContext
    project_document_snapshots: tuple[ProjectDocumentSnapshot, ...]
    initial_current_pdf: CurrentPdfContext

    def to_metadata(self) -> PdfChatContextBaselineMetadata:
        return {
            "schemaVersion": self.schema_version,
            "projectDocuments": self.project_documents,
            "projectDocumentSnapshots": [
                snapshot.to_metadata() for snapshot in self.project_document_snapshots
            ],
            "initialCurrentPdf": self.initial_current_pdf.to_metadata(),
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
                expected=_CONTEXT_BASELINE_V2_KEYS,
                label="version 2 baseline",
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

            return cls(
                schema_version=cls.SCHEMA_VERSION,
                project_documents=project_documents,
                project_document_snapshots=tuple(snapshots),
                initial_current_pdf=CurrentPdfContext.from_metadata(
                    raw_baseline["initialCurrentPdf"],
                    context="chat context baseline",
                ),
            )
        except (KeyError, TypeError, ValueError, CurrentPdfStateInvariantError) as exc:
            raise ChatContextBaselineInvalidError(
                "Persisted chat context baseline metadata is invalid: "
                f"version 2 is mechanically undecodable ({exc})."
            ) from exc


class PdfChatContext(TypedDict):
    project_id: str
    selections: list[ChatSelectionSnapshot]
    currentPdf: CurrentPdfContextMetadata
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
