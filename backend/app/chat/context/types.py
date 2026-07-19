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
from app.chat.context.selection_types import ChatSelectionSnapshot
from app.projects.snapshots import (
    ProjectDocumentSnapshot,
    ProjectDocumentSnapshotMetadata,
)


_CONTEXT_BASELINE_V3_KEYS = frozenset(
    (
        "schemaVersion",
        "projectDocumentSnapshots",
        "initialCurrentPdf",
    )
)


class ChatContextBaselineInvalidError(RuntimeError):
    """Raised when a present persisted context baseline cannot be hydrated."""


class PdfChatContextBaselineMetadata(TypedDict):
    schemaVersion: Literal[3]
    projectDocumentSnapshots: list[ProjectDocumentSnapshotMetadata]
    initialCurrentPdf: CurrentPdfContextMetadata


@dataclass(frozen=True, slots=True)
class PdfChatContextBaseline:
    """Persisted baseline used to detect context changes across chat turns."""

    SCHEMA_VERSION: ClassVar[Literal[3]] = 3

    schema_version: Literal[3]
    project_document_snapshots: tuple[ProjectDocumentSnapshot, ...]
    initial_current_pdf: CurrentPdfContext

    def to_metadata(self) -> PdfChatContextBaselineMetadata:
        return {
            "schemaVersion": self.schema_version,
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
            actual_keys = frozenset(raw_baseline)
            if actual_keys != _CONTEXT_BASELINE_V3_KEYS:
                details: list[str] = []
                missing = _CONTEXT_BASELINE_V3_KEYS - actual_keys
                if missing:
                    details.append(f"missing keys {sorted(missing)!r}")
                unexpected = actual_keys - _CONTEXT_BASELINE_V3_KEYS
                if unexpected:
                    details.append(
                        f"unexpected keys {sorted((repr(key) for key in unexpected))!r}"
                    )
                raise ValueError(f"version 3 baseline has {' and '.join(details)}")

            raw_snapshots = raw_baseline["projectDocumentSnapshots"]
            if not isinstance(raw_snapshots, list):
                raise TypeError("projectDocumentSnapshots must be an array")
            snapshots: list[ProjectDocumentSnapshot] = []
            for index, raw_snapshot in enumerate(raw_snapshots):
                if not isinstance(raw_snapshot, Mapping):
                    raise TypeError(
                        f"projectDocumentSnapshots[{index}] must be an object"
                    )
                snapshot = ProjectDocumentSnapshot.from_metadata(raw_snapshot)
                if snapshot is None:
                    raise TypeError(
                        f"projectDocumentSnapshots[{index}] has an invalid canonical shape"
                    )
                snapshots.append(snapshot)

            return cls(
                schema_version=cls.SCHEMA_VERSION,
                project_document_snapshots=tuple(snapshots),
                initial_current_pdf=CurrentPdfContext.from_metadata(
                    raw_baseline["initialCurrentPdf"],
                    context="chat context baseline",
                ),
            )
        except (KeyError, TypeError, ValueError, CurrentPdfStateInvariantError) as exc:
            raise ChatContextBaselineInvalidError(
                "Persisted chat context baseline metadata is invalid: "
                f"version 3 is mechanically undecodable ({exc})."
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
