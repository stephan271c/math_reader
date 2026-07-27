"""Private, versioned context owned by one durable human chat message."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, TypedDict

from app.chat.context.current_pdf import CurrentPdfContext, CurrentPdfContextMetadata
from app.chat.context.generated_snapshots import (
    MentionedStatementsContextSnapshot,
    ProjectDocumentsContextSnapshot,
    ReadingPositionContextSnapshot,
)
from app.chat.context.generated_types import PersistableGeneratedContextMessageDraft
from app.chat.context.project_document_context_types import (
    ProjectDocumentContextEvent,
    ProjectDocumentContextEventMetadata,
)
from app.chat.context.selection_types import (
    ChatSelectionSnapshot,
    ChatSelectionSnapshotMetadata,
    chat_selection_snapshots_to_metadata,
    hydrate_chat_selection_snapshots,
)
from app.statement_index.types import (
    MentionedStatementSnapshot,
    MentionedStatementSnapshotMetadata,
)


TURN_CONTEXT_SNAPSHOT_VERSION: Final = 1


class MentionedStatementsFactsMetadata(TypedDict):
    document_id: str
    document_title: str
    mentioned_statements: list[MentionedStatementSnapshotMetadata]


class TurnContextSnapshotV1Metadata(TypedDict):
    version: int
    frozen_model_context: str
    selections: list[ChatSelectionSnapshotMetadata]
    project_documents_added: list[ProjectDocumentContextEventMetadata]
    project_documents_changed: list[ProjectDocumentContextEventMetadata]
    mentioned_statements: MentionedStatementsFactsMetadata | None
    emitted_reading_position: CurrentPdfContextMetadata | None
    last_announced_reading_position: CurrentPdfContextMetadata | None


class TurnContextSnapshotDecodeError(ValueError):
    """Raised when a consumed private snapshot field cannot be decoded."""


@dataclass(frozen=True, slots=True)
class FrozenTurnContextMessage:
    """One exact aggregate prompt block projected for model replay."""

    content: str


@dataclass(frozen=True, slots=True)
class TurnContextSnapshotV1:
    """All model-context facts captured for one human turn."""

    frozen_model_context: str
    selections: tuple[ChatSelectionSnapshot, ...]
    project_documents_added: tuple[ProjectDocumentContextEvent, ...]
    project_documents_changed: tuple[ProjectDocumentContextEvent, ...]
    mentioned_statements: MentionedStatementsContextSnapshot | None
    emitted_reading_position: CurrentPdfContext | None
    last_announced_reading_position: CurrentPdfContext | None

    def to_metadata(self) -> TurnContextSnapshotV1Metadata:
        mentioned = self.mentioned_statements
        return {
            "version": TURN_CONTEXT_SNAPSHOT_VERSION,
            "frozen_model_context": self.frozen_model_context,
            "selections": chat_selection_snapshots_to_metadata(self.selections),
            "project_documents_added": [
                event.to_metadata() for event in self.project_documents_added
            ],
            "project_documents_changed": [
                event.to_metadata() for event in self.project_documents_changed
            ],
            "mentioned_statements": (
                None
                if mentioned is None
                else {
                    "document_id": mentioned.document_id,
                    "document_title": mentioned.document_title,
                    "mentioned_statements": [
                        statement.to_metadata()
                        for statement in mentioned.mentioned_statements
                    ],
                }
            ),
            "emitted_reading_position": (
                None
                if self.emitted_reading_position is None
                else self.emitted_reading_position.to_metadata()
            ),
            "last_announced_reading_position": (
                None
                if self.last_announced_reading_position is None
                else self.last_announced_reading_position.to_metadata()
            ),
        }

    @classmethod
    def from_metadata(cls, value: object) -> "TurnContextSnapshotV1":
        """Strictly validate every field for backfill and shadow verification."""

        mapping = _snapshot_mapping(value)
        expected_keys = {
            "version",
            "frozen_model_context",
            "selections",
            "project_documents_added",
            "project_documents_changed",
            "mentioned_statements",
            "emitted_reading_position",
            "last_announced_reading_position",
        }
        if set(mapping) != expected_keys:
            raise TurnContextSnapshotDecodeError(
                "turn context snapshot must have the exact V1 fields"
            )
        return cls(
            frozen_model_context=frozen_model_context_from_metadata(mapping),
            selections=selections_from_turn_context_metadata(mapping),
            project_documents_added=_project_documents_from_metadata(
                mapping, "project_documents_added"
            ),
            project_documents_changed=_project_documents_from_metadata(
                mapping, "project_documents_changed"
            ),
            mentioned_statements=mentioned_statements_from_metadata(mapping),
            emitted_reading_position=reading_position_from_metadata(
                mapping, "emitted_reading_position"
            ),
            last_announced_reading_position=reading_position_from_metadata(
                mapping, "last_announced_reading_position"
            ),
        )


def snapshot_from_generated_context(
    *,
    selections: Sequence[ChatSelectionSnapshot],
    generated_context_drafts: Sequence[PersistableGeneratedContextMessageDraft],
    prior_last_announced_reading_position: CurrentPdfContext | None,
) -> TurnContextSnapshotV1:
    """Build one aggregate from the same admitted facts used by sidecar writers."""

    added: tuple[ProjectDocumentContextEvent, ...] = ()
    changed: tuple[ProjectDocumentContextEvent, ...] = ()
    mentioned: MentionedStatementsContextSnapshot | None = None
    emitted: CurrentPdfContext | None = None
    for draft in generated_context_drafts:
        snapshot = getattr(draft, "snapshot", None)
        if isinstance(snapshot, ProjectDocumentsContextSnapshot):
            if snapshot.event == "project_document_added":
                added = snapshot.project_document_events
            else:
                changed = snapshot.project_document_events
        elif isinstance(snapshot, MentionedStatementsContextSnapshot):
            mentioned = snapshot
        elif isinstance(snapshot, ReadingPositionContextSnapshot):
            emitted = snapshot.current_pdf
    return TurnContextSnapshotV1(
        frozen_model_context="\n\n".join(
            draft.content for draft in generated_context_drafts
        ),
        selections=tuple(selections),
        project_documents_added=added,
        project_documents_changed=changed,
        mentioned_statements=mentioned,
        emitted_reading_position=emitted,
        last_announced_reading_position=(
            emitted if emitted is not None else prior_last_announced_reading_position
        ),
    )


def frozen_model_context_from_metadata(value: object) -> str:
    mapping = _snapshot_mapping(value)
    raw = mapping.get("frozen_model_context")
    if not isinstance(raw, str):
        raise TurnContextSnapshotDecodeError(
            "turn context frozen_model_context must be a string"
        )
    return raw


def selections_from_turn_context_metadata(
    value: object,
) -> tuple[ChatSelectionSnapshot, ...]:
    mapping = _snapshot_mapping(value)
    try:
        return tuple(
            hydrate_chat_selection_snapshots(
                mapping.get("selections"), require_non_empty=False
            )
        )
    except ValueError as exc:
        raise TurnContextSnapshotDecodeError(
            "turn context selections are invalid"
        ) from exc


def project_documents_from_turn_context_metadata(
    value: object,
    *,
    changed: bool,
) -> tuple[ProjectDocumentContextEvent, ...]:
    return _project_documents_from_metadata(
        _snapshot_mapping(value),
        "project_documents_changed" if changed else "project_documents_added",
    )


def mentioned_statements_from_metadata(
    value: object,
) -> MentionedStatementsContextSnapshot | None:
    mapping = _snapshot_mapping(value)
    raw = mapping.get("mentioned_statements")
    if raw is None:
        return None
    try:
        if not isinstance(raw, Mapping) or set(raw) != {
            "document_id",
            "document_title",
            "mentioned_statements",
        }:
            raise TypeError
        document_id = raw["document_id"]
        document_title = raw["document_title"]
        statements = raw["mentioned_statements"]
        if (
            not isinstance(document_id, str)
            or not isinstance(document_title, str)
            or not isinstance(statements, list)
            or not statements
        ):
            raise TypeError
        return MentionedStatementsContextSnapshot(
            document_id=document_id,
            document_title=document_title,
            mentioned_statements=tuple(
                MentionedStatementSnapshot.from_metadata(statement)
                for statement in statements
            ),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise TurnContextSnapshotDecodeError(
            "turn context mentioned_statements are invalid"
        ) from exc


def reading_position_from_metadata(
    value: object,
    field: str,
) -> CurrentPdfContext | None:
    mapping = _snapshot_mapping(value)
    raw = mapping.get(field)
    if raw is None:
        return None
    try:
        return CurrentPdfContext.from_metadata(raw, context=f"turn context {field}")
    except RuntimeError as exc:
        raise TurnContextSnapshotDecodeError(
            f"turn context {field} is invalid"
        ) from exc


def _snapshot_mapping(value: object) -> Mapping[object, object]:
    if not isinstance(value, Mapping):
        raise TurnContextSnapshotDecodeError("turn context snapshot must be an object")
    if value.get("version") != TURN_CONTEXT_SNAPSHOT_VERSION:
        raise TurnContextSnapshotDecodeError(
            "turn context snapshot has an unsupported version"
        )
    return value


def _project_documents_from_metadata(
    mapping: Mapping[object, object], field: str
) -> tuple[ProjectDocumentContextEvent, ...]:
    raw = mapping.get(field)
    if not isinstance(raw, list):
        raise TurnContextSnapshotDecodeError(f"turn context {field} must be an array")
    try:
        return tuple(ProjectDocumentContextEvent.from_metadata(item) for item in raw)
    except (TypeError, ValueError) as exc:
        raise TurnContextSnapshotDecodeError(
            f"turn context {field} is invalid"
        ) from exc
