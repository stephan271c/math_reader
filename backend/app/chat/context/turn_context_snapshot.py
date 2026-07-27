"""Private, versioned context owned by one durable human chat message."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, TypedDict

from app.chat.context.current_pdf import CurrentPdfContext, CurrentPdfContextMetadata
from app.chat.context.mentioned_statements_context import MentionedStatementsContext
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
from app.chat.context.rendering import (
    render_active_selections_context,
    render_project_documents_added_context,
    render_project_documents_changed_context,
    render_reading_position_context,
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
class TurnContextMessage:
    """One model-visible block derived from admitted turn facts."""

    content: str


@dataclass(frozen=True, slots=True)
class TurnContextBuildInputs:
    selections: Sequence[ChatSelectionSnapshot]
    current_pdf: CurrentPdfContext
    include_reading_position: bool = False
    project_documents_added: Sequence[ProjectDocumentContextEvent] = ()
    project_documents_changed: Sequence[ProjectDocumentContextEvent] = ()
    mentioned_statements: MentionedStatementsContext | None = None


@dataclass(frozen=True, slots=True)
class TurnContextSnapshotV1:
    """All model-context facts captured for one human turn."""

    frozen_model_context: str
    selections: tuple[ChatSelectionSnapshot, ...]
    project_documents_added: tuple[ProjectDocumentContextEvent, ...]
    project_documents_changed: tuple[ProjectDocumentContextEvent, ...]
    mentioned_statements: MentionedStatementsContext | None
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


def build_turn_context_messages(
    inputs: TurnContextBuildInputs,
) -> tuple[TurnContextMessage, ...]:
    """Render admitted facts once in their stable model-context order."""

    contents: list[str] = []
    if inputs.project_documents_added:
        contents.append(
            render_project_documents_added_context(inputs.project_documents_added)
        )
    if inputs.project_documents_changed:
        contents.append(
            render_project_documents_changed_context(inputs.project_documents_changed)
        )
    if inputs.include_reading_position:
        reading_position = render_reading_position_context(inputs.current_pdf)
        if reading_position is None:
            raise ValueError("included reading position must be renderable")
        contents.append(reading_position)
    if inputs.mentioned_statements is not None:
        contents.append(inputs.mentioned_statements.render())
    if inputs.selections:
        contents.append(render_active_selections_context(inputs.selections))
    return tuple(TurnContextMessage(content=content) for content in contents)


def snapshot_from_turn_context(
    *,
    inputs: TurnContextBuildInputs,
    messages: Sequence[TurnContextMessage],
    prior_last_announced_reading_position: CurrentPdfContext | None,
) -> TurnContextSnapshotV1:
    """Build the durable aggregate from the same inputs used for rendering."""

    emitted = inputs.current_pdf if inputs.include_reading_position else None
    return TurnContextSnapshotV1(
        frozen_model_context="\n\n".join(message.content for message in messages),
        selections=tuple(inputs.selections),
        project_documents_added=tuple(inputs.project_documents_added),
        project_documents_changed=tuple(inputs.project_documents_changed),
        mentioned_statements=inputs.mentioned_statements,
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
) -> MentionedStatementsContext | None:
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
        return MentionedStatementsContext(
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
