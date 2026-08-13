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
from app.chat.context.model_document_status import is_model_document_status
from app.chat.context.selection_types import (
    ChatSelection,
    ChatSelectionMetadataV1,
    chat_selections_to_storage_v1,
    chat_selections_from_storage_v1,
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
from app.llm_registry.provenance import (
    ModelExecutionRef,
    model_execution_ref_from_storage,
    model_execution_ref_storage,
)


TURN_CONTEXT_SNAPSHOT_VERSION: Final = 3


class MentionedStatementsFactsMetadata(TypedDict):
    document_id: str
    document_title: str
    mentioned_statements: list[MentionedStatementSnapshotMetadata]


class TurnContextSnapshotV3Metadata(TypedDict):
    version: int
    frozen_model_context: str
    selections: list[ChatSelectionMetadataV1]
    project_documents_added: list[ProjectDocumentContextEventMetadata]
    project_documents_changed: list[ProjectDocumentContextEventMetadata]
    mentioned_statements: MentionedStatementsFactsMetadata | None
    emitted_reading_position: CurrentPdfContextMetadata | None
    last_announced_reading_position: CurrentPdfContextMetadata | None
    requested_model_route: dict[str, object] | None


class TurnContextSnapshotDecodeError(ValueError):
    """Raised when a consumed private snapshot field cannot be decoded."""


@dataclass(frozen=True, slots=True)
class TurnContextMessage:
    """One model-visible block derived from admitted turn facts."""

    content: str


@dataclass(frozen=True, slots=True)
class TurnContextBuildInputs:
    selections: Sequence[ChatSelection]
    current_pdf: CurrentPdfContext
    include_reading_position: bool = False
    project_documents_added: Sequence[ProjectDocumentContextEvent] = ()
    project_documents_changed: Sequence[ProjectDocumentContextEvent] = ()
    mentioned_statements: MentionedStatementsContext | None = None


@dataclass(frozen=True, slots=True)
class TurnContextSnapshot:
    """All model-context facts captured for one human turn."""

    frozen_model_context: str
    selections: tuple[ChatSelection, ...]
    project_documents_added: tuple[ProjectDocumentContextEvent, ...]
    project_documents_changed: tuple[ProjectDocumentContextEvent, ...]
    mentioned_statements: MentionedStatementsContext | None
    emitted_reading_position: CurrentPdfContext | None
    last_announced_reading_position: CurrentPdfContext | None
    requested_model_route: ModelExecutionRef | None = None

    def to_metadata(self) -> TurnContextSnapshotV3Metadata:
        mentioned = self.mentioned_statements
        return {
            "version": TURN_CONTEXT_SNAPSHOT_VERSION,
            "frozen_model_context": self.frozen_model_context,
            "selections": chat_selections_to_storage_v1(self.selections),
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
            "requested_model_route": (
                None
                if self.requested_model_route is None
                else model_execution_ref_storage(self.requested_model_route)
            ),
        }

    @classmethod
    def from_metadata(cls, value: object) -> "TurnContextSnapshot":
        """Strictly validate every field for backfill and shadow verification."""

        mapping, version = _snapshot_mapping(value)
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
        if version == TURN_CONTEXT_SNAPSHOT_VERSION:
            expected_keys.add("requested_model_route")
        if set(mapping) != expected_keys:
            raise TurnContextSnapshotDecodeError(
                f"turn context snapshot must have the exact V{version} fields"
            )
        return cls(
            frozen_model_context=_frozen_model_context_from_metadata(mapping),
            selections=_selections_from_metadata(mapping),
            project_documents_added=_project_documents_from_metadata(
                mapping, "project_documents_added"
            ),
            project_documents_changed=_project_documents_from_metadata(
                mapping, "project_documents_changed"
            ),
            mentioned_statements=_mentioned_statements_from_metadata(mapping),
            emitted_reading_position=_reading_position_from_metadata(
                mapping, "emitted_reading_position"
            ),
            last_announced_reading_position=_reading_position_from_metadata(
                mapping, "last_announced_reading_position"
            ),
            requested_model_route=(
                None
                if version == 2 or mapping["requested_model_route"] is None
                else _requested_model_route_from_metadata(mapping)
            ),
        )

    def with_requested_model_route(
        self,
        route: ModelExecutionRef | None,
    ) -> "TurnContextSnapshot":
        """Return the same replay facts with one newly admitted route snapshot."""

        return TurnContextSnapshot(
            frozen_model_context=self.frozen_model_context,
            selections=self.selections,
            project_documents_added=self.project_documents_added,
            project_documents_changed=self.project_documents_changed,
            mentioned_statements=self.mentioned_statements,
            emitted_reading_position=self.emitted_reading_position,
            last_announced_reading_position=self.last_announced_reading_position,
            requested_model_route=route,
        )


class TurnContextSnapshotV1:
    """Decode-only compatibility contract for historical migration 0050.

    Current application reads and writes use :class:`TurnContextSnapshot` V2.
    Migration 0050 imported this runtime symbol before migrations became
    self-contained, so full database upgrades still need its old shape validator.
    """

    @classmethod
    def from_metadata(cls, value: object) -> None:
        mapping = _legacy_v1_snapshot_mapping(value)
        _frozen_model_context_from_metadata(mapping)
        _selections_from_metadata(mapping)
        _legacy_v1_project_documents_from_metadata(mapping, "project_documents_added")
        _legacy_v1_project_documents_from_metadata(mapping, "project_documents_changed")
        _mentioned_statements_from_metadata(mapping)
        _reading_position_from_metadata(mapping, "emitted_reading_position")
        _reading_position_from_metadata(mapping, "last_announced_reading_position")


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
    prior_announced_position: CurrentPdfContext | None,
    requested_model_route: ModelExecutionRef | None = None,
) -> TurnContextSnapshot:
    """Build the durable aggregate from the same inputs used for rendering."""

    emitted = inputs.current_pdf if inputs.include_reading_position else None
    return TurnContextSnapshot(
        frozen_model_context="\n\n".join(message.content for message in messages),
        selections=tuple(inputs.selections),
        project_documents_added=tuple(inputs.project_documents_added),
        project_documents_changed=tuple(inputs.project_documents_changed),
        mentioned_statements=inputs.mentioned_statements,
        emitted_reading_position=emitted,
        last_announced_reading_position=(
            emitted if emitted is not None else prior_announced_position
        ),
        requested_model_route=requested_model_route,
    )


def _frozen_model_context_from_metadata(mapping: Mapping[object, object]) -> str:
    raw = mapping.get("frozen_model_context")
    if not isinstance(raw, str):
        raise TurnContextSnapshotDecodeError(
            "turn context frozen_model_context must be a string"
        )
    return raw


def _selections_from_metadata(
    mapping: Mapping[object, object],
) -> tuple[ChatSelection, ...]:
    try:
        return tuple(
            chat_selections_from_storage_v1(
                mapping.get("selections"), require_non_empty=False
            )
        )
    except ValueError as exc:
        raise TurnContextSnapshotDecodeError(
            "turn context selections are invalid"
        ) from exc


def _mentioned_statements_from_metadata(
    mapping: Mapping[object, object],
) -> MentionedStatementsContext | None:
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


def _reading_position_from_metadata(
    mapping: Mapping[object, object],
    field: str,
) -> CurrentPdfContext | None:
    raw = mapping.get(field)
    if raw is None:
        return None
    try:
        return CurrentPdfContext.from_metadata(raw, context=f"turn context {field}")
    except RuntimeError as exc:
        raise TurnContextSnapshotDecodeError(
            f"turn context {field} is invalid"
        ) from exc


def _requested_model_route_from_metadata(
    mapping: Mapping[object, object],
) -> ModelExecutionRef:
    try:
        return model_execution_ref_from_storage(mapping["requested_model_route"])
    except ValueError as exc:
        raise TurnContextSnapshotDecodeError(
            "turn context requested_model_route is invalid"
        ) from exc


def _snapshot_mapping(value: object) -> tuple[Mapping[object, object], int]:
    if not isinstance(value, Mapping):
        raise TurnContextSnapshotDecodeError("turn context snapshot must be an object")
    version = value.get("version")
    if type(version) is not int or version not in {2, TURN_CONTEXT_SNAPSHOT_VERSION}:
        raise TurnContextSnapshotDecodeError(
            "turn context snapshot has an unsupported version"
        )
    return value, version


def _legacy_v1_snapshot_mapping(value: object) -> Mapping[object, object]:
    if not isinstance(value, Mapping) or value.get("version") != 1:
        raise TurnContextSnapshotDecodeError(
            "legacy V1 turn context snapshot has an unsupported shape"
        )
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
    if set(value) != expected_keys:
        raise TurnContextSnapshotDecodeError(
            "legacy V1 turn context snapshot must have the exact fields"
        )
    return value


def _legacy_v1_project_documents_from_metadata(
    mapping: Mapping[object, object], field: str
) -> None:
    raw_events = mapping.get(field)
    if not isinstance(raw_events, list):
        raise TurnContextSnapshotDecodeError(
            f"legacy V1 turn context {field} must be an array"
        )
    snapshot_keys = {
        "id",
        "title",
        "status",
        "checksum_sha256",
        "source_pdf_sha256",
        "ocr_markdown_sha256",
        "ocr_blocks_sha256",
    }
    digest_keys = snapshot_keys - {"id", "title", "status"}
    for raw_event in raw_events:
        if not isinstance(raw_event, Mapping) or set(raw_event) != {
            "snapshot",
            "model_status",
        }:
            raise TurnContextSnapshotDecodeError(
                f"legacy V1 turn context {field} contains an invalid event"
            )
        if not is_model_document_status(raw_event.get("model_status")):
            raise TurnContextSnapshotDecodeError(
                f"legacy V1 turn context {field} contains an invalid model status"
            )
        snapshot = raw_event.get("snapshot")
        if not isinstance(snapshot, Mapping) or set(snapshot) != snapshot_keys:
            raise TurnContextSnapshotDecodeError(
                f"legacy V1 turn context {field} contains an invalid snapshot"
            )
        if any(
            not isinstance(snapshot.get(key), str) for key in ("id", "title", "status")
        ):
            raise TurnContextSnapshotDecodeError(
                f"legacy V1 turn context {field} contains invalid snapshot identity"
            )
        if any(
            snapshot.get(key) is not None and not isinstance(snapshot.get(key), str)
            for key in digest_keys
        ):
            raise TurnContextSnapshotDecodeError(
                f"legacy V1 turn context {field} contains an invalid digest"
            )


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
