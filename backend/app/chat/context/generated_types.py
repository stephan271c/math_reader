from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from app.chat.context.generated_context_event_types import ContextEvent
from app.chat.context.generated_metadata import GeneratedContextMetadata
from app.chat.context.generated_snapshots import GeneratedContextSnapshot


@dataclass(frozen=True, slots=True)
class GeneratedContextMessageDraft:
    """One typed event snapshot plus its frozen model-visible rendering."""

    snapshot: GeneratedContextSnapshot
    content: str

    @property
    def event(self) -> ContextEvent:
        return self.snapshot.event

    @property
    def metadata_json(self) -> GeneratedContextMetadata:
        return self.snapshot.to_metadata()


@dataclass(frozen=True, slots=True)
class FrozenGeneratedContextMessage:
    """Projected persisted context used only for byte-exact prompt replay."""

    message_id: UUID
    event: ContextEvent
    content: str


@dataclass(frozen=True, slots=True)
class MetadataFreeGeneratedContextMessageDraft:
    """A frozen generated row whose structured facts have another authority."""

    event: ContextEvent
    content: str

    @property
    def metadata_json(self) -> None:
        return None


type PersistableGeneratedContextMessageDraft = (
    GeneratedContextMessageDraft | MetadataFreeGeneratedContextMessageDraft
)
