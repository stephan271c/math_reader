from __future__ import annotations

from dataclasses import dataclass

from app.chat.context.generated_context_event_types import ContextEvent
from app.chat.context.generated_metadata import GeneratedContextMetadata


@dataclass(frozen=True, slots=True)
class GeneratedContextMessageDraft:
    event: ContextEvent
    content: str
    metadata_json: GeneratedContextMetadata
