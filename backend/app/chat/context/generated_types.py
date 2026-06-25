from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field

from app.chat.context.generated_context_event_types import ContextEvent
from app.chat.context.generated_metadata import GeneratedContextMetadata


@dataclass(frozen=True, slots=True, init=False)
class GeneratedContextMessageDraft:
    event: ContextEvent
    content: str
    _metadata_json: GeneratedContextMetadata = field(repr=False, compare=True)

    def __init__(
        self,
        event: ContextEvent,
        content: str,
        metadata_json: GeneratedContextMetadata,
    ) -> None:
        object.__setattr__(self, "event", event)
        object.__setattr__(self, "content", content)
        object.__setattr__(
            self,
            "_metadata_json",
            _copy_generated_context_metadata(metadata_json),
        )

    @property
    def metadata_json(self) -> GeneratedContextMetadata:
        return _copy_generated_context_metadata(self._metadata_json)


def _copy_generated_context_metadata(
    metadata_json: GeneratedContextMetadata,
) -> GeneratedContextMetadata:
    return deepcopy(metadata_json)
