from __future__ import annotations

from app.chat.context.generated_context_event_types import ContextEvent
from app.chat.context.generated_metadata import GeneratedContextMetadata
from app.chat.context.generated_snapshots import hydrate_generated_context_snapshot
from app.chat.context.generated_types import GeneratedContextMessageDraft


def generated_context_draft(
    *,
    event: ContextEvent,
    content: str,
    metadata_json: GeneratedContextMetadata,
) -> GeneratedContextMessageDraft:
    """Build a typed draft from canonical metadata for persistence fixtures."""

    return GeneratedContextMessageDraft(
        snapshot=hydrate_generated_context_snapshot(event, metadata_json),
        content=content,
    )
