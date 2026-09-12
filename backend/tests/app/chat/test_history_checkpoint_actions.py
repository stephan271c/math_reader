from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.chat.context.assistant_metadata import (
    AssistantMessageMetadata,
    AssistantTextPart,
    assistant_metadata_to_storage,
)
from app.chat.enums import ChatMessageRole
from app.chat.message_parts import (
    assistant_message_parts,
    human_message_parts,
    message_parts_to_storage,
)
from app.chat.models import ChatMessage
from app.chat.routes import _serialize_public_message


@pytest.mark.parametrize("owns_turn", [False, True])
def test_human_history_advertises_replay_only_for_owned_turns(owns_turn: bool) -> None:
    message_id = uuid4()
    message = ChatMessage(
        id=message_id,
        role=ChatMessageRole.human,
        turn_id=uuid4() if owns_turn else None,
        parts_json=message_parts_to_storage(
            human_message_parts(message_id=message_id, text="Inherited question")
        ),
    )

    public = _serialize_public_message(message).model_dump(mode="json")

    assert public["parts"][0]["text"] == "Inherited question"
    assert public.get("checkpoint_actions") == (None if owns_turn else "none")


@pytest.mark.parametrize(
    ("metadata", "owns_turn", "actions"),
    [
        (None, True, "none"),
        (AssistantMessageMetadata(), True, "none"),
        (AssistantMessageMetadata(checkpoint_id="unowned-checkpoint"), False, "none"),
        (AssistantMessageMetadata(checkpoint_id="owned-checkpoint"), True, None),
        (
            AssistantMessageMetadata(checkpoint_id="fork-seed", fork_seed=True),
            True,
            "fork",
        ),
    ],
)
def test_assistant_history_exposes_owned_actions_without_private_checkpoint_data(
    metadata: AssistantMessageMetadata | None,
    owns_turn: bool,
    actions: str | None,
) -> None:
    message_id = uuid4()
    message = ChatMessage(
        id=message_id,
        role=ChatMessageRole.ai,
        turn_id=uuid4() if owns_turn else None,
        metadata_json=(
            assistant_metadata_to_storage(metadata) if metadata is not None else None
        ),
        parts_json=message_parts_to_storage(
            assistant_message_parts(
                message_id=message_id,
                ui_parts=(
                    AssistantTextPart(
                        type="text", text="Inherited answer", state="done"
                    ),
                ),
            )
        ),
    )

    public = _serialize_public_message(message).model_dump(mode="json")

    assert public["parts"][0]["text"] == "Inherited answer"
    assert public.get("checkpoint_actions") == actions
    assert "checkpoint_id" not in public
    assert "fork_seed" not in public


@pytest.mark.parametrize("value", [None, False])
def test_fork_seed_marker_is_true_or_omitted(value: object) -> None:
    with pytest.raises(ValidationError):
        AssistantMessageMetadata.model_validate({"fork_seed": value})
