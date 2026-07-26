from __future__ import annotations

from uuid import uuid4

import pytest

from app.chat.runs.agent_runtime import AgentRuntimeOverride
from app.chat.runs.commands import (
    ChatEditCommand,
    ChatSubmitCommand,
    OmittedEditSelections,
)


@pytest.mark.parametrize("command_kind", ["submit", "edit"])
def test_chat_command_workspace_collections_are_detached_and_immutable(
    command_kind: str,
) -> None:
    document_id = uuid4()
    open_document_ids = [document_id]
    page_by_document_id = {document_id: 3}

    if command_kind == "submit":
        command = ChatSubmitCommand(
            message="question",
            message_id=uuid4(),
            selections=(),
            workspace_open_document_ids=open_document_ids,  # type: ignore[arg-type]
            workspace_active_document_id=document_id,
            workspace_page_by_document_id=page_by_document_id,
            agent_runtime_override=AgentRuntimeOverride(),
        )
    else:
        command = ChatEditCommand(
            message="edited question",
            selection_intent=OmittedEditSelections(),
            workspace_open_document_ids=open_document_ids,  # type: ignore[arg-type]
            workspace_active_document_id=document_id,
            workspace_page_by_document_id=page_by_document_id,
            agent_runtime_override=AgentRuntimeOverride(),
        )

    open_document_ids.clear()
    page_by_document_id.clear()

    assert command.workspace_open_document_ids == (document_id,)
    assert command.workspace_page_by_document_id == {document_id: 3}
    with pytest.raises(TypeError):
        command.workspace_page_by_document_id[document_id] = 7  # type: ignore[index]
