from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.checkpoint_history import (
    CheckpointTurnReplay,
    PdfChatCheckpointHistory,
)
from app.chat.agent.runtime_config import pdf_chat_agent_config
from app.chat.checkpoints import CanonicalCheckpointError, CanonicalCheckpointRef
from app.chat.context.checkpoint_context import (
    CheckpointContextResult,
)
from app.chat.models import ChatMessage
from doc_processing.layout.alignment.alignment_policy import (
    ALIGNMENT_POLICY_PROVENANCE_VERSION,
    ALIGNMENT_POLICY_ID,
    ALIGNMENT_POLICY_IMPLEMENTATION_VERSION,
    ALIGNMENT_NORMALIZATION_PROFILE_ID,
)
from doc_processing.layout.artifacts.pdf_line_index import PDF_LINE_INDEX_VERSION
from doc_processing.selection.alignment import ALIGNMENT_VERSION
from tests.app.chat_agent_helpers import (
    ScriptedToolChatModel,
    _pdf_chat_model_call_context,
    create_test_pdf_chat_agent,
)


class _FakeCheckpointHistory:
    def __init__(
        self,
        *,
        before_human_checkpoint_id: str | None = "cp-before-human",
        replay_human_content: str = "checkpoint human input",
        checkpoint_context: CheckpointContextResult | None = None,
    ) -> None:
        self.before_human_checkpoint_id = before_human_checkpoint_id
        self.before_human_checkpoint_ref = (
            None
            if before_human_checkpoint_id is None
            else CanonicalCheckpointRef(
                checkpoint_id=before_human_checkpoint_id,
                turn_id=uuid4(),
                producer_assistant_run_id=uuid4(),
            )
        )
        self.before_turn_calls: list[tuple[UUID, UUID]] = []
        self.replay_allow_clean_root_calls: list[bool] = []
        self.input_checkpoint_calls: list[tuple[UUID, UUID, str]] = []
        self.replay_human_content = replay_human_content
        self.resolved_head_ref: CanonicalCheckpointRef | None = None
        self.checkpoint_context = (
            checkpoint_context
            if checkpoint_context is not None
            else CheckpointContextResult.pre_sidecar()
        )

    async def latest_turn_replay_base(
        self,
        *,
        thread_id: UUID,
        canonical_final_assistant: ChatMessage,
    ) -> CanonicalCheckpointRef | None:
        turn_id = canonical_final_assistant.turn_id
        assert turn_id is not None
        self.before_turn_calls.append((thread_id, turn_id))
        return self.before_human_checkpoint_ref

    async def resolve_canonical_head(
        self,
        *,
        thread_id: UUID,
        assistant_message: ChatMessage,
    ) -> CanonicalCheckpointRef:
        del thread_id
        turn_id = assistant_message.turn_id
        assert turn_id is not None
        self.resolved_head_ref = CanonicalCheckpointRef(
            checkpoint_id=self.before_human_checkpoint_id or "cp-after-assistant",
            turn_id=UUID(str(turn_id)),
            producer_assistant_run_id=UUID(str(assistant_message.id)),
        )
        return self.resolved_head_ref

    async def context_facts_for_checkpoint(
        self,
        *,
        thread_id: UUID,
        ref: CanonicalCheckpointRef,
    ) -> CheckpointContextResult:
        del thread_id, ref
        return self.checkpoint_context

    async def replay_turn_input(
        self,
        *,
        thread_id: UUID,
        canonical_final_assistant: ChatMessage,
        human_message_id: UUID,
        replacement_human_content: str | None = None,
        allow_clean_root: bool = False,
    ) -> CheckpointTurnReplay:
        turn_id = canonical_final_assistant.turn_id
        assert turn_id is not None
        self.before_turn_calls.append((thread_id, turn_id))
        self.replay_allow_clean_root_calls.append(allow_clean_root)
        if self.before_human_checkpoint_ref is None and not allow_clean_root:
            raise CanonicalCheckpointError("Checkpoint ancestry is truncated.")
        return CheckpointTurnReplay(
            base=None if allow_clean_root else self.before_human_checkpoint_ref,
            messages=(
                SystemMessage(content="checkpoint context"),
                HumanMessage(
                    content=replacement_human_content or self.replay_human_content,
                    id=str(human_message_id),
                ),
            ),
        )

    async def replay_turn_input_checkpoint(
        self,
        *,
        thread_id: UUID,
        human_message: ChatMessage,
        expected_base: CanonicalCheckpointRef | None,
        replacement_human_content: str | None = None,
        allow_clean_root: bool = False,
    ) -> CheckpointTurnReplay:
        checkpoint_id = human_message.input_checkpoint_id
        assert checkpoint_id is not None
        self.input_checkpoint_calls.append((thread_id, human_message.id, checkpoint_id))
        self.replay_allow_clean_root_calls.append(allow_clean_root)
        return CheckpointTurnReplay(
            base=expected_base,
            messages=(
                SystemMessage(content="checkpoint context"),
                HumanMessage(
                    content=replacement_human_content or self.replay_human_content,
                    id=str(human_message.id),
                ),
            ),
        )


async def seed_rich_checkpoint_turn(
    checkpointer: BaseCheckpointSaver,
    *,
    session_factory: async_sessionmaker[AsyncSession],
    thread_id: UUID,
    turn_id: UUID,
    human_message_id: UUID,
    assistant_message_id: UUID,
    human_content: str,
    assistant_message: AIMessage,
    checkpoint_ref: CanonicalCheckpointRef | None = None,
) -> CanonicalCheckpointRef:
    """Run one genuine graph turn and resolve its exact canonical rich head."""

    response = assistant_message.model_copy(
        deep=True,
        update={"id": str(assistant_message_id)},
    )
    agent = create_test_pdf_chat_agent(
        model=ScriptedToolChatModel(responses=[response]),
        checkpointer=checkpointer,
        session_factory=session_factory,
    )
    await agent.ainvoke(
        {"messages": [HumanMessage(content=human_content, id=str(human_message_id))]},
        config=pdf_chat_agent_config(
            str(thread_id),
            checkpoint_id=(
                checkpoint_ref.checkpoint_id if checkpoint_ref is not None else None
            ),
            turn_id=str(turn_id),
            assistant_run_id=str(assistant_message_id),
        ),
        context=_pdf_chat_model_call_context(
            project_id=str(uuid4()),
            correlation_thread_id=str(thread_id),
            correlation_chat_message_id=str(assistant_message_id),
            correlation_chat_turn_id=str(turn_id),
        ),
    )
    return await PdfChatCheckpointHistory(
        checkpointer=checkpointer
    ).canonical_ref_for_completed_assistant(
        thread_id=thread_id,
        turn_id=turn_id,
        assistant_run_id=assistant_message_id,
    )


def _page_alignment_json(
    *,
    document_id: UUID,
    page_index: int,
    pipeline_generation_id: UUID,
    lines: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "source_alignment_version": ALIGNMENT_VERSION,
        "alignment_policy_id": ALIGNMENT_POLICY_ID,
        "alignment_policy_provenance_version": ALIGNMENT_POLICY_PROVENANCE_VERSION,
        "alignment_policy_implementation_version": ALIGNMENT_POLICY_IMPLEMENTATION_VERSION,
        "normalization_profile_id": ALIGNMENT_NORMALIZATION_PROFILE_ID,
        "pdf_line_index_version": PDF_LINE_INDEX_VERSION,
        "document_id": str(document_id),
        "page_index": page_index,
        "pipeline_generation_id": str(pipeline_generation_id),
        "page": {"page_index": page_index, "width": 360.0, "height": 400.0},
        "lines": lines,
        "build_summary": {
            "line_count": len(lines),
            "mapped_line_count": sum(
                1 for line in lines if line.get("markdown_fragments")
            ),
        },
    }


def _selection(document_id: UUID | None = None) -> dict:
    return {
        "document_id": str(document_id or uuid4()),
        "text": "selected text",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
    }


def _expected_selection(selection: dict) -> dict:
    return {
        "document_id": selection["document_id"],
        "text": "selected text",
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 1.0, "y0": 2.0, "x1": 3.0, "y1": 4.0}],
            }
        ],
    }
