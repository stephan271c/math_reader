from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from uuid import uuid4

from fastapi.encoders import jsonable_encoder
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.models.chat import ChatRun, ChatThread
from app.models.enums import ChatMessageRole, ChatRunType
from app.repositories.threads import ThreadsRepository


def _encode_sse(event: str, payload: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, default=str)}\n\n"


class DeepAgentRunnerFactory:
    """Factory seam for later deepagents integration."""

    def build(self) -> None:
        return None


class StubAgentRunner:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.threads = ThreadsRepository(session)
        self.settings = get_settings()
        self.factory = DeepAgentRunnerFactory()

    async def prepare_run(
        self,
        *,
        thread: ChatThread,
        run_type: ChatRunType,
        user_content: str,
        request_payload: dict[str, object] | None,
        selection_context: dict[str, object] | None = None,
    ) -> tuple[ChatRun, str]:
        user_message = await self.threads.create_message(
            thread_id=thread.id,
            role=ChatMessageRole.user,
            content=user_content,
            selection_payload=(
                jsonable_encoder(request_payload) if run_type == ChatRunType.selection else None
            ),
            selection_context=jsonable_encoder(selection_context) if selection_context else None,
        )
        run = await self.threads.create_run(
            thread_id=thread.id,
            run_type=run_type,
            checkpoint_key=f"{thread.id}:{uuid4()}",
            request_payload=request_payload,
            user_message_id=user_message.id,
        )
        assistant_content = self.settings.stub_assistant_message
        if selection_context:
            assistant_content = (
                f"{assistant_content} Matched snippet preview: {selection_context['snippet'][:120]}"
            )
        assistant_message = await self.threads.create_message(
            thread_id=thread.id,
            role=ChatMessageRole.assistant,
            content=assistant_content,
        )
        await self.threads.attach_assistant_message(run, assistant_message.id)
        await self.session.commit()
        return run, assistant_content

    async def prepare_resume(self, *, thread: ChatThread, source_run: ChatRun) -> tuple[ChatRun, str]:
        run = await self.threads.create_run(
            thread_id=thread.id,
            run_type=ChatRunType.resume,
            checkpoint_key=source_run.checkpoint_key,
            request_payload={"resumed_from": str(source_run.id)},
            user_message_id=None,
        )
        assistant_content = (
            "Resume is not implemented yet. This is a scaffold continuation response."
        )
        assistant_message = await self.threads.create_message(
            thread_id=thread.id,
            role=ChatMessageRole.assistant,
            content=assistant_content,
        )
        await self.threads.attach_assistant_message(run, assistant_message.id)
        await self.session.commit()
        return run, assistant_content

    async def stream_response(
        self,
        *,
        run: ChatRun,
        content: str,
    ) -> AsyncIterator[str]:
        yield _encode_sse("run_started", {"run_id": run.id, "status": run.status})
        yield _encode_sse("heartbeat", {"run_id": run.id})
        yield _encode_sse("message_started", {"run_id": run.id})
        yield _encode_sse(
            "tool_start",
            {"run_id": run.id, "tool_name": "rag_search", "status": "stubbed"},
        )
        await asyncio.sleep(0)
        yield _encode_sse(
            "tool_result",
            {"run_id": run.id, "tool_name": "rag_search", "result": []},
        )
        for chunk in self._chunk_text(content, size=48):
            yield _encode_sse("text_delta", {"run_id": run.id, "delta": chunk})
            await asyncio.sleep(0)
        yield _encode_sse("message_completed", {"run_id": run.id})
        yield _encode_sse("run_completed", {"run_id": run.id, "status": "completed"})

    @staticmethod
    def _chunk_text(value: str, *, size: int) -> list[str]:
        return [value[index : index + size] for index in range(0, len(value), size)] or [""]
