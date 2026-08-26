"""Disposable real API server for the production-mode browser contract."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Sequence
from typing import Any

import uvicorn
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool
from sqlalchemy import insert

import app.chat.agent.runtime as agent_runtime
from app.core.config import get_settings
import app.db.models  # noqa: F401
from app.db.base import Base
from app.llm_registry.models import LlmProvider
from tests.app.chat_agent_helpers import create_test_pdf_chat_agent


class BrowserEchoChatModel(BaseChatModel):
    """Exercise the real chat graph while keeping the browser lane hermetic."""

    @property
    def _llm_type(self) -> str:
        return "playwright-full-stack-echo"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, run_manager, kwargs
        text = _latest_human_text(messages)
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=f"Echo: {text}"))]
        )

    def bind_tools(
        self,
        tools: Sequence[Any],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> BaseChatModel:
        del tools, tool_choice, kwargs
        return self


def _latest_human_text(messages: Sequence[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return str(message.content)
    return ""


def _create_browser_agent(
    *,
    arxiv_research_service: Any,
    checkpointer: Any,
    session_factory: Any,
    settings: Any,
    embedding_runtime: Any,
) -> Any:
    del arxiv_research_service, settings, embedding_runtime
    return create_test_pdf_chat_agent(
        model=BrowserEchoChatModel(),
        checkpointer=checkpointer,
        session_factory=session_factory,
    )


agent_runtime.create_pdf_chat_agent = _create_browser_agent

from app.main import create_app  # noqa: E402

app = create_app()


async def _reset_database() -> None:
    engine = create_async_engine(
        get_settings().database_url,
        hide_parameters=True,
        poolclass=NullPool,
    )
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.drop_all)
            await connection.run_sync(Base.metadata.create_all)
            await connection.execute(
                insert(LlmProvider).values(
                    slug="openai",
                    display_name="OpenAI",
                    adapter_family="openai",
                    default_base_url="https://api.openai.com/v1",
                    discovery_capability="remote",
                )
            )
    finally:
        await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", required=True, type=int)
    arguments = parser.parse_args()
    asyncio.run(_reset_database())
    uvicorn.run(app, host="127.0.0.1", port=arguments.port, log_level="warning")


if __name__ == "__main__":
    main()
