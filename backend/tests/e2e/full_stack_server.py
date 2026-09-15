"""Disposable real API server for the production-mode browser contract."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Sequence
from typing import Any

import uvicorn
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool
from sqlalchemy import insert, text

import app.chat.agent.runtime as agent_runtime
from app.chat.initial_title import InitialChatTitleService
from app.core.config import get_settings
import app.db.models  # noqa: F401
from app.db.base import Base
from app.llm_registry.contracts import ApiKeySecret, DiscoveredModel
from app.llm_registry.discovery_overlay import (
    DiscoveredModelAdmission,
    DiscoveryObservation,
    encode_discovery_overlay,
)
from app.llm_registry.model_capabilities import (
    CapabilitySourceRef,
    build_model_capabilities,
)
from app.llm_registry.models import (
    LlmProvider,
    LlmProviderConnection,
    LlmProviderModel,
    LlmTaskSelection,
)
from app.llm_registry.secret_store import LlmApiKeySecretStore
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


def _create_browser_title_model(**kwargs: Any) -> BaseChatModel:
    del kwargs
    return FakeMessagesListChatModel(
        responses=[AIMessage(content="Browser conversation")]
    )


class BrowserInitialChatTitleService(InitialChatTitleService):
    def __init__(
        self, session_factory: Any, mutation_authority: Any, *, settings: Any
    ) -> None:
        super().__init__(
            session_factory,
            mutation_authority,
            settings=settings,
            model_factory=_create_browser_title_model,
        )


import app.main as app_main  # noqa: E402

# Initial titles have their own model factory outside the chat graph.
app_main.InitialChatTitleService = BrowserInitialChatTitleService
app = app_main.create_app()


async def _reset_database() -> None:
    engine = create_async_engine(
        get_settings().database_url,
        hide_parameters=True,
        poolclass=NullPool,
    )
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.drop_all)
            await connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            await connection.execute(
                text("CREATE EXTENSION IF NOT EXISTS pg_textsearch CASCADE")
            )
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
            # The real composer and admission path require a configured symbolic
            # route. Its graph still runs the local echo model installed above.
            model = DiscoveredModel("playwright-echo", "Browser echo model")
            secrets = LlmApiKeySecretStore(get_settings().llm_secret_encryption_key)
            await connection.execute(
                insert(LlmProviderConnection).values(
                    provider_slug="openai",
                    api_key_ciphertext=secrets.seal(
                        ApiKeySecret("playwright-echo-key")
                    ).storage_value(),
                    enabled=True,
                    discovery_overlay_json=encode_discovery_overlay(
                        DiscoveryObservation(
                            membership=(model,),
                            admissions=(
                                DiscoveredModelAdmission(
                                    model=model,
                                    capabilities=build_model_capabilities(
                                        supported_protocols=("chat_completions",),
                                        preferred_protocol="chat_completions",
                                        reasoning_control=None,
                                        sources=(
                                            CapabilitySourceRef(
                                                "remote", "browser-echo"
                                            ),
                                        ),
                                    ),
                                ),
                            ),
                        )
                    ),
                )
            )
            await connection.execute(
                insert(LlmProviderModel).values(
                    provider_slug="openai",
                    remote_model_id="playwright-echo",
                    display_name="Browser echo model",
                    discovery_source="remote",
                    enabled=True,
                )
            )
            await connection.execute(
                insert(LlmTaskSelection).values(
                    task_kind="agent_chat",
                    provider_slug="openai",
                    remote_model_id="playwright-echo",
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
