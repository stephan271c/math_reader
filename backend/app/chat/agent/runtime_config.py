from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig


PDF_CHAT_CHECKPOINT_NS = "pdf_chat_agent_v2"
CHAT_THREAD_ID_METADATA_KEY = "chat_thread_id"
PDF_CHAT_CHECKPOINT_NS_METADATA_KEY = "pdf_chat_checkpoint_ns"
CHAT_TURN_ID_METADATA_KEY = "chat_turn_id"


def pdf_chat_agent_config(
    thread_id: str,
    *,
    checkpoint_id: str | None = None,
    turn_id: str | None = None,
) -> RunnableConfig:
    # Prefix thread_id so LangChain checkpoint memory ignores old unnamespaced
    # state from the previous agent implementation.
    configurable: dict[str, Any] = {
        "thread_id": f"{PDF_CHAT_CHECKPOINT_NS}:{thread_id}",
    }
    if checkpoint_id is not None:
        configurable["checkpoint_id"] = checkpoint_id

    metadata: dict[str, Any] = {
        CHAT_THREAD_ID_METADATA_KEY: thread_id,
        PDF_CHAT_CHECKPOINT_NS_METADATA_KEY: PDF_CHAT_CHECKPOINT_NS,
    }
    if turn_id is not None:
        metadata[CHAT_TURN_ID_METADATA_KEY] = turn_id

    return {
        "configurable": configurable,
        "metadata": metadata,
    }
