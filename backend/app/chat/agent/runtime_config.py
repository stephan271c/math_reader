"""RunnableConfig helpers for namespaced PDF chat checkpoints."""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig


PDF_CHAT_CHECKPOINT_NS = "pdf_chat_agent_v1"
# LangGraph interprets an omitted checkpoint id as the raw latest checkpoint.
# Supplying this reserved, impossible-to-generate id explicitly starts a new
# root branch while retaining the app thread's checkpoint scope.
PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID = "00000000-0000-0000-0000-000000000000"
CHAT_THREAD_ID_METADATA_KEY = "chat_thread_id"
PDF_CHAT_CHECKPOINT_NS_METADATA_KEY = "pdf_chat_checkpoint_ns"
CHAT_TURN_ID_METADATA_KEY = "chat_turn_id"
CHAT_ASSISTANT_RUN_ID_METADATA_KEY = "chat_assistant_run_id"
CHAT_CHECKPOINT_KIND_METADATA_KEY = "chat_checkpoint_kind"
CHAT_HUMAN_MESSAGE_ID_METADATA_KEY = "chat_human_message_id"
PDF_CHAT_TURN_INPUT_CHECKPOINT_KIND = "turn_input"


def pdf_chat_agent_config(
    thread_id: str,
    *,
    checkpoint_id: str | None = None,
    turn_id: str | None = None,
    assistant_run_id: str | None = None,
) -> RunnableConfig:
    """Build LangGraph config with app chat ids in checkpoint metadata.

    LangGraph's thread id is namespaced separately from the app thread id so
    new agent runtime versions can coexist with older checkpoint spaces.
    """
    if checkpoint_id is not None and (
        not isinstance(checkpoint_id, str) or not checkpoint_id.strip()
    ):
        raise ValueError("Checkpoint id must be a nonblank string.")

    configurable: dict[str, Any] = {
        "thread_id": f"{PDF_CHAT_CHECKPOINT_NS}:{thread_id}",
        "checkpoint_ns": "",
    }
    if checkpoint_id is not None:
        configurable["checkpoint_id"] = checkpoint_id

    metadata: dict[str, Any] = {
        CHAT_THREAD_ID_METADATA_KEY: thread_id,
        PDF_CHAT_CHECKPOINT_NS_METADATA_KEY: PDF_CHAT_CHECKPOINT_NS,
    }
    if turn_id is not None:
        metadata[CHAT_TURN_ID_METADATA_KEY] = turn_id
    if assistant_run_id is not None:
        metadata[CHAT_ASSISTANT_RUN_ID_METADATA_KEY] = assistant_run_id

    return {
        "configurable": configurable,
        "metadata": metadata,
    }


def pdf_chat_turn_input_config(
    thread_id: str,
    *,
    checkpoint_id: str | None,
    turn_id: str,
    human_message_id: str,
) -> RunnableConfig:
    """Build config for one durable, pre-model turn-input checkpoint."""

    config = pdf_chat_agent_config(
        thread_id,
        checkpoint_id=checkpoint_id,
        turn_id=turn_id,
    )
    metadata = dict(config.get("metadata") or {})
    metadata[CHAT_CHECKPOINT_KIND_METADATA_KEY] = PDF_CHAT_TURN_INPUT_CHECKPOINT_KIND
    metadata[CHAT_HUMAN_MESSAGE_ID_METADATA_KEY] = human_message_id
    config["metadata"] = metadata
    return config


__all__ = [
    "CHAT_ASSISTANT_RUN_ID_METADATA_KEY",
    "CHAT_CHECKPOINT_KIND_METADATA_KEY",
    "CHAT_HUMAN_MESSAGE_ID_METADATA_KEY",
    "CHAT_THREAD_ID_METADATA_KEY",
    "CHAT_TURN_ID_METADATA_KEY",
    "PDF_CHAT_CHECKPOINT_NS",
    "PDF_CHAT_CHECKPOINT_NS_METADATA_KEY",
    "PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID",
    "PDF_CHAT_TURN_INPUT_CHECKPOINT_KIND",
    "pdf_chat_agent_config",
    "pdf_chat_turn_input_config",
]
