"""Complete checkpoints for the app's canonical replay and fork readers."""

from typing import Annotated, NotRequired, Required

from deepagents.backends.protocol import FileData
from deepagents.graph import DeepAgentState
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


def merge_checkpoint_files(
    current: dict[str, FileData], updates: dict[str, FileData | None]
) -> dict[str, FileData]:
    files = dict(current)
    for path, content in updates.items():
        if content is None:
            files.pop(path, None)
        else:
            files[path] = content
    return files


class PdfChatCheckpointState(DeepAgentState):
    """Retain complete values instead of Deep Agents' delta-only checkpoints.

    Canonical history and forking inspect checkpoint payloads directly and also
    reopen pre-existing LangChain conversations. Both messages and working files
    must be self-contained at every checkpoint selected by the SQL transcript.
    """

    messages: Required[Annotated[list[AnyMessage], add_messages]]
    files: NotRequired[Annotated[dict[str, FileData], merge_checkpoint_files]]
