"""Keep native file eviction while describing Math Reader's line-number reader."""

from collections.abc import Awaitable, Callable
from typing import Any

from deepagents.middleware.filesystem import FilesystemMiddleware
from langchain.agents.middleware import (
    ExtendedModelResponse,
    ModelRequest,
    ModelResponse,
)
from langchain_core.messages import HumanMessage


_NATIVE_PAGINATION_GUIDANCE = (
    "You can read the full content using the read_file tool with pagination "
    "(offset and limit parameters)."
)
_READ_LINE_GUIDANCE = (
    "Read the saved content with read_file using start_line and limit. "
    "The first line is start_line=1."
)


class PdfChatFilesystemMiddleware(FilesystemMiddleware):
    """Adapt model-only eviction notices through the public wrapping hooks.

    Native middleware still writes the full content, preserves media and builds
    the preview, then returns its original checkpoint update. Only its generated
    pagination sentence changes to match the application reader's arguments.
    """

    @property
    def name(self) -> str:
        # Deep Agents replaces its default middleware by this public identity.
        return "FilesystemMiddleware"

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any] | ExtendedModelResponse[Any]:
        return super().wrap_model_call(
            request, lambda prepared: handler(_with_read_line_guidance(prepared))
        )

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any] | ExtendedModelResponse[Any]:
        async def read_with_line_numbers(
            prepared: ModelRequest[Any],
        ) -> ModelResponse[Any]:
            return await handler(_with_read_line_guidance(prepared))

        return await super().awrap_model_call(request, read_with_line_numbers)


def _with_read_line_guidance(request: ModelRequest[Any]) -> ModelRequest[Any]:
    messages = []
    for message in request.messages:
        if not isinstance(message, HumanMessage) or not message.additional_kwargs.get(
            "lc_evicted_to"
        ):
            messages.append(message)
            continue
        heading = (
            "Message content too large and was saved to the filesystem at: "
            f"{message.additional_kwargs['lc_evicted_to']}\n\n"
        )
        native_notice = heading + _NATIVE_PAGINATION_GUIDANCE
        read_notice = heading + _READ_LINE_GUIDANCE
        content = message.content
        if isinstance(content, str) and content.startswith(native_notice):
            content = content.replace(native_notice, read_notice, 1)
        elif isinstance(content, list) and content:
            # Native eviction puts its single generated text block first and
            # retains the remaining media blocks verbatim.
            notice = content[0]
            if (
                isinstance(notice, dict)
                and notice.get("type") == "text"
                and notice["text"].startswith(native_notice)
            ):
                content = [
                    {
                        **notice,
                        "text": notice["text"].replace(native_notice, read_notice, 1),
                    },
                    *content[1:],
                ]
        messages.append(message.model_copy(update={"content": content}))
    return request.override(messages=messages)
