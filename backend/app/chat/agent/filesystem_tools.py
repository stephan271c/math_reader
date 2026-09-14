"""Math Reader's text-only virtual-file bindings and PDF location extension."""

from deepagents.backends.protocol import BackendProtocol
from deepagents.middleware.filesystem import FilesystemMiddleware
from langchain.tools import ToolRuntime, tool
from langchain_core.messages import ToolMessage
from pydantic import ConfigDict
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.project_files.backends import read_file_at_location
from app.chat.agent.filesystem_middleware import PdfChatFilesystemMiddleware
from app.chat.assistant_payloads import AssistantReadFileInput
from app.chat.read_file_location import ReadFileLocation
from app.chat.context.types import PdfChatModelCallContext
from app.chat.tool_contract import TOOL_DESCRIPTIONS


class _ReadFileRuntimeInput(AssistantReadFileInput):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    runtime: ToolRuntime[PdfChatModelCallContext]


def build_pdf_chat_filesystem(
    *,
    backend: BackendProtocol,
    session_factory: async_sessionmaker[AsyncSession],
) -> FilesystemMiddleware:
    filesystem = PdfChatFilesystemMiddleware(
        backend=backend,
        tools=["ls", "read_file", "write_file", "edit_file"],
        custom_tool_descriptions=TOOL_DESCRIPTIONS,
        # Application compaction owns context budgets; retain structured results.
        tool_token_limit_before_evict=None,
    )

    @tool(args_schema=_ReadFileRuntimeInput, description=TOOL_DESCRIPTIONS["read_file"])
    async def read_file(
        runtime: ToolRuntime[PdfChatModelCallContext],
        file_path: str | None = None,
        start_line: int = 1,
        limit: int = 100,
        location: ReadFileLocation | None = None,
    ) -> ToolMessage:
        """Read a known virtual source position and retain its exact evidence."""
        if location is not None:
            file_path, result = await read_file_at_location(
                session_factory=session_factory,
                file_path=file_path,
                location=location,
                limit=limit,
            )
        else:
            assert file_path is not None  # Admitted by AssistantReadFileInput.
            # The library backend uses skipped-line counts; the tool uses lines.
            result = await backend.aread(file_path, offset=start_line - 1, limit=limit)
        if result.error:
            error = result.error
            # StateBackend reports its skipped-line count in out-of-range errors.
            native_position = f"Line offset {start_line - 1}"
            if error.startswith(native_position + " exceeds file length ("):
                error = error.replace(native_position, f"Start line {start_line}", 1)
            content = f"Error: {error}"
        elif result.file_data is None:
            raise RuntimeError(
                "Virtual source read returned neither text nor an error."
            )
        else:
            resolved_start_line = result.start_line or start_line
            next_line = (
                result.next_offset + 1 if result.next_offset is not None else None
            )
            content = f"File: {file_path}; start_line={resolved_start_line}"
            if result.start_line is not None:
                content += f"; end_line={result.end_line}"
            content += f"; next_line={next_line}"
            if result.no_lines_requested:
                content += (
                    "\n\nNo source lines requested; use a positive limit to read text."
                )
            else:
                content += "\n\n" + (
                    result.file_data["content"] or "No text at this source position."
                )
            if next_line is not None:
                content += (
                    f"\n\nContinue with read_file(file_path={file_path!r}, "
                    f"start_line={next_line})."
                )
        return ToolMessage(
            content=content,
            name="read_file",
            tool_call_id=runtime.tool_call_id,
            status="error" if result.error else "success",
        )

    # The supported middleware tool list is also the executable ToolNode input.
    # Replace the generic reader with the application's typed text reader.
    filesystem.tools = [
        read_file if item.name == "read_file" else item for item in filesystem.tools
    ]
    return filesystem
