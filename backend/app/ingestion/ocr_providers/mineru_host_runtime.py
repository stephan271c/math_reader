"""MinerU raw execution through the narrow host-tool bridge."""

from __future__ import annotations

import logging

from app.core.config import Settings
from app.host_tools.client import HostToolClientError
from app.host_tools.contracts import MineruJobRequest
from app.host_tools.runtime import build_host_tool_client
from app.host_tools.spool import HostToolSpool, HostToolSpoolError

from .mineru_runtime import (
    MineruInvocationSettings,
    MineruRawOutput,
    MineruRuntimeError,
)


logger = logging.getLogger(__name__)


class HostMineruRawRunner:
    """Exchange fixed MinerU artifacts while keeping admission in the worker."""

    __slots__ = ("_invocation", "_settings", "_spool", "_timeout_seconds")

    def __init__(
        self,
        *,
        settings: Settings,
        invocation: MineruInvocationSettings = MineruInvocationSettings(),
    ) -> None:
        self._settings = settings
        self._invocation = invocation
        self._timeout_seconds = float(settings.ocr_task_soft_time_limit_seconds)
        self._spool = HostToolSpool(settings.host_tool_spool_root)

    async def run_pdf(self, source_pdf: bytes) -> MineruRawOutput:
        try:
            job = self._spool.publish_mineru_input(source_pdf)
        except (HostToolSpoolError, OSError) as exc:
            raise MineruRuntimeError("MinerU input could not be published.") from exc
        try:
            request = MineruJobRequest(
                job_id=job.job_id,
                method=self._invocation.method,
                backend=self._invocation.backend,
                effort=self._invocation.effort,
                timeout_seconds=self._timeout_seconds,
            )
            try:
                async with build_host_tool_client(self._settings) as client:
                    response = await client.run_mineru(request)
            except HostToolClientError as exc:
                raise MineruRuntimeError(
                    "MinerU host-tool execution was unavailable."
                ) from exc
            if response.status != "succeeded":
                logger.warning(
                    "MinerU host-tool execution failed.",
                    extra={
                        "ocr_provider": "mineru",
                        "host_tool_status": response.status,
                        "host_tool_code": response.code,
                    },
                )
                raise MineruRuntimeError(
                    f"MinerU host-tool job ended with status {response.status}."
                )
            try:
                raw = self._spool.read_mineru_result(job.job_id)
                markdown = raw.markdown.decode("utf-8")
            except (HostToolSpoolError, UnicodeError) as exc:
                raise MineruRuntimeError("MinerU produced malformed output.") from exc
            return MineruRawOutput(
                markdown=markdown,
                content_list=raw.content_list,
            )
        finally:
            try:
                self._spool.cleanup_job(job.job_id)
            except (HostToolSpoolError, OSError):
                logger.warning(
                    "MinerU host-tool spool cleanup failed.",
                    extra={"ocr_provider": "mineru"},
                )


__all__ = ["HostMineruRawRunner"]
