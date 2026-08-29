from __future__ import annotations

import os
from pathlib import Path

from app.core.config import Settings
from app.host_tools.runtime import (
    UnavailableHostToolRuntime,
    capture_host_tool_runtime,
)


async def test_agent_mode_treats_blank_transport_values_as_not_configured() -> None:
    settings = Settings(
        _env_file=None,
        host_tool_execution_mode="agent",
        host_tool_base_url="",
        host_tool_token="",
    )

    runtime = await capture_host_tool_runtime(settings)

    assert runtime == UnavailableHostToolRuntime("not_configured")


async def test_agent_mode_recovers_stale_spool_state_during_boot(
    tmp_path: Path,
) -> None:
    spool_root = tmp_path / "host-tool-jobs"
    stale_job = spool_root / ("a" * 32)
    stale_job.mkdir(parents=True)
    os.utime(stale_job, (1_000, 1_000))
    settings = Settings(
        _env_file=None,
        host_tool_execution_mode="agent",
        host_tool_base_url="",
        host_tool_token="",
        host_tool_spool_root=spool_root,
    )

    runtime = await capture_host_tool_runtime(settings)

    assert runtime == UnavailableHostToolRuntime("not_configured")
    assert not stale_job.exists()
