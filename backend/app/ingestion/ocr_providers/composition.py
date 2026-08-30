"""Current application-wide OCR provider composition."""

from __future__ import annotations

from app.core.config import Settings
from app.host_tools.client import AvailableHostToolSnapshot
from app.host_tools.contracts import describe_mineru_capability
from app.host_tools.runtime import (
    HostToolProcessState,
    UnavailableHostToolRuntime,
)
from app.ingestion.ocr_providers.contracts import (
    OcrProvider,
)
from app.ingestion.ocr_providers.mineru_runtime import MineruProcessState
from app.settings.application_preferences import get_process_boot_ocr_preference


def build_boot_ocr_provider(
    settings: Settings,
    *,
    mineru_process_state: MineruProcessState,
    host_tool_process_state: HostToolProcessState | None = None,
) -> OcrProvider:
    """Build the provider selected by the immutable process boot preference."""

    selected = get_process_boot_ocr_preference()
    if selected.provider == "glmocr":
        from app.ingestion.ocr_providers.glm import GlmOcrProvider
        from app.ingestion.ocr_providers.glm_runtime import GlmOcrRuntimeManager

        return GlmOcrProvider(
            settings,
            runtime_manager=GlmOcrRuntimeManager(settings),
        )

    from app.ingestion.ocr_providers.mineru import (
        MineruProvider,
        UnavailableMineruProvider,
    )
    from app.ingestion.ocr_providers.mineru_runtime import (
        AvailableMineruRuntime,
        MineruExecutionContext,
        MineruInvocationSettings,
        MineruRawRunner,
        UnavailableMineruRuntime,
    )

    if settings.host_tool_execution_mode == "agent":
        if host_tool_process_state is None:
            raise RuntimeError("Host-tool boot state is required in agent mode.")
        host_runtime = host_tool_process_state.runtime()
        configured_path: str | None = None
        if isinstance(host_runtime, AvailableHostToolSnapshot):
            mineru_capability = host_runtime.capabilities.mineru
            configured_path = mineru_capability.configured_path
            if mineru_capability.available:
                from app.ingestion.ocr_providers.mineru_host_runtime import (
                    HostMineruRawRunner,
                )

                return MineruProvider(HostMineruRawRunner(settings=settings))
            reason = (
                "Host-tool agent reports MinerU unavailable: "
                f"{describe_mineru_capability(mineru_capability)}."
            )
        elif isinstance(host_runtime, UnavailableHostToolRuntime):
            reason = f"Host-tool agent is {host_runtime.reason}."
        else:
            raise RuntimeError("Agent mode captured a direct host-tool runtime.")
        return UnavailableMineruProvider(
            UnavailableMineruRuntime(
                reason=reason,
                discovery_source="host_agent",
                configured_path=configured_path,
            )
        )

    readiness = mineru_process_state.readiness()
    if readiness is None:
        raise RuntimeError("MinerU boot preference has no captured MinerU runtime.")
    if isinstance(readiness, AvailableMineruRuntime):
        context = MineruExecutionContext(
            runtime=readiness,
            invocation=MineruInvocationSettings(),
        )
        return MineruProvider(MineruRawRunner(context, settings=settings))
    if isinstance(readiness, UnavailableMineruRuntime):
        return UnavailableMineruProvider(readiness)
    raise AssertionError("Captured MinerU runtime has an unsupported state.")
