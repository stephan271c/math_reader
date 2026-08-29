"""Narrow client-side contract for optional host tool execution."""

from .client import HostToolClient, HostToolSyncClient
from .contracts import (
    HOST_TOOL_PROTOCOL_VERSION,
    HostToolCapabilities,
    HostToolHealth,
    HostToolJobResponse,
    MineruJobRequest,
    TexJobRequest,
    TexQuery,
)
from .spool import HostToolSpool

__all__ = [
    "HOST_TOOL_PROTOCOL_VERSION",
    "HostToolCapabilities",
    "HostToolClient",
    "HostToolHealth",
    "HostToolJobResponse",
    "HostToolSpool",
    "HostToolSyncClient",
    "MineruJobRequest",
    "TexJobRequest",
    "TexQuery",
]
