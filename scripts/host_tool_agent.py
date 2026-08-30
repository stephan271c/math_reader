#!/usr/bin/env python3
"""Launch the narrow Math Reader optional host-tool agent."""

from __future__ import annotations

import argparse
from pathlib import Path
import signal
import sys


_BACKEND_ROOT = Path(__file__).resolve().parents[1] / "backend"
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))

from host_tool_agent.http import HostToolServer  # pyright: ignore[reportMissingImports]  # noqa: E402
from host_tool_agent.tools import load_configuration  # pyright: ignore[reportMissingImports]  # noqa: E402
from host_tool_agent.types import ConfigurationError  # pyright: ignore[reportMissingImports]  # noqa: E402


def main() -> int:
    argparse.ArgumentParser(
        description="Run the narrow Math Reader optional host-tool agent."
    ).parse_args()

    def stop(_signum: int, _frame: object) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    server: HostToolServer | None = None
    try:
        configuration = load_configuration()
        server = HostToolServer(configuration)
        server.serve_forever(poll_interval=0.2)
    except (ConfigurationError, OSError):
        return 2
    except KeyboardInterrupt:
        pass
    finally:
        if server is not None:
            server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
