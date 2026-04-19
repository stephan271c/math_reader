from __future__ import annotations

import asyncio
import os
import socket
from contextlib import closing
from pathlib import Path

import httpx
from sqlalchemy.ext.asyncio import create_async_engine

import app.models  # noqa: F401
from app.db.base import Base


def _find_free_port() -> int:
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


async def _wait_for_server(base_url: str, timeout: float = 30.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    async with httpx.AsyncClient(base_url=base_url, timeout=2.0) as client:
        while True:
            try:
                response = await client.get("/info")
                if response.is_success:
                    return
            except httpx.HTTPError:
                pass
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError(f"Timed out waiting for LangGraph server at {base_url}")
            await asyncio.sleep(0.25)


async def test_langgraph_dev_server_exposes_info_and_mounted_fastapi(tmp_path: Path) -> None:
    database_path = tmp_path / "langgraph-server.sqlite3"
    database_url = f"sqlite+aiosqlite:///{database_path}"
    sync_database_url = f"sqlite:///{database_path}"
    engine = create_async_engine(database_url)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    await engine.dispose()

    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ | {
        "DATABASE_URL": database_url,
        "SYNC_DATABASE_URL": sync_database_url,
        "PDF_CHAT_TEST_MODE": "echo",
    }
    process = await asyncio.create_subprocess_exec(
        str(Path.cwd() / ".venv" / "bin" / "langgraph"),
        "dev",
        "--config",
        str(Path.cwd() / "langgraph.json"),
        "--port",
        str(port),
        "--no-browser",
        "--no-reload",
        cwd=str(Path.cwd()),
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )

    try:
        await _wait_for_server(base_url)

        async with httpx.AsyncClient(base_url=base_url, timeout=20.0) as client:
            info = await client.get("/info")
            assert info.status_code == 200

            project = (
                await client.post("/api/v1/projects", json={"name": "Server smoke"})
            ).json()
            assert project["name"] == "Server smoke"

            thread = (
                await client.post(
                    "/threads",
                    json={"metadata": {"project_id": project["id"], "document_ids": []}},
                )
            ).json()
            assert thread["thread_id"]

            first = await client.post(
                f"/threads/{thread['thread_id']}/runs/stream",
                json={
                    "assistant_id": "pdf_chat",
                    "input": {"messages": [{"role": "user", "content": "Hello graph"}]},
                    "context": {
                        "project_id": project["id"],
                        "document_ids": [],
                        "selection": None,
                        "agentModel": None,
                        "agentApiKey": None,
                        "agentBaseUrl": None,
                    },
                    "stream_mode": ["values"],
                },
            )
            assert first.status_code == 200
            assert "event: values" in first.text
            assert "Echo: Hello graph" in first.text

            second = await client.post(
                f"/threads/{thread['thread_id']}/runs/stream",
                json={
                    "assistant_id": "pdf_chat",
                    "input": {"messages": [{"role": "user", "content": "Second turn"}]},
                    "context": {
                        "project_id": project["id"],
                        "document_ids": [],
                        "selection": None,
                        "agentModel": None,
                        "agentApiKey": None,
                        "agentBaseUrl": None,
                    },
                    "stream_mode": ["values"],
                },
            )
            assert second.status_code == 200
            assert "Echo: Second turn" in second.text
            assert "Echo: Hello graph" in second.text
    finally:
        if process.returncode is None:
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), timeout=10)
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()
