"""Disposable Redis service for admission tests; never uses the app broker."""

import asyncio
import shutil
import subprocess

import pytest
import pytest_asyncio
from redis.asyncio import Redis

from tests.safety import sanitized_subprocess_env


@pytest_asyncio.fixture
async def redis_server_url(tmp_path):
    executable = shutil.which("redis-server")
    if executable is None:
        pytest.skip("redis-server is required for the shared admission contract")
    socket_path = tmp_path / "redis.sock"
    process = subprocess.Popen(
        [
            executable,
            "--port",
            "0",
            "--unixsocket",
            str(socket_path),
            "--save",
            "",
            "--appendonly",
            "no",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=sanitized_subprocess_env(),
    )
    client = Redis(unix_socket_path=str(socket_path), decode_responses=True)
    try:
        async with asyncio.timeout(5):
            while not socket_path.exists():
                assert process.poll() is None
                await asyncio.sleep(0.01)
        await client.ping()
        yield f"unix://{socket_path}"
    finally:
        await client.aclose()
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
