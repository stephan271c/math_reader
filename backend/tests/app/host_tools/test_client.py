from __future__ import annotations

import asyncio
import json
import logging
from threading import Event, Thread
import time

import httpx
import pytest

from app.host_tools.client import (
    AvailableHostToolSnapshot,
    HostToolClient,
    HostToolProtocolError,
    UnavailableHostToolSnapshot,
    HostToolSyncClient,
)
from app.host_tools.contracts import MineruJobRequest, TexJobRequest


TOKEN = "t" * 32
JOB_ID = "b" * 32


def _capabilities() -> dict[str, object]:
    return {
        "protocol_version": 2,
        "status": "ok",
        "mineru": {
            "available": False,
            "version": None,
            "configured_path": None,
            "executable": None,
            "discovery_source": "path",
            "attempts": [],
            "diagnostic": "path_not_found",
        },
        "tex": {
            "pdflatex": {"available": True, "version": "pdfTeX 3.14"},
            "lualatex": {"available": False, "version": None},
            "synctex": {"available": True, "version": "1.5"},
            "xelatex": {"available": False, "version": None},
            "latex": {"available": False, "version": None},
        },
    }


async def test_capabilities_are_authenticated_and_snapshotted_once() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=_capabilities())

    async_client = httpx.AsyncClient(
        base_url="http://agent.test:8765",
        transport=httpx.MockTransport(handler),
    )
    client = HostToolClient(
        base_url="http://agent.test:8765",
        token=TOKEN,
        http_client=async_client,
    )
    try:
        first = await client.capture_capability_snapshot()
        second = await client.capture_capability_snapshot()
    finally:
        await async_client.aclose()

    assert isinstance(first, AvailableHostToolSnapshot)
    assert second is first
    assert len(requests) == 1
    assert requests[0].headers["Authorization"] == f"Bearer {TOKEN}"


async def test_incompatible_capability_failure_is_also_snapshotted_once() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"protocol_version": 999})

    async_client = httpx.AsyncClient(
        base_url="http://agent.test:8765",
        transport=httpx.MockTransport(handler),
    )
    client = HostToolClient(
        base_url="http://agent.test:8765",
        token=TOKEN,
        http_client=async_client,
    )
    try:
        first = await client.capture_capability_snapshot()
        second = await client.capture_capability_snapshot()
    finally:
        await async_client.aclose()

    assert first == UnavailableHostToolSnapshot("incompatible")
    assert second is first
    assert calls == 1


async def test_job_response_must_match_requested_opaque_id() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "protocol_version": 2,
                "job_id": "c" * 32,
                "status": "succeeded",
                "code": "job_succeeded",
                "result_member": "result/manifest.json",
            },
        )

    async_client = httpx.AsyncClient(
        base_url="http://agent.test:8765",
        transport=httpx.MockTransport(handler),
    )
    client = HostToolClient(
        base_url="http://agent.test:8765",
        token=TOKEN,
        http_client=async_client,
    )
    try:
        with pytest.raises(HostToolProtocolError, match="requested job"):
            await client.run_mineru(MineruJobRequest(job_id=JOB_ID, timeout_seconds=60))
    finally:
        await async_client.aclose()


async def test_cancelling_blocked_job_posts_explicit_cancel_and_settles() -> None:
    job_started = asyncio.Event()
    job_released = asyncio.Event()
    paths: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.url.path.endswith("/cancel"):
            job_released.set()
            return httpx.Response(
                200,
                json={
                    "protocol_version": 2,
                    "job_id": JOB_ID,
                    "status": "cancelled",
                    "code": "job_cancelled",
                },
            )
        job_started.set()
        await job_released.wait()
        return httpx.Response(
            200,
            json={
                "protocol_version": 2,
                "job_id": JOB_ID,
                "status": "cancelled",
                "code": "job_cancelled",
                "result_member": None,
            },
        )

    async_client = httpx.AsyncClient(
        base_url="http://agent.test:8765",
        transport=httpx.MockTransport(handler),
    )
    client = HostToolClient(
        base_url="http://agent.test:8765",
        token=TOKEN,
        http_client=async_client,
    )
    task = asyncio.create_task(
        client.run_mineru(MineruJobRequest(job_id=JOB_ID, timeout_seconds=60))
    )
    await job_started.wait()
    task.cancel()
    try:
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        await async_client.aclose()

    assert paths == ["/v1/jobs/mineru", f"/v1/jobs/{JOB_ID}/cancel"]


async def test_async_cancel_transport_failure_is_logged_before_settlement(
    caplog: pytest.LogCaptureFixture,
) -> None:
    job_started = asyncio.Event()
    cancel_attempted = asyncio.Event()
    release_job = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/cancel"):
            cancel_attempted.set()
            return httpx.Response(503)
        job_started.set()
        await release_job.wait()
        return httpx.Response(
            200,
            json={
                "protocol_version": 2,
                "job_id": JOB_ID,
                "status": "succeeded",
                "code": "job_succeeded",
                "result_member": "result/manifest.json",
            },
        )

    async_client = httpx.AsyncClient(
        base_url="http://agent.test:8765",
        transport=httpx.MockTransport(handler),
    )
    client = HostToolClient(
        base_url="http://agent.test:8765",
        token=TOKEN,
        http_client=async_client,
    )
    caplog.set_level(logging.WARNING, logger="app.host_tools.client")
    task = asyncio.create_task(
        client.run_mineru(MineruJobRequest(job_id=JOB_ID, timeout_seconds=60))
    )
    await job_started.wait()
    task.cancel()
    await cancel_attempted.wait()
    for _ in range(100):
        if "cancellation transport failed" in caplog.text:
            break
        await asyncio.sleep(0.001)
    assert "cancellation transport failed" in caplog.text
    assert not task.done()
    release_job.set()
    try:
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        await async_client.aclose()


async def test_agent_response_body_is_bounded_before_json_admission() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=json.dumps({"padding": "x" * (65 * 1024)}).encode(),
        )

    async_client = httpx.AsyncClient(
        base_url="http://agent.test:8765",
        transport=httpx.MockTransport(handler),
    )
    client = HostToolClient(
        base_url="http://agent.test:8765",
        token=TOKEN,
        http_client=async_client,
    )
    try:
        with pytest.raises(HostToolProtocolError, match="byte limit"):
            await client.health()
    finally:
        await async_client.aclose()


def test_sync_client_cancels_blocking_tex_job_and_waits_for_settlement() -> None:
    released = Event()
    paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.url.path.endswith("/cancel"):
            released.set()
            return httpx.Response(
                200,
                json={
                    "protocol_version": 2,
                    "job_id": JOB_ID,
                    "status": "cancelled",
                    "code": "job_cancelled",
                },
            )
        assert released.wait(timeout=2)
        return httpx.Response(
            200,
            json={
                "protocol_version": 2,
                "job_id": JOB_ID,
                "status": "cancelled",
                "code": "job_cancelled",
            },
        )

    sync_http_client = httpx.Client(
        base_url="http://agent.test:8765",
        transport=httpx.MockTransport(handler),
    )
    client = HostToolSyncClient(
        base_url="http://agent.test:8765",
        token=TOKEN,
        http_client=sync_http_client,
    )
    cancellation = Event()
    cancellation.set()
    try:
        response = client.run_tex(
            TexJobRequest(
                job_id=JOB_ID,
                phase="aux",
                engine="pdflatex",
                target_member="main.tex",
                timeout_seconds=10,
            ),
            cancellation_event=cancellation,
        )
    finally:
        sync_http_client.close()

    assert response.status == "cancelled"
    assert paths == ["/v1/jobs/tex", f"/v1/jobs/{JOB_ID}/cancel"]


def test_sync_cancel_transport_failure_is_logged_before_settlement(
    caplog: pytest.LogCaptureFixture,
) -> None:
    job_started = Event()
    cancel_attempted = Event()
    release_job = Event()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/cancel"):
            cancel_attempted.set()
            return httpx.Response(503)
        job_started.set()
        assert release_job.wait(timeout=5)
        return httpx.Response(
            200,
            json={
                "protocol_version": 2,
                "job_id": JOB_ID,
                "status": "succeeded",
                "code": "job_succeeded",
                "result_member": "result/manifest.json",
            },
        )

    sync_http_client = httpx.Client(
        base_url="http://agent.test:8765",
        transport=httpx.MockTransport(handler),
    )
    client = HostToolSyncClient(
        base_url="http://agent.test:8765",
        token=TOKEN,
        http_client=sync_http_client,
    )
    cancellation = Event()
    cancellation.set()
    outcomes: list[object] = []
    caplog.set_level(logging.WARNING, logger="app.host_tools.client")
    worker = Thread(
        target=lambda: outcomes.append(
            client.run_tex(
                TexJobRequest(
                    job_id=JOB_ID,
                    phase="aux",
                    engine="pdflatex",
                    target_member="main.tex",
                    timeout_seconds=10,
                ),
                cancellation_event=cancellation,
            )
        )
    )
    worker.start()
    assert job_started.wait(timeout=2)
    assert cancel_attempted.wait(timeout=2)
    for _ in range(100):
        if "cancellation transport failed" in caplog.text:
            break
        time.sleep(0.001)
    assert "cancellation transport failed" in caplog.text
    assert worker.is_alive()
    release_job.set()
    worker.join(timeout=5)
    sync_http_client.close()

    assert not worker.is_alive()
    assert len(outcomes) == 1
