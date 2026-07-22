from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

import pytest

from doc_processing.arxiv import (
    AcquisitionPolicy,
    ArtifactKind,
    ArxivAcquisitionClient,
    ArxivRedirectError,
    ArxivRequestGate,
    normalize_arxiv_reference,
)
from doc_processing.arxiv.contracts import HttpResult


class _SequenceTransport:
    def __init__(self, responses: list[HttpResult]) -> None:
        self.responses = responses
        self.urls: list[str] = []

    async def request(self, url: str, *, max_bytes: int) -> HttpResult:
        del max_bytes
        self.urls.append(url)
        return self.responses.pop(0)


class _CountingGate(ArxivRequestGate):
    def __init__(self) -> None:
        super().__init__(0)
        self.calls = 0

    async def run(self, operation: Callable[[], Awaitable[object]]) -> object:
        self.calls += 1
        return await super().run(operation)


@pytest.mark.parametrize(
    ("kind", "location"),
    [
        (ArtifactKind.pdf, "https://arxiv.org/pdf/2012.40013v1.pdf"),
        (ArtifactKind.pdf, "https://arxiv.org/pdf/2012.40014v2.pdf"),
        (ArtifactKind.pdf, "https://arxiv.org/pdf/2012.40013.pdf"),
        (ArtifactKind.pdf, "https://arxiv.org/abs/2012.40013v2"),
        (ArtifactKind.pdf, "https://www.arxiv.org/download/2012.40013v2"),
        (ArtifactKind.source, "https://arxiv.org/pdf/2012.40013v2.pdf"),
        (ArtifactKind.metadata, "https://arxiv.org/abs/2012.40013v2"),
    ],
)
async def test_redirects_cannot_change_exact_artifact_identity(
    kind: ArtifactKind,
    location: str,
) -> None:
    transport = _SequenceTransport([HttpResult(302, None, {"location": location})])
    client = ArxivAcquisitionClient(
        transport,
        AcquisitionPolicy(max_retries=0),
        gate=ArxivRequestGate(0),
    )

    with pytest.raises(ArxivRedirectError):
        await client.request(
            normalize_arxiv_reference("2012.40013v2"),
            kind,
            max_bytes=1024,
        )

    assert len(transport.urls) == 1


async def test_redirects_and_retries_use_the_same_request_gate() -> None:
    transport = _SequenceTransport(
        [
            HttpResult(503, None, {}),
            HttpResult(
                302,
                None,
                {"location": "https://www.arxiv.org/pdf/2012.40013v2.pdf"},
            ),
            HttpResult(200, b"%PDF-1.7", {}),
        ]
    )
    gate = _CountingGate()

    async def no_sleep(_: float) -> None:
        return None

    client = ArxivAcquisitionClient(
        transport,
        AcquisitionPolicy(max_retries=1, retry_backoff_seconds=0),
        gate=gate,
        sleep=no_sleep,
        jitter=lambda _: 0,
    )

    response = await client.request(
        normalize_arxiv_reference("2012.40013v2"),
        ArtifactKind.pdf,
        max_bytes=1024,
    )

    assert response.payload == b"%PDF-1.7"
    assert gate.calls == 3


async def test_request_gate_serializes_concurrent_operations_at_configured_delay() -> (
    None
):
    now = 0.0
    delays: list[float] = []
    starts: list[str] = []
    first_started = asyncio.Event()
    release_first = asyncio.Event()

    def clock() -> float:
        return now

    async def advance(delay: float) -> None:
        nonlocal now
        delays.append(delay)
        now += delay

    gate = ArxivRequestGate(2.5, clock=clock, sleep=advance)

    async def first() -> None:
        starts.append("first")
        first_started.set()
        await release_first.wait()

    async def second() -> None:
        starts.append("second")

    first_task = asyncio.create_task(gate.run(first))
    await first_started.wait()
    second_task = asyncio.create_task(gate.run(second))
    await asyncio.sleep(0)

    assert starts == ["first"]
    release_first.set()
    await asyncio.gather(first_task, second_task)

    assert starts == ["first", "second"]
    assert delays == [2.5]
