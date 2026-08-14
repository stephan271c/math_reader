from __future__ import annotations

from collections.abc import Iterable

import pytest
import requests

from doc_processing.arxiv import (
    ArtifactKind,
    ArxivDownloadLimitError,
    ArxivRedirectError,
    ArxivSourceStatus,
    ArxivTransportError,
    normalize_arxiv_identifier,
)
from doc_processing.research_pipeline.s01_ingest import download_arxiv_papers
from doc_processing.research_pipeline.s01_ingest.download_arxiv_papers import (
    ResearchArxivClient,
)


class _Response:
    def __init__(
        self,
        status_code: int,
        *,
        payload: bytes = b"",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self.payload = payload
        self.headers = headers or {}
        self.closed = False

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *_) -> None:
        self.closed = True

    def iter_content(self, *, chunk_size: int) -> Iterable[bytes]:
        del chunk_size
        yield self.payload


class _Session:
    def __init__(self, outcomes: list[_Response | requests.RequestException]) -> None:
        self.outcomes = outcomes
        self.urls: list[str] = []

    def get(self, url: str, **kwargs) -> _Response:
        assert kwargs == {
            "timeout": download_arxiv_papers.REQUEST_TIMEOUT_SECONDS,
            "stream": True,
            "allow_redirects": False,
        }
        self.urls.append(url)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, requests.RequestException):
            raise outcome
        return outcome


def _atom(version: int) -> bytes:
    return f"""<feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>https://arxiv.org/abs/2012.34567</id>
        <link href="https://arxiv.org/pdf/2012.34567v{version}.pdf"/>
      </entry>
    </feed>""".encode()


@pytest.fixture(autouse=True)
def _disable_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(download_arxiv_papers, "REQUEST_INTERVAL_SECONDS", 0)
    monkeypatch.setattr(download_arxiv_papers, "RETRY_DELAY_SECONDS", 0)


async def test_retryable_response_then_success_is_retried() -> None:
    failed = _Response(503)
    session = _Session([failed, _Response(200, payload=b"%PDF-1.7")])

    result = await ResearchArxivClient(session).request(
        normalize_arxiv_identifier("2012.34567v2"),
        ArtifactKind.pdf,
        max_bytes=1024,
    )

    assert result.payload == b"%PDF-1.7"
    assert len(session.urls) == 2
    assert failed.closed


async def test_retry_attempts_stop_at_three() -> None:
    session = _Session([_Response(503), _Response(503), _Response(503)])

    result = await ResearchArxivClient(session).request(
        normalize_arxiv_identifier("2012.34567v2"),
        ArtifactKind.pdf,
        max_bytes=1024,
    )

    assert result.status_code == 503
    assert len(session.urls) == 3


async def test_permanent_response_is_not_retried() -> None:
    session = _Session([_Response(400)])

    result = await ResearchArxivClient(session).request(
        normalize_arxiv_identifier("2012.34567v2"),
        ArtifactKind.pdf,
        max_bytes=1024,
    )

    assert result.status_code == 400
    assert len(session.urls) == 1


@pytest.mark.parametrize(
    "failure",
    [requests.ConnectionError("reset"), requests.ReadTimeout("timed out")],
)
async def test_exhausted_request_exceptions_become_transient_source_outcome(
    failure: requests.RequestException,
) -> None:
    session = _Session([failure, failure, failure])

    source = await ResearchArxivClient(session).fetch_source(
        normalize_arxiv_identifier("2012.34567v2")
    )

    assert source.status is ArxivSourceStatus.transient_failure
    assert source.diagnostic == "source_request_failed"
    assert len(session.urls) == 3


async def test_safe_same_identity_redirect_succeeds() -> None:
    session = _Session(
        [
            _Response(
                302,
                headers={"location": "https://www.arxiv.org/pdf/2012.34567v2.pdf"},
            ),
            _Response(200, payload=b"%PDF-1.7"),
        ]
    )

    result = await ResearchArxivClient(session).request(
        normalize_arxiv_identifier("2012.34567v2"),
        ArtifactKind.pdf,
        max_bytes=1024,
    )

    assert result.payload == b"%PDF-1.7"
    assert session.urls == [
        "https://arxiv.org/pdf/2012.34567v2.pdf",
        "https://www.arxiv.org/pdf/2012.34567v2.pdf",
    ]


async def test_metadata_redirect_pins_version_and_atom_must_agree() -> None:
    location = "https://export.arxiv.org/api/query?id_list=2012.34567v2"
    session = _Session(
        [
            _Response(302, headers={"location": location}),
            _Response(200, payload=_atom(2)),
        ]
    )

    metadata = await ResearchArxivClient(session).resolve_metadata(
        normalize_arxiv_identifier("2012.34567")
    )

    assert metadata.identifier.requested_id == "2012.34567v2"
    assert session.urls[-1] == location

    conflicting = _Session(
        [
            _Response(302, headers={"location": location}),
            _Response(200, payload=_atom(3)),
        ]
    )
    with pytest.raises(ArxivTransportError, match="metadata_identity_mismatch"):
        await ResearchArxivClient(conflicting).resolve_metadata(
            normalize_arxiv_identifier("2012.34567")
        )


@pytest.mark.parametrize(
    "responses",
    [
        [_Response(503), _Response(200, payload=b"oversized")],
        [
            _Response(
                302,
                headers={"location": "https://www.arxiv.org/pdf/2012.34567v2.pdf"},
            ),
            _Response(200, payload=b"oversized"),
        ],
    ],
)
async def test_byte_limit_applies_after_retry_or_redirect_hop(
    responses: list[_Response],
) -> None:
    session = _Session(responses)

    with pytest.raises(ArxivDownloadLimitError):
        await ResearchArxivClient(session).request(
            normalize_arxiv_identifier("2012.34567v2"),
            ArtifactKind.pdf,
            max_bytes=4,
        )

    assert len(session.urls) == 2


async def test_redirect_hops_preserve_minimum_request_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Clock:
        def __init__(self) -> None:
            self.now = 0.0
            self.sleeps: list[float] = []

        def monotonic(self) -> float:
            return self.now

        def sleep(self, seconds: float) -> None:
            self.sleeps.append(seconds)
            self.now += seconds

    clock = _Clock()
    monkeypatch.setattr(download_arxiv_papers, "REQUEST_INTERVAL_SECONDS", 3.0)
    monkeypatch.setattr(download_arxiv_papers, "time", clock)
    session = _Session(
        [
            _Response(
                302,
                headers={"location": "https://www.arxiv.org/pdf/2012.34567v2.pdf"},
            ),
            _Response(200, payload=b"%PDF-1.7"),
        ]
    )

    result = await ResearchArxivClient(session).request(
        normalize_arxiv_identifier("2012.34567v2"),
        ArtifactKind.pdf,
        max_bytes=1024,
    )

    assert result.status_code == 200
    assert clock.sleeps == [3.0]


@pytest.mark.parametrize(
    "location",
    [
        "https://arxiv.org/pdf/2012.40014v2.pdf",
        "https://arxiv.org/pdf/2012.34567v3.pdf",
        "https://arxiv.org/pdf/2012.34567.pdf",
        "https://arxiv.org/e-print/2012.34567v2",
        "https://example.test/pdf/2012.34567v2.pdf",
        "https://arxiv.org/pdf/2012.34567v2.pdf\r\nX-Evil: yes",
        "https://arxiv.org/pdf/2012.34567v2.pdf\x7f",
    ],
)
async def test_invalid_redirect_is_rejected_before_target(location: str) -> None:
    session = _Session([_Response(302, headers={"location": location})])

    with pytest.raises(ArxivRedirectError):
        await ResearchArxivClient(session).request(
            normalize_arxiv_identifier("2012.34567v2"),
            ArtifactKind.pdf,
            max_bytes=1024,
        )

    assert session.urls == ["https://arxiv.org/pdf/2012.34567v2.pdf"]


async def test_excessive_redirects_are_bounded() -> None:
    location = "https://www.arxiv.org/pdf/2012.34567v2.pdf"
    session = _Session(
        [_Response(302, headers={"location": location}) for _ in range(3)]
    )

    with pytest.raises(ArxivRedirectError):
        await ResearchArxivClient(session).request(
            normalize_arxiv_identifier("2012.34567v2"),
            ArtifactKind.pdf,
            max_bytes=1024,
        )

    assert len(session.urls) == 3


async def test_non_retryable_request_exception_is_normalized_once() -> None:
    session = _Session([requests.exceptions.InvalidURL("bad")])

    with pytest.raises(ArxivTransportError):
        await ResearchArxivClient(session).request(
            normalize_arxiv_identifier("2012.34567v2"),
            ArtifactKind.pdf,
            max_bytes=1024,
        )

    assert len(session.urls) == 1
