from __future__ import annotations

import hashlib

import pytest

from doc_processing.arxiv import (
    ArxivSourceFetch,
    ArxivSourceMagicType,
    ArxivSourceStatus,
)


_PAYLOAD = b"\\documentclass{article}"
_SHA256 = hashlib.sha256(_PAYLOAD).hexdigest()


@pytest.mark.parametrize(
    "source",
    [
        ArxivSourceFetch(
            status=ArxivSourceStatus.unavailable,
            diagnostic="source_http_404",
        ),
        ArxivSourceFetch(
            status=ArxivSourceStatus.transient_failure,
            diagnostic="source_http_503",
        ),
        ArxivSourceFetch.downloaded(
            _PAYLOAD,
            magic_type=ArxivSourceMagicType.tex,
        ),
    ],
)
def test_source_outcome_accepts_only_complete_consistent_states(
    source: ArxivSourceFetch,
) -> None:
    assert source.diagnostic


def test_downloaded_source_factory_hashes_payload_once(monkeypatch) -> None:
    calls = 0
    original_sha256 = hashlib.sha256

    def counted_sha256(payload: bytes):
        nonlocal calls
        calls += 1
        return original_sha256(payload)

    monkeypatch.setattr("doc_processing.arxiv.contracts.hashlib.sha256", counted_sha256)

    source = ArxivSourceFetch.downloaded(
        _PAYLOAD,
        magic_type=ArxivSourceMagicType.tex,
    )

    assert source.sha256 == _SHA256
    assert calls == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {
            "status": ArxivSourceStatus.downloaded,
            "diagnostic": "source_downloaded",
        },
        {
            "status": ArxivSourceStatus.downloaded,
            "diagnostic": "source_downloaded",
            "payload": _PAYLOAD,
            "size_bytes": len(_PAYLOAD) + 1,
            "sha256": _SHA256,
            "magic_type": ArxivSourceMagicType.tex,
        },
        {
            "status": ArxivSourceStatus.downloaded,
            "diagnostic": "source_downloaded",
            "payload": _PAYLOAD,
            "size_bytes": len(_PAYLOAD),
            "sha256": "0" * 64,
            "magic_type": ArxivSourceMagicType.tex,
        },
        {
            "status": ArxivSourceStatus.downloaded,
            "diagnostic": "source_downloaded",
            "payload": _PAYLOAD,
            "size_bytes": len(_PAYLOAD),
            "sha256": _SHA256,
            "magic_type": ArxivSourceMagicType.unknown,
        },
        {
            "status": ArxivSourceStatus.unavailable,
            "diagnostic": "source_http_404",
            "payload": _PAYLOAD,
        },
        {
            "status": ArxivSourceStatus.transient_failure,
            "diagnostic": "source_http_503",
            "sha256": _SHA256,
        },
    ],
)
def test_invalid_source_outcomes_are_rejected_before_persistence(
    kwargs: dict[str, object],
) -> None:
    with pytest.raises(ValueError):
        ArxivSourceFetch(**kwargs)  # type: ignore[arg-type]
