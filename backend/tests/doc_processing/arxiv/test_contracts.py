from __future__ import annotations

import hashlib

import pytest

from doc_processing.arxiv import (
    ArxivSourceFetch,
    ArxivSourceMagicType,
)


_PAYLOAD = b"\\documentclass{article}"
_SHA256 = hashlib.sha256(_PAYLOAD).hexdigest()


@pytest.mark.parametrize(
    "source",
    [
        ArxivSourceFetch.unavailable("source_http_404"),
        ArxivSourceFetch.transient("source_http_503"),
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


def test_source_outcomes_require_named_factories() -> None:
    with pytest.raises(TypeError, match="named arXiv source outcome factory"):
        ArxivSourceFetch()


@pytest.mark.parametrize("diagnostic", ["", 123, "x" * 256])
def test_source_outcome_rejects_invalid_persisted_diagnostic(diagnostic) -> None:
    with pytest.raises(ValueError, match="diagnostic"):
        ArxivSourceFetch.unavailable(diagnostic)


def test_source_outcome_preserves_maximum_length_diagnostic() -> None:
    diagnostic = "x" * 255

    source = ArxivSourceFetch.transient(diagnostic)

    assert source.diagnostic == diagnostic


@pytest.mark.parametrize(
    "magic_type",
    [ArxivSourceMagicType.pdf, ArxivSourceMagicType.unknown],
)
def test_downloaded_source_factory_rejects_non_tex_artifacts(
    magic_type: ArxivSourceMagicType,
) -> None:
    with pytest.raises(ValueError, match="compilable TeX"):
        ArxivSourceFetch.downloaded(_PAYLOAD, magic_type=magic_type)
