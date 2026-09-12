from __future__ import annotations

import pytest

from doc_processing.arxiv import (
    ArxivSourceFetch,
    ArxivSourceMagicType,
)


_PAYLOAD = b"\\documentclass{article}"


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
