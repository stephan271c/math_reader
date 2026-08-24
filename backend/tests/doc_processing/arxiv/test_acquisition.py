from __future__ import annotations

from collections.abc import AsyncIterator
import gzip

import pytest

from doc_processing.arxiv import (
    ArtifactKind,
    ArxivDownloadLimitError,
    ArxivRedirectError,
    ArxivTransportError,
    normalize_arxiv_identifier,
)
from doc_processing.arxiv.acquisition import (
    collect_bounded,
    collect_bounded_async,
    parse_abstract_metadata,
    parse_metadata,
    validate_artifact_url,
)
from doc_processing.arxiv.source_inspection import inspect_source_payload


def _feed(*entries: str) -> bytes:
    return (
        '<feed xmlns="http://www.w3.org/2005/Atom">' + "".join(entries) + "</feed>"
    ).encode()


def _entry(entry_id: str, *links: str) -> str:
    rendered_links = "".join(f'<link href="{link}"/>' for link in links)
    return f"<entry><id>{entry_id}</id>{rendered_links}</entry>"


@pytest.mark.parametrize(
    "url",
    [
        "https://arxiv.org/pdf/2012.34567v2.pdf",
        "https://arxiv.org/pdf/2012.34567v2",
        "https://www.arxiv.org/pdf/2012.34567v2.pdf",
        "https://www.arxiv.org/pdf/2012.34567v2",
    ],
)
def test_pdf_artifact_url_accepts_same_exact_identity_with_optional_extension(
    url: str,
) -> None:
    exact = normalize_arxiv_identifier("2012.34567v2")

    assert (
        validate_artifact_url(
            url,
            identifier=exact,
            kind=ArtifactKind.pdf,
        )
        == exact
    )


@pytest.mark.parametrize(
    ("kind", "url"),
    [
        (ArtifactKind.pdf, "https://arxiv.org/pdf/2012.34567v1.pdf"),
        (ArtifactKind.pdf, "https://arxiv.org/pdf/2012.34567v1"),
        (ArtifactKind.pdf, "https://arxiv.org/pdf/2012.40014v2.pdf"),
        (ArtifactKind.pdf, "https://arxiv.org/pdf/2012.40014v2"),
        (ArtifactKind.pdf, "https://arxiv.org/pdf/2012.34567.pdf"),
        (ArtifactKind.pdf, "https://arxiv.org/abs/2012.34567v2"),
        (ArtifactKind.pdf, "https://www.arxiv.org/download/2012.34567v2"),
        (ArtifactKind.source, "https://arxiv.org/pdf/2012.34567v2.pdf"),
        (ArtifactKind.metadata, "https://arxiv.org/abs/2012.34567v2"),
    ],
)
def test_artifact_urls_cannot_change_identity_or_kind(
    kind: ArtifactKind,
    url: str,
) -> None:
    with pytest.raises(ArxivRedirectError):
        validate_artifact_url(
            url,
            identifier=normalize_arxiv_identifier("2012.34567v2"),
            kind=kind,
        )


@pytest.mark.parametrize(
    "url",
    [
        "https://export.arxiv.org/api/query?id_list=arXiv:2012.34567v2",
        "https://export.arxiv.org/api/query?id_list=https://arxiv.org/abs/2012.34567v2",
        "https://export.arxiv.org/api/query?"
        "id_list=https://arxiv.org/pdf/2012.34567v2.pdf",
        "https://arxiv.org/pdf/https://arxiv.org/abs/2012.34567v2.pdf",
    ],
)
def test_artifact_identity_token_must_be_canonical_bare_id(url: str) -> None:
    kind = ArtifactKind.metadata if "/api/query" in url else ArtifactKind.pdf

    with pytest.raises(ArxivRedirectError):
        validate_artifact_url(
            url,
            identifier=normalize_arxiv_identifier("2012.34567v2"),
            kind=kind,
        )


def test_metadata_entry_id_is_authoritative_over_matching_link() -> None:
    payload = _feed(
        _entry(
            "https://arxiv.org/abs/2012.40014",
            "https://arxiv.org/abs/2012.34567v2",
        )
    )

    with pytest.raises(ArxivTransportError, match="metadata_identity_mismatch"):
        parse_metadata(
            payload,
            requested_identifier=normalize_arxiv_identifier("2012.34567"),
        )


@pytest.mark.parametrize(
    "contradictory_link",
    [
        "https://arxiv.org/pdf/2012.40014v2.pdf",
        "https://arxiv.org/abs/2012.34567v3",
        "https://arxiv.org/pdf/2012.40014v2.pdf?also=2012.34567v2",
    ],
)
def test_metadata_rejects_contradictory_same_entry_identity(
    contradictory_link: str,
) -> None:
    payload = _feed(
        _entry(
            "https://arxiv.org/abs/2012.34567",
            "https://arxiv.org/abs/2012.34567v2",
            contradictory_link,
        )
    )

    with pytest.raises(ArxivTransportError, match="metadata_identity_mismatch"):
        parse_metadata(
            payload,
            requested_identifier=normalize_arxiv_identifier("2012.34567"),
        )


def test_metadata_accepts_exactly_one_matching_entry() -> None:
    payload = _feed(
        _entry(
            "https://arxiv.org/abs/2012.40014",
            "https://arxiv.org/abs/2012.40014v1",
        ),
        _entry(
            "https://arxiv.org/abs/2012.34567",
            "https://arxiv.org/pdf/2012.34567v2.pdf",
        ),
    )

    metadata = parse_metadata(
        payload,
        requested_identifier=normalize_arxiv_identifier("2012.34567"),
    )

    assert metadata.identifier.requested_id == "2012.34567v2"


def test_abstract_metadata_resolves_exact_identity_title_and_license() -> None:
    payload = b"""<html><head>
      <link rel="canonical" href="https://arxiv.org/abs/2012.40088">
      <meta property="og:url" content="https://arxiv.org/abs/2012.40088v1">
      <meta name="citation_arxiv_id" content="2012.40088">
      <meta name="citation_title" content="  Synthetic Amber Metadata Atlas  ">
    </head><body>
      <a class="has_license" href="http://creativecommons.org/licenses/by/4.0/">
        view license
      </a>
    </body></html>"""

    metadata = parse_abstract_metadata(
        payload,
        requested_identifier=normalize_arxiv_identifier("2012.40088"),
    )

    assert metadata.identifier.requested_id == "2012.40088v1"
    assert metadata.title == "Synthetic Amber Metadata Atlas"
    assert metadata.license_uri == "http://creativecommons.org/licenses/by/4.0/"


@pytest.mark.parametrize(
    "replacement",
    [
        b"https://arxiv.org/abs/2012.40089v1",
        b"https://arxiv.org/abs/2012.40088v2",
    ],
)
def test_abstract_metadata_rejects_conflicting_identity(replacement: bytes) -> None:
    payload = b"""<html><head>
      <link rel="canonical" href="https://arxiv.org/abs/2012.40088">
      <meta property="og:url" content="https://arxiv.org/abs/2012.40088v1">
      <meta name="citation_arxiv_id" content="2012.40088">
    </head></html>""".replace(
        b"https://arxiv.org/abs/2012.40088v1",
        replacement,
    )

    with pytest.raises(ArxivTransportError, match="metadata_identity_mismatch"):
        parse_abstract_metadata(
            payload,
            requested_identifier=normalize_arxiv_identifier("2012.40088v1"),
        )


def test_bounded_sync_collection_rejects_streamed_overflow() -> None:
    with pytest.raises(ArxivDownloadLimitError):
        collect_bounded([b"123", b"456"], max_bytes=5)


@pytest.mark.parametrize(
    "payload",
    [
        b"\x1f\x8bnotgzip",
        gzip.compress(b"\\documentclass{article}", mtime=0)
        + gzip.compress(b"x" * 10_000, mtime=0),
    ],
)
def test_source_inspection_rejects_malformed_or_concatenated_gzip(
    payload: bytes,
) -> None:
    with pytest.raises(ValueError):
        inspect_source_payload(payload, max_expanded_bytes=100)


async def test_bounded_async_collection_rejects_streamed_overflow() -> None:
    async def chunks() -> AsyncIterator[bytes]:
        yield b"123"
        yield b"456"

    with pytest.raises(ArxivDownloadLimitError):
        await collect_bounded_async(chunks(), max_bytes=5)
