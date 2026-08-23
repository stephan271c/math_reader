from __future__ import annotations

from uuid import uuid4

import pytest

from app.arxiv.models import ArxivDocumentSource
from doc_processing.arxiv import (
    ArxivIdentifier,
    InvalidArxivIdentifierError,
    ResolvedArxivMetadata,
    is_compatible_exact_resolution,
    normalize_arxiv_identifier,
)


@pytest.mark.parametrize(
    ("submitted", "base_id", "version"),
    [
        ("2012.34567", "2012.34567", None),
        ("  2012.34567v2  ", "2012.34567", 2),
        ("arXiv:2012.34567v12", "2012.34567", 12),
        ("ARXIV:1412.9999", "1412.9999", None),
        ("2012.40004", "2012.40004", None),
        ("math/0312999", "math/0312999", None),
        ("arXiv:hep-th/9912999v3", "hep-th/9912999", 3),
        ("solv-int/9712999", "solv-int/9712999", None),
        ("https://arxiv.org/abs/2012.34567", "2012.34567", None),
        ("https://arxiv.org/pdf/2012.34567", "2012.34567", None),
        ("http://www.arxiv.org/pdf/2012.34567v2.pdf", "2012.34567", 2),
        ("https://export.arxiv.org/src/math/0312999", "math/0312999", None),
        ("https://arxiv.org/e-print/hep-th/9912999v3/", "hep-th/9912999", 3),
        (
            "https://arxiv.org/abs/2012.34567.pdf/?download=1#page=2",
            "2012.34567",
            None,
        ),
    ],
)
def test_normalizes_supported_references(
    submitted: str,
    base_id: str,
    version: int | None,
) -> None:
    identifier = normalize_arxiv_identifier(submitted)

    assert identifier.base_id == base_id
    assert identifier.requested_version == version


def test_constructs_urls_from_identity_instead_of_submitted_url() -> None:
    identifier = normalize_arxiv_identifier(
        "http://www.arxiv.org/src/math/0312999v2/?download=1#source"
    )

    assert identifier.requested_id == "math/0312999v2"
    assert identifier.metadata_url == (
        "https://export.arxiv.org/api/query?id_list=math/0312999v2"
    )
    assert identifier.abstract_url == "https://arxiv.org/abs/math/0312999v2"
    assert identifier.pdf_url == "https://arxiv.org/pdf/math/0312999v2.pdf"
    assert identifier.source_url == "https://arxiv.org/e-print/math/0312999v2"


def test_can_pin_an_unversioned_reference() -> None:
    latest = normalize_arxiv_identifier("2012.34567")

    exact = latest.with_version(4)

    assert latest.requested_version is None
    assert exact.base_id == latest.base_id
    assert exact.requested_version == 4
    assert exact.requested_id == "2012.34567v4"


@pytest.mark.parametrize(
    "submitted",
    [
        "",
        "not-an-id",
        "2012.34567 2012.40014",
        "arXiv:2012.34567,arXiv:2012.40014",
        "https://example.com/abs/2012.34567",
        "https://arxiv.org.example.com/abs/2012.34567",
        "https://example-arxiv.org/abs/2012.34567",
        "https://user@arxiv.org/abs/2012.34567",
        "https://user:secret@arxiv.org/abs/2012.34567",
        "https://arxiv.org:443/abs/2012.34567",
        "ftp://arxiv.org/abs/2012.34567",
        "file://arxiv.org/abs/2012.34567",
        "//arxiv.org/abs/2012.34567",
        "https://arxiv.org/html/2012.34567",
        "https://arxiv.org/abs/2012.34567/extra",
        "https://arxiv.org/abs/2012.34567//",
        "https://arxiv.org/abs/2012.34567.pdf.exe",
        "https://arxiv.org/abs%2f2012.34567",
        "https://arxiv.org/abs/math%2F0309136",
        "https://arxiv.org/abs/%2e%2e/2012.34567",
        "https://arxiv.org/abs/..%252f2012.34567",
        "https://arxiv.org/abs/2012.34567?other=2012.40014",
        "https://arxiv.org/abs/2012.34567#arXiv:2012.40014",
        "https://arxiv.org/abs/2012.34567?next=%31%37%30%31.00001",
        "1613.09375",
        "1600.09375",
        "0703.0001",
        "1412.00001",
        "1501.0001",
        "1612.00000",
        "1612.123",
        "1612.123456",
        "2012.34567v0",
        "2012.34567v01",
        "2012.34567v",
        "math/0313136",
        "math/0300136",
        "math/0309000",
        "unknown/0309136",
        "Math/0309136",
        "math/0312999v0",
        "math/0312999v01",
        "math%2F0309136",
        "2012.34567.pdf",
    ],
)
def test_rejects_invalid_or_ambiguous_references(submitted: str) -> None:
    with pytest.raises(
        InvalidArxivIdentifierError, match="^Invalid arXiv identifier\\.$"
    ):
        normalize_arxiv_identifier(submitted)


@pytest.mark.parametrize("version", [0, -1, True, 1.5, "2"])
def test_pin_requires_a_positive_integer(version: object) -> None:
    identifier = normalize_arxiv_identifier("2012.34567")

    with pytest.raises(ValueError, match="positive integer"):
        identifier.with_version(version)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "base_id",
    [
        "not-an-id",
        "2012.34567v2",
        " 2012.34567",
        "../2012.34567",
        "https://arxiv.org/abs/2012.34567",
        "2012.34567?download=1",
        "2012.34567#page=2",
        "1612%2E09375",
        "2012.34567,2012.40014",
        "1613.09375",
        "1412.00001",
        "1501.0001",
        "1612.00000",
        "math/0313136",
        "math/0309000",
        "unknown/0309136",
        161209375,
    ],
)
def test_direct_construction_rejects_noncanonical_base_id(base_id: object) -> None:
    with pytest.raises(InvalidArxivIdentifierError):
        ArxivIdentifier(base_id, None)  # type: ignore[arg-type]


@pytest.mark.parametrize("version", [0, -1, True, 1.5, "2"])
def test_direct_construction_rejects_invalid_version(version: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        ArxivIdentifier("2012.34567", version)  # type: ignore[arg-type]


def test_canonical_references_retain_equality_hash_and_round_trip() -> None:
    latest = ArxivIdentifier("2012.34567", None)
    exact = ArxivIdentifier("2012.34567", 2)

    assert latest == normalize_arxiv_identifier(latest.requested_id)
    assert exact == normalize_arxiv_identifier(exact.requested_id)
    assert {latest, exact, ArxivIdentifier("2012.34567", 2)} == {latest, exact}
    assert latest.with_version(2) == exact


@pytest.mark.parametrize(
    ("requested", "resolved", "expected"),
    [
        (ArxivIdentifier("2012.34567", None), ArxivIdentifier("2012.34567", 2), True),
        (ArxivIdentifier("2012.34567", 2), ArxivIdentifier("2012.34567", 2), True),
        (ArxivIdentifier("2012.34567", None), ArxivIdentifier("2012.40014", 1), False),
        (ArxivIdentifier("2012.34567", 2), ArxivIdentifier("2012.34567", 3), False),
        (
            ArxivIdentifier("2012.34567", None),
            ArxivIdentifier("2012.34567", None),
            False,
        ),
    ],
)
def test_exact_resolution_compatibility(
    requested: ArxivIdentifier,
    resolved: ArxivIdentifier,
    expected: bool,
) -> None:
    assert is_compatible_exact_resolution(requested, resolved) is expected


def test_resolved_metadata_requires_canonical_exact_reference() -> None:
    with pytest.raises(ValueError, match="exact-versioned"):
        ResolvedArxivMetadata(ArxivIdentifier("2012.34567", None), None, None)
    with pytest.raises(ValueError, match="canonical identifier"):
        ResolvedArxivMetadata("2012.34567v2", None, None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("exact_id", "base_id", "version"),
    [
        ("2012.34567v2", "2012.34567", 2),
        ("math/0312999v4", "math/0312999", 4),
    ],
)
def test_minimal_imported_identity_derives_all_arxiv_projections(
    exact_id: str,
    base_id: str,
    version: int,
) -> None:
    source = ArxivDocumentSource(document_id=uuid4(), arxiv_id=exact_id)

    assert source.base_id == base_id
    assert source.version == version
    assert source.abstract_url == f"https://arxiv.org/abs/{exact_id}"
    assert source.pdf_url == f"https://arxiv.org/pdf/{exact_id}.pdf"
    assert source.source_url == f"https://arxiv.org/e-print/{exact_id}"
