"""Small, network-neutral helpers for one-shot arXiv acquisition."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterable
from urllib.parse import parse_qs, urlsplit
import xml.etree.ElementTree as ET

from .contracts import (
    ArtifactKind,
    ArxivDownloadLimitError,
    ArxivRedirectError,
    ArxivTransportError,
    ResolvedArxivMetadata,
)
from .reference import ArxivReference, normalize_arxiv_reference


_ALLOWED_HOSTS = frozenset({"arxiv.org", "www.arxiv.org", "export.arxiv.org"})
_ATOM_NAMESPACE = "http://www.w3.org/2005/Atom"
_ARXIV_NAMESPACE = "http://arxiv.org/schemas/atom"


async def collect_bounded_async(
    chunks: AsyncIterator[bytes], *, max_bytes: int
) -> bytes:
    payload = bytearray()
    async for chunk in chunks:
        payload.extend(chunk)
        if len(payload) > max_bytes:
            raise ArxivDownloadLimitError()
    return bytes(payload)


def collect_bounded(chunks: Iterable[bytes], *, max_bytes: int) -> bytes:
    payload = bytearray()
    for chunk in chunks:
        payload.extend(chunk)
        if len(payload) > max_bytes:
            raise ArxivDownloadLimitError()
    return bytes(payload)


def artifact_url(reference: ArxivReference, kind: ArtifactKind) -> str:
    if kind is ArtifactKind.metadata:
        return reference.metadata_url
    if reference.requested_version is None:
        raise ValueError("PDF/source acquisition requires an exact arXiv version")
    return reference.pdf_url if kind is ArtifactKind.pdf else reference.source_url


def validate_artifact_url(
    url: str, *, reference: ArxivReference, kind: ArtifactKind
) -> ArxivReference:
    """Validate an artifact boundary and return its identity.

    An unversioned metadata request may be pinned to one exact version. All
    other requests, and metadata requests that are already exact, must retain
    their complete identity.
    """

    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError as exc:
        raise ArxivRedirectError("unsafe_redirect") from exc
    if (
        parsed.scheme != "https"
        or parsed.hostname not in _ALLOWED_HOSTS
        or parsed.username is not None
        or parsed.password is not None
        or port is not None
        or parsed.fragment
        or "%" in parsed.path
        or "\\" in parsed.path
    ):
        raise ArxivRedirectError("unsafe_redirect")
    if kind is ArtifactKind.metadata:
        query = parse_qs(parsed.query, keep_blank_values=True)
        if parsed.path != "/api/query" or set(query) != {"id_list"}:
            raise ArxivRedirectError("redirect_identity_mismatch")
        identities = query["id_list"]
        if len(identities) != 1:
            raise ArxivRedirectError("redirect_identity_mismatch")
        identity_text = identities[0]
    elif kind is ArtifactKind.pdf:
        if parsed.query or not parsed.path.startswith("/pdf/"):
            raise ArxivRedirectError("redirect_identity_mismatch")
        # arXiv currently redirects the historical ``/pdf/{id}.pdf`` form to
        # its extensionless canonical ``/pdf/{id}`` URL. Both paths identify
        # the same PDF; the canonical identity checks below still require the
        # exact requested paper and version.
        identity_text = parsed.path.removeprefix("/pdf/").removesuffix(".pdf")
    else:
        if parsed.query:
            raise ArxivRedirectError("redirect_identity_mismatch")
        prefix = next(
            (
                prefix
                for prefix in ("/e-print/", "/src/")
                if parsed.path.startswith(prefix)
            ),
            None,
        )
        if prefix is None:
            raise ArxivRedirectError("redirect_identity_mismatch")
        identity_text = parsed.path.removeprefix(prefix)
    try:
        actual = normalize_arxiv_reference(identity_text)
    except ValueError as exc:
        raise ArxivRedirectError("redirect_identity_mismatch") from exc
    if identity_text != actual.requested_id:
        raise ArxivRedirectError("redirect_identity_mismatch")
    if actual.base_id != reference.base_id:
        raise ArxivRedirectError("redirect_identity_mismatch")
    if reference.requested_version is not None:
        valid_version = actual.requested_version == reference.requested_version
    else:
        valid_version = kind is ArtifactKind.metadata
    if not valid_version:
        raise ArxivRedirectError("redirect_identity_mismatch")
    return actual


def parse_metadata(
    payload: bytes, *, requested: ArxivReference
) -> ResolvedArxivMetadata:
    """Resolve exactly one Atom entry without pooling identities across fields."""

    try:
        root = ET.fromstring(payload)
    except ET.ParseError as exc:
        raise ArxivTransportError("metadata_malformed") from exc

    matches: list[tuple[ArxivReference, ET.Element]] = []
    for entry in root.findall(f"{{{_ATOM_NAMESPACE}}}entry"):
        entry_id = entry.findtext(f"{{{_ATOM_NAMESPACE}}}id")
        try:
            entry_reference = normalize_arxiv_reference(entry_id or "")
        except ValueError:
            continue
        if entry_reference.base_id != requested.base_id:
            continue

        identities = [entry_reference]
        for link in entry.findall(f"{{{_ATOM_NAMESPACE}}}link"):
            href = link.get("href")
            if href is None:
                continue
            try:
                link_reference = normalize_arxiv_reference(href)
            except ValueError:
                if _is_identity_bearing_arxiv_link(href):
                    identities = []
                    break
                continue
            identities.append(link_reference)

        if not identities or any(
            identity.base_id != entry_reference.base_id for identity in identities
        ):
            continue
        versions = {
            identity.requested_version
            for identity in identities
            if identity.requested_version is not None
        }
        if len(versions) != 1:
            continue
        exact = entry_reference.with_version(versions.pop())
        if requested.requested_version not in {None, exact.requested_version}:
            continue
        matches.append((exact, entry))

    if len(matches) != 1:
        raise ArxivTransportError("metadata_identity_mismatch")
    exact, entry = matches[0]
    title = _normalized(entry.findtext(f"{{{_ATOM_NAMESPACE}}}title"))
    license_element = entry.find(f"{{{_ARXIV_NAMESPACE}}}license")
    license_uri = (
        _normalized(license_element.get("href"))
        if license_element is not None
        else None
    )
    return ResolvedArxivMetadata(exact, title, license_uri)


def _is_identity_bearing_arxiv_link(value: str) -> bool:
    try:
        parsed = urlsplit(value)
    except ValueError:
        return "arxiv.org" in value.lower()
    return parsed.hostname in _ALLOWED_HOSTS and parsed.path.startswith(
        ("/abs/", "/pdf/", "/src/", "/e-print/")
    )


def _normalized(value: str | None) -> str | None:
    normalized = " ".join(value.split()) if value else ""
    return normalized or None


__all__ = [
    "artifact_url",
    "collect_bounded",
    "collect_bounded_async",
    "parse_metadata",
    "validate_artifact_url",
]
