"""Small, network-neutral helpers for one-shot arXiv acquisition."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterable
from html.parser import HTMLParser
from urllib.parse import parse_qs, urlsplit
import xml.etree.ElementTree as ET

from .contracts import (
    ArtifactKind,
    ArxivDownloadLimitError,
    ArxivRedirectError,
    ArxivTransportError,
    ResolvedArxivMetadata,
)
from .identifier import ArxivIdentifier, normalize_arxiv_identifier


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


def artifact_url(identifier: ArxivIdentifier, kind: ArtifactKind) -> str:
    if kind is ArtifactKind.abstract:
        return identifier.abstract_url
    if kind is ArtifactKind.metadata:
        return identifier.metadata_url
    if identifier.requested_version is None:
        raise ValueError("PDF/source acquisition requires an exact arXiv version")
    return identifier.pdf_url if kind is ArtifactKind.pdf else identifier.source_url


def validate_artifact_url(
    url: str, *, identifier: ArxivIdentifier, kind: ArtifactKind
) -> ArxivIdentifier:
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
    elif kind is ArtifactKind.abstract:
        if parsed.query or not parsed.path.startswith("/abs/"):
            raise ArxivRedirectError("redirect_identity_mismatch")
        identity_text = parsed.path.removeprefix("/abs/")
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
        actual = normalize_arxiv_identifier(identity_text)
    except ValueError as exc:
        raise ArxivRedirectError("redirect_identity_mismatch") from exc
    if identity_text != actual.requested_id:
        raise ArxivRedirectError("redirect_identity_mismatch")
    if actual.base_id != identifier.base_id:
        raise ArxivRedirectError("redirect_identity_mismatch")
    if identifier.requested_version is not None:
        valid_version = actual.requested_version == identifier.requested_version
    else:
        valid_version = kind in {ArtifactKind.abstract, ArtifactKind.metadata}
    if not valid_version:
        raise ArxivRedirectError("redirect_identity_mismatch")
    return actual


def parse_metadata(
    payload: bytes, *, requested_identifier: ArxivIdentifier
) -> ResolvedArxivMetadata:
    """Resolve exactly one Atom entry without pooling identities across fields."""

    root = parse_atom_xml(payload)

    matches: list[tuple[ArxivIdentifier, ET.Element]] = []
    for entry in root.findall(f"{{{_ATOM_NAMESPACE}}}entry"):
        try:
            entry_identifier = parse_atom_entry_identifier(entry)
        except ArxivTransportError:
            continue
        if entry_identifier.base_id != requested_identifier.base_id:
            continue

        identities = [entry_identifier]
        for link in entry.findall(f"{{{_ATOM_NAMESPACE}}}link"):
            href = link.get("href")
            if href is None:
                continue
            try:
                link_identifier = normalize_arxiv_identifier(href)
            except ValueError:
                if _is_identity_bearing_arxiv_link(href):
                    identities = []
                    break
                continue
            identities.append(link_identifier)

        if not identities or any(
            identity.base_id != entry_identifier.base_id for identity in identities
        ):
            continue
        versions = {
            identity.requested_version
            for identity in identities
            if identity.requested_version is not None
        }
        if len(versions) != 1:
            continue
        exact_identifier = entry_identifier.with_version(versions.pop())
        if requested_identifier.requested_version not in {
            None,
            exact_identifier.requested_version,
        }:
            continue
        matches.append((exact_identifier, entry))

    if len(matches) != 1:
        raise ArxivTransportError("metadata_identity_mismatch")
    exact_identifier, entry = matches[0]
    title = _normalized(entry.findtext(f"{{{_ATOM_NAMESPACE}}}title"))
    license_element = entry.find(f"{{{_ARXIV_NAMESPACE}}}license")
    license_uri = (
        _normalized(license_element.get("href"))
        if license_element is not None
        else None
    )
    return ResolvedArxivMetadata(exact_identifier, title, license_uri)


def parse_atom_xml(payload: bytes) -> ET.Element:
    """Parse one official Atom payload with the shared transport taxonomy."""

    try:
        return ET.fromstring(payload)
    except (ET.ParseError, ValueError) as exc:
        raise ArxivTransportError("metadata_malformed") from exc


def parse_atom_entry_identifier(entry: ET.Element) -> ArxivIdentifier:
    """Normalize the identity carried by one official Atom entry."""

    entry_id = entry.findtext(f"{{{_ATOM_NAMESPACE}}}id")
    try:
        return normalize_arxiv_identifier(entry_id or "")
    except ValueError as exc:
        raise ArxivTransportError("metadata_identity_mismatch") from exc


class _AbstractMetadataParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.values: dict[str, list[str]] = {
            "canonical": [],
            "citation_arxiv_id": [],
            "citation_title": [],
            "license": [],
            "og:url": [],
        }

    def handle_starttag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        attributes = {name.lower(): value for name, value in attrs if value is not None}
        if tag == "meta":
            key = attributes.get("property") or attributes.get("name")
            content = attributes.get("content")
            if key in self.values and content:
                self.values[key].append(content)
            return
        if tag == "link" and attributes.get("rel") == "canonical":
            if href := attributes.get("href"):
                self.values["canonical"].append(href)
            return
        if tag == "a" and "has_license" in attributes.get("class", "").split():
            if href := attributes.get("href"):
                self.values["license"].append(href)


def _unique_abstract_value(
    parser: _AbstractMetadataParser,
    key: str,
    *,
    required: bool,
) -> str | None:
    values = {_normalized(value) for value in parser.values[key]}
    values.discard(None)
    if len(values) > 1 or (required and not values):
        raise ArxivTransportError("metadata_malformed")
    return next(iter(values), None)


def parse_abstract_metadata(
    payload: bytes,
    *,
    requested_identifier: ArxivIdentifier,
) -> ResolvedArxivMetadata:
    """Resolve exact metadata from arXiv's canonical abstract HTML page."""

    try:
        document = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ArxivTransportError("metadata_malformed") from exc
    parser = _AbstractMetadataParser()
    parser.feed(document)

    exact_url = _unique_abstract_value(parser, "og:url", required=True)
    citation_id = _unique_abstract_value(
        parser,
        "citation_arxiv_id",
        required=True,
    )
    canonical_url = _unique_abstract_value(parser, "canonical", required=True)
    title = _unique_abstract_value(parser, "citation_title", required=False)
    license_uri = _unique_abstract_value(parser, "license", required=False)
    try:
        exact_identifier = normalize_arxiv_identifier(exact_url or "")
        citation = normalize_arxiv_identifier(citation_id or "")
        canonical = normalize_arxiv_identifier(canonical_url or "")
    except ValueError as exc:
        raise ArxivTransportError("metadata_identity_mismatch") from exc
    if (
        exact_identifier.requested_version is None
        or exact_identifier.base_id != requested_identifier.base_id
        or citation.base_id != exact_identifier.base_id
        or citation.requested_version is not None
        or canonical.base_id != exact_identifier.base_id
        or canonical.requested_version not in {None, exact_identifier.requested_version}
        or requested_identifier.requested_version
        not in {None, exact_identifier.requested_version}
    ):
        raise ArxivTransportError("metadata_identity_mismatch")
    return ResolvedArxivMetadata(exact_identifier, title, license_uri)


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
    "parse_abstract_metadata",
    "parse_atom_entry_identifier",
    "parse_atom_xml",
    "validate_artifact_url",
]
