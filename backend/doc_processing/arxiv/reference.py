"""Strict, network-free normalization and URL construction for arXiv identities."""

from __future__ import annotations

from dataclasses import dataclass
import re
from urllib.parse import unquote, urlsplit


_ALLOWED_HOSTS = frozenset({"arxiv.org", "www.arxiv.org", "export.arxiv.org"})
_ALLOWED_URL_PATH_PREFIXES = frozenset({"abs", "pdf", "src", "e-print"})
_LEGACY_ARCHIVES = frozenset(
    {
        "acc-phys",
        "adap-org",
        "alg-geom",
        "ao-sci",
        "astro-ph",
        "atom-ph",
        "bayes-an",
        "chao-dyn",
        "chem-ph",
        "cmp-lg",
        "comp-gas",
        "cond-mat",
        "cs",
        "dg-ga",
        "funct-an",
        "gr-qc",
        "hep-ex",
        "hep-lat",
        "hep-ph",
        "hep-th",
        "math",
        "math-ph",
        "mtrl-th",
        "nlin",
        "nucl-ex",
        "nucl-th",
        "patt-sol",
        "physics",
        "plasm-ph",
        "q-alg",
        "q-bio",
        "q-fin",
        "quant-ph",
        "solv-int",
        "stat",
        "supr-con",
    }
)
_MODERN_ID_RE = re.compile(
    r"(?P<year>\d{2})(?P<month>\d{2})\."
    r"(?P<sequence>\d{4,5})(?:v(?P<version>[1-9]\d*))?"
)
_LEGACY_ID_RE = re.compile(
    r"(?P<archive>[a-z]+(?:-[a-z]+)*)/"
    r"(?P<year>\d{2})(?P<month>\d{2})(?P<sequence>\d{3})"
    r"(?:v(?P<version>[1-9]\d*))?"
)
_SECONDARY_MODERN_ID_RE = re.compile(r"(?<!\d)\d{4}\.\d{4,5}(?:v\d+)?(?!\d)")
_SECONDARY_LEGACY_ID_RE = re.compile(
    r"(?<![a-z-])[a-z]+(?:-[a-z]+)*/\d{7}(?:v\d+)?(?!\d)"
)


class InvalidArxivReferenceError(ValueError):
    def __init__(self) -> None:
        super().__init__("Invalid arXiv reference.")


@dataclass(frozen=True, slots=True)
class ArxivReference:
    base_id: str
    requested_version: int | None

    def __post_init__(self) -> None:
        if not isinstance(self.base_id, str):
            raise InvalidArxivReferenceError()
        if self.requested_version is not None and (
            not isinstance(self.requested_version, int)
            or isinstance(self.requested_version, bool)
            or self.requested_version < 1
        ):
            raise ValueError("arXiv version must be a positive integer.")
        parsed = _parse_identifier_parts(self.requested_id)
        if parsed != (self.base_id, self.requested_version):
            raise InvalidArxivReferenceError()

    @property
    def requested_id(self) -> str:
        suffix = "" if self.requested_version is None else f"v{self.requested_version}"
        return f"{self.base_id}{suffix}"

    @property
    def metadata_url(self) -> str:
        return f"https://export.arxiv.org/api/query?id_list={self.requested_id}"

    @property
    def abstract_url(self) -> str:
        return f"https://arxiv.org/abs/{self.requested_id}"

    @property
    def pdf_url(self) -> str:
        return f"https://arxiv.org/pdf/{self.requested_id}.pdf"

    @property
    def source_url(self) -> str:
        return f"https://arxiv.org/e-print/{self.requested_id}"

    def with_version(self, version: int) -> ArxivReference:
        return ArxivReference(self.base_id, version)


def is_compatible_exact_resolution(
    requested: ArxivReference,
    resolved: ArxivReference,
) -> bool:
    """Return whether an exact resolved identity satisfies the request."""

    return (
        resolved.requested_version is not None
        and resolved.base_id == requested.base_id
        and (
            requested.requested_version is None
            or resolved.requested_version == requested.requested_version
        )
    )


def normalize_arxiv_reference(value: str) -> ArxivReference:
    if not isinstance(value, str):
        raise InvalidArxivReferenceError()
    reference = value.strip()
    if not reference or any(character.isspace() for character in reference):
        raise InvalidArxivReferenceError()
    identifier = (
        _identifier_from_url(reference)
        if "://" in reference or reference.startswith("//")
        else _identifier_from_bare_reference(reference)
    )
    base_id, version = _parse_identifier_parts(identifier)
    return ArxivReference(base_id, version)


def _identifier_from_bare_reference(reference: str) -> str:
    if reference[:6].lower() == "arxiv:":
        return reference[6:]
    if ":" in reference or "?" in reference or "#" in reference:
        raise InvalidArxivReferenceError()
    return reference


def _identifier_from_url(reference: str) -> str:
    try:
        parsed = urlsplit(reference)
        port = parsed.port
    except ValueError as exc:
        raise InvalidArxivReferenceError() from exc
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.username is not None
        or parsed.password is not None
        or port is not None
        or parsed.hostname not in _ALLOWED_HOSTS
        or "%" in parsed.path
        or "\\" in parsed.path
    ):
        raise InvalidArxivReferenceError()
    path = parsed.path.removesuffix("/").removesuffix(".pdf")
    parts = path.split("/")
    if len(parts) < 3 or parts[0] != "" or parts[1] not in _ALLOWED_URL_PATH_PREFIXES:
        raise InvalidArxivReferenceError()
    identifier = "/".join(parts[2:])
    if (
        not identifier
        or _contains_secondary_identifier(parsed.query)
        or _contains_secondary_identifier(parsed.fragment)
    ):
        raise InvalidArxivReferenceError()
    return identifier


def _contains_secondary_identifier(component: str) -> bool:
    decoded = component
    for _ in range(2):
        decoded = unquote(decoded)
    return bool(
        _SECONDARY_MODERN_ID_RE.search(decoded)
        or _SECONDARY_LEGACY_ID_RE.search(decoded)
    )


def _parse_identifier_parts(identifier: str) -> tuple[str, int | None]:
    match = _MODERN_ID_RE.fullmatch(identifier)
    if match is not None:
        year_month = int(match["year"]), int(match["month"])
        sequence = match["sequence"]
        if not 1 <= year_month[1] <= 12 or year_month < (7, 4):
            raise InvalidArxivReferenceError()
        expected_length = 4 if year_month < (15, 1) else 5
        if len(sequence) != expected_length or int(sequence) == 0:
            raise InvalidArxivReferenceError()
        return _identifier_parts(identifier, match)
    match = _LEGACY_ID_RE.fullmatch(identifier)
    if match is None or match["archive"] not in _LEGACY_ARCHIVES:
        raise InvalidArxivReferenceError()
    if not 1 <= int(match["month"]) <= 12 or int(match["sequence"]) == 0:
        raise InvalidArxivReferenceError()
    return _identifier_parts(identifier, match)


def _identifier_parts(identifier: str, match: re.Match[str]) -> tuple[str, int | None]:
    version_text = match["version"]
    suffix = "" if version_text is None else f"v{version_text}"
    return (
        identifier.removesuffix(suffix),
        None if version_text is None else int(version_text),
    )


__all__ = [
    "ArxivReference",
    "InvalidArxivReferenceError",
    "is_compatible_exact_resolution",
    "normalize_arxiv_reference",
]
