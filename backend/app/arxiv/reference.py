"""Strict, network-free normalization of user-supplied arXiv references."""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import unquote, urlsplit


_ALLOWED_HOSTS = frozenset(
    {
        "arxiv.org",
        "www.arxiv.org",
        "export.arxiv.org",
    }
)
_ALLOWED_URL_PATH_PREFIXES = frozenset({"abs", "pdf", "src", "e-print"})

# Old-style identifiers use the archive name that owned the paper when it was
# submitted. This includes discontinued archives whose papers remain addressable.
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
    r"(?P<sequence>\d{4,5})"
    r"(?:v(?P<version>[1-9]\d*))?"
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
    """Raised when a submitted value is not one unambiguous arXiv reference."""

    def __init__(self) -> None:
        # Keep the message deliberately generic: callers can safely expose it
        # without echoing a possibly sensitive submitted URL.
        super().__init__("Invalid arXiv reference.")


@dataclass(frozen=True, slots=True)
class ArxivReference:
    """One canonical arXiv identity and its allow-listed outbound locations.

    ``requested_version`` is ``None`` when metadata resolution must select and
    pin the latest version. Every URL is reconstructed from the parsed identity;
    the submitted URL is never retained or used as an outbound location.
    """

    base_id: str
    requested_version: int | None

    @property
    def requested_id(self) -> str:
        if self.requested_version is None:
            return self.base_id
        return f"{self.base_id}v{self.requested_version}"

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
        """Return the exact-version identity selected by metadata resolution."""

        if isinstance(version, bool) or not isinstance(version, int) or version < 1:
            raise ValueError("arXiv version must be a positive integer.")
        return ArxivReference(base_id=self.base_id, requested_version=version)


def normalize_arxiv_reference(value: str) -> ArxivReference:
    """Parse exactly one supported reference without performing network I/O."""

    if not isinstance(value, str):
        raise InvalidArxivReferenceError()
    reference = value.strip()
    if not reference or any(character.isspace() for character in reference):
        raise InvalidArxivReferenceError()

    if "://" in reference or reference.startswith("//"):
        identifier = _identifier_from_url(reference)
    else:
        identifier = _identifier_from_bare_reference(reference)
    return _parse_identifier(identifier)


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

    if parsed.scheme not in {"http", "https"}:
        raise InvalidArxivReferenceError()
    if parsed.username is not None or parsed.password is not None or port is not None:
        raise InvalidArxivReferenceError()
    if parsed.hostname not in _ALLOWED_HOSTS:
        raise InvalidArxivReferenceError()

    # No accepted path needs escaping. Refusing all path escapes closes encoded
    # slash, backslash, dot-segment, and double-decoding interpretations.
    if "%" in parsed.path or "\\" in parsed.path:
        raise InvalidArxivReferenceError()

    path = parsed.path
    if path.endswith("/"):
        path = path[:-1]
    if path.endswith(".pdf"):
        path = path[:-4]

    path_parts = path.split("/")
    if len(path_parts) < 3 or path_parts[0] != "":
        raise InvalidArxivReferenceError()
    if path_parts[1] not in _ALLOWED_URL_PATH_PREFIXES:
        raise InvalidArxivReferenceError()

    identifier = "/".join(path_parts[2:])
    if not identifier:
        raise InvalidArxivReferenceError()
    if _contains_secondary_identifier(parsed.query) or _contains_secondary_identifier(
        parsed.fragment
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


def _parse_identifier(identifier: str) -> ArxivReference:
    modern_match = _MODERN_ID_RE.fullmatch(identifier)
    if modern_match is not None:
        _validate_month(modern_match["month"])
        year = int(modern_match["year"])
        month = int(modern_match["month"])
        sequence = modern_match["sequence"]
        if (year, month) < (7, 4):
            raise InvalidArxivReferenceError()
        expected_length = 4 if (year, month) < (15, 1) else 5
        if len(sequence) != expected_length or int(sequence) == 0:
            raise InvalidArxivReferenceError()
        return _build_reference(identifier, modern_match)

    legacy_match = _LEGACY_ID_RE.fullmatch(identifier)
    if legacy_match is not None:
        if legacy_match["archive"] not in _LEGACY_ARCHIVES:
            raise InvalidArxivReferenceError()
        _validate_month(legacy_match["month"])
        if int(legacy_match["sequence"]) == 0:
            raise InvalidArxivReferenceError()
        return _build_reference(identifier, legacy_match)

    raise InvalidArxivReferenceError()


def _validate_month(month: str) -> None:
    if not 1 <= int(month) <= 12:
        raise InvalidArxivReferenceError()


def _build_reference(
    identifier: str,
    match: re.Match[str],
) -> ArxivReference:
    version_text = match["version"]
    version_suffix = "" if version_text is None else f"v{version_text}"
    base_id = identifier.removesuffix(version_suffix)
    try:
        requested_version = None if version_text is None else int(version_text)
    except ValueError as exc:
        raise InvalidArxivReferenceError() from exc
    return ArxivReference(
        base_id=base_id,
        requested_version=requested_version,
    )
