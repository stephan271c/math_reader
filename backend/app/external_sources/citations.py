"""Trusted locator and response-scoped citation identities for local corpora."""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlsplit

from app.external_sources.errors import ExternalSourceInvariantError

_TRUSTED_CANONICAL_HOSTS = {
    "nlab": "ncatlab.org",
    "stacks": "stacks.math.columbia.edu",
    "wikipedia": "en.wikipedia.org",
}

CITABLE_EXTERNAL_SOURCES = frozenset(_TRUSTED_CANONICAL_HOSTS)


@dataclass(slots=True)
class ExternalSourceCitationRefAllocator:
    """Allocate references for one assistant response without persisting state."""

    next_ordinal: int = 1

    def reserve(self, count: int) -> tuple[str, ...]:
        if type(count) is not int or count < 0:
            raise ValueError(
                "external-source citation reservation must be non-negative"
            )
        start = self.next_ordinal
        self.next_ordinal += count
        return tuple(f"ext_{ordinal:03d}" for ordinal in range(start, start + count))


def validate_local_external_source_locator(
    *,
    source: str,
    canonical_url: str,
    start_offset: int,
    end_offset: int,
    canonical_source_length: int,
) -> None:
    """Admit only source-owned HTTPS links and in-bounds nonempty source spans."""

    validate_local_external_source_canonical_url(
        source=source,
        canonical_url=canonical_url,
    )
    if (
        type(start_offset) is not int
        or type(end_offset) is not int
        or type(canonical_source_length) is not int
        or not 0 <= start_offset < end_offset <= canonical_source_length
    ):
        raise ExternalSourceInvariantError(
            "External-source citation span is not inside the canonical source."
        )


def validate_local_external_source_canonical_url(
    *, source: str, canonical_url: str
) -> None:
    """Admit a source-owned canonical HTTPS link without trusting model prose."""

    expected_host = _TRUSTED_CANONICAL_HOSTS.get(source)
    if expected_host is None:
        raise ExternalSourceInvariantError(
            "Citation locators are supported only for trusted local sources."
        )
    parsed = urlsplit(canonical_url)
    try:
        port = parsed.port
    except ValueError as exc:
        raise ExternalSourceInvariantError(
            "External-source canonical URL has an invalid port."
        ) from exc
    if (
        parsed.scheme != "https"
        or parsed.hostname != expected_host
        or parsed.username is not None
        or parsed.password is not None
        or port not in (None, 443)
    ):
        raise ExternalSourceInvariantError(
            "External-source canonical URL is not trusted for its source."
        )


__all__ = [
    "CITABLE_EXTERNAL_SOURCES",
    "ExternalSourceCitationRefAllocator",
    "validate_local_external_source_canonical_url",
    "validate_local_external_source_locator",
]
