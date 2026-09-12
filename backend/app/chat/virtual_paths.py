"""Stable model-facing paths for application-owned virtual files."""

from urllib.parse import quote, unquote
from uuid import UUID


EXTERNAL_SOURCES = frozenset({"arxiv", "nlab", "stacks", "wikipedia"})


def document_virtual_path(document_id: UUID | str) -> str:
    return f"/documents/{UUID(str(document_id))}.md"


def external_virtual_path(source: str, reference: str) -> str:
    if source not in EXTERNAL_SOURCES or not reference:
        raise ValueError("Invalid external source reference.")
    return f"/external/{source}/{quote(reference, safe='')}.md"


def parse_external_path(path: str) -> tuple[str, str]:
    """Decode a route-relative path, rejecting aliases and path traversal."""
    parts = path.split("/")
    if len(parts) != 3 or parts[0] or parts[1] not in EXTERNAL_SOURCES:
        raise ValueError("Copy an /external/ file_path from source discovery.")
    source, encoded = parts[1:]
    if not encoded.endswith(".md"):
        raise ValueError("External article paths must end in .md.")
    reference = unquote(encoded[:-3], errors="strict")
    if external_virtual_path(source, reference) != f"/external{path}":
        raise ValueError("Copy the exact encoded file_path from source discovery.")
    return source, reference
