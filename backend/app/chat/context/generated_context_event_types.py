"""Event names persisted on generated context chat rows."""

from __future__ import annotations

from typing import Literal

ContextEvent = Literal[
    "active_selections",
    "reading_position",
    "project_document_added",
    "project_document_changed",
    "mentioned_statements",
]
