from __future__ import annotations

from typing import Literal

ContextEvent = Literal[
    "active_selection",
    "reading_position",
    "project_document_added",
    "project_document_changed",
    "mentioned_statements",
]

CONTEXT_EVENT_ORDER: dict[str, int] = {
    "project_document_added": 0,
    "project_document_changed": 1,
    "reading_position": 2,
    "mentioned_statements": 3,
    "active_selection": 4,
}
