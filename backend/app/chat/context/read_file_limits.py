"""Shared source-reading line-count bounds for tool defaults and context hints.

Source readers use line numbers starting at 1; limits are line counts
and renderer hints clamp to ``MAX_READ_FILE_LIMIT`` to stay inside tool policy.
"""

from app.line_window import DEFAULT_LINE_WINDOW_LIMIT, MAX_LINE_WINDOW_LIMIT


DEFAULT_READ_FILE_LIMIT = DEFAULT_LINE_WINDOW_LIMIT
MAX_READ_FILE_LIMIT = MAX_LINE_WINDOW_LIMIT
