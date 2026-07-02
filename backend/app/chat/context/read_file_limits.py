"""Shared read_file line-count bounds for tool defaults and context hints.

``read_file`` offsets are one-indexed markdown lines; limits are line counts
and renderer hints clamp to ``MAX_READ_FILE_LIMIT`` to stay inside tool policy.
"""

DEFAULT_READ_FILE_LIMIT = 200
MAX_READ_FILE_LIMIT = 2000
