"""Compatibility imports for the shared TeX comment index."""

from doc_processing.latex_utils.syntax.comments import (
    CommentIndex,
    has_unescaped_comment,
    is_position_commented,
)

__all__ = ["CommentIndex", "has_unescaped_comment", "is_position_commented"]
