"""Reconciliation-only policy over shared prepared statement content."""

from __future__ import annotations

from doc_processing.matching.content import PreparedStatementContent


def has_conflicting_command_evidence(
    left: PreparedStatementContent,
    right: PreparedStatementContent,
) -> bool:
    """Reject explicit conflicts without penalizing one-sided OCR command loss."""

    return any(
        left_commands and right_commands and left_commands != right_commands
        for left_commands, right_commands in (
            (left.lossy_commands, right.lossy_commands),
            (left.unknown_commands, right.unknown_commands),
        )
    )


__all__ = ["has_conflicting_command_evidence"]
