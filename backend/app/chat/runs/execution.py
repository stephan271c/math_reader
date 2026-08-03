"""Shared durable-commit and retained-delivery facts for one chat execution."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class RetainedChatRunOutcome(StrEnum):
    """Terminal retained-delivery result, independent of canonical SQL commit."""

    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class RetainedChatRunDeliveryTerminal:
    """First selected retained-delivery classification for one execution."""

    outcome: RetainedChatRunOutcome
    error_type: str | None = None


@dataclass(slots=True)
class RetainedChatRunExecution:
    """Run-owned facts shared by persistence and retained delivery."""

    _durable_commit_won: bool = False
    _delivery_terminal: RetainedChatRunDeliveryTerminal | None = None

    @property
    def durable_commit_won(self) -> bool:
        return self._durable_commit_won

    @property
    def delivery_terminal(self) -> RetainedChatRunDeliveryTerminal | None:
        return self._delivery_terminal

    def record_durable_commit_success(self) -> None:
        self._durable_commit_won = True

    def select_delivery_completion(self) -> RetainedChatRunDeliveryTerminal:
        return self._select(RetainedChatRunOutcome.COMPLETED)

    def select_delivery_failure(
        self,
        error_type: str,
    ) -> RetainedChatRunDeliveryTerminal:
        return self._select(
            RetainedChatRunOutcome.FAILED,
            error_type=error_type,
        )

    def select_delivery_cancellation(
        self,
        error_type: str,
    ) -> RetainedChatRunDeliveryTerminal:
        if self._durable_commit_won:
            return self.select_delivery_completion()
        return self._select(
            RetainedChatRunOutcome.CANCELLED,
            error_type=error_type,
        )

    def _select(
        self,
        outcome: RetainedChatRunOutcome,
        *,
        error_type: str | None = None,
    ) -> RetainedChatRunDeliveryTerminal:
        if self._delivery_terminal is None:
            self._delivery_terminal = RetainedChatRunDeliveryTerminal(
                outcome=outcome,
                error_type=error_type,
            )
        return self._delivery_terminal


__all__ = [
    "RetainedChatRunDeliveryTerminal",
    "RetainedChatRunExecution",
    "RetainedChatRunOutcome",
]
