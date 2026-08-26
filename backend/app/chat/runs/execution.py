"""Shared durable-commit and retained-delivery facts for one chat execution."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from app.observability.contracts import validate_diagnostic_event_token


class RetainedChatRunOutcome(StrEnum):
    """Terminal retained-delivery result, independent of canonical SQL commit."""

    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class RetainedChatRunFailure:
    """First unexpected failure observed by a retained run boundary."""

    failure_stage: str
    failure_code: str
    error_type: str
    exception: BaseException

    def __post_init__(self) -> None:
        validate_diagnostic_event_token("failure_stage", self.failure_stage)
        validate_diagnostic_event_token("failure_code", self.failure_code)
        validate_diagnostic_event_token("error_type", self.error_type)
        if not isinstance(self.exception, BaseException):
            raise TypeError("Retained chat run failure requires an exception.")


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
    _failure: RetainedChatRunFailure | None = None

    @property
    def durable_commit_won(self) -> bool:
        return self._durable_commit_won

    @property
    def delivery_terminal(self) -> RetainedChatRunDeliveryTerminal | None:
        return self._delivery_terminal

    @property
    def failure(self) -> RetainedChatRunFailure | None:
        return self._failure

    def record_durable_commit_success(self) -> None:
        self._durable_commit_won = True

    def select_delivery_completion(self) -> RetainedChatRunDeliveryTerminal:
        return self._select(RetainedChatRunOutcome.COMPLETED)

    def select_delivery_failure(
        self,
        error_type: str | None = None,
        *,
        failure_stage: str | None = None,
        failure_code: str | None = None,
        exception: BaseException | None = None,
    ) -> RetainedChatRunDeliveryTerminal:
        if exception is not None:
            failure = self.record_failure(
                failure_stage=failure_stage or "retained_delivery",
                failure_code=failure_code or failure_code_for_exception(exception),
                exception=exception,
            )
            error_type = failure.error_type
        if error_type is None:
            error_type = (
                self._failure.error_type
                if self._failure is not None
                else "RuntimeError"
            )
        return self._select(
            RetainedChatRunOutcome.FAILED,
            error_type=error_type,
        )

    def record_failure(
        self,
        *,
        failure_stage: str,
        exception: BaseException,
        failure_code: str | None = None,
    ) -> RetainedChatRunFailure:
        """Select the first failure identity without changing a settled outcome."""

        if self._failure is None:
            self._failure = RetainedChatRunFailure(
                failure_stage=failure_stage,
                failure_code=failure_code or failure_code_for_exception(exception),
                error_type=type(exception).__name__,
                exception=exception,
            )
        return self._failure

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


def failure_code_for_exception(exception: BaseException) -> str:
    code = getattr(exception, "failure_code", None)
    if isinstance(code, str):
        try:
            validate_diagnostic_event_token("failure_code", code)
        except (TypeError, ValueError):
            pass
        else:
            return code
    return "unexpected_exception"


__all__ = [
    "RetainedChatRunDeliveryTerminal",
    "RetainedChatRunExecution",
    "RetainedChatRunFailure",
    "RetainedChatRunOutcome",
    "failure_code_for_exception",
]
