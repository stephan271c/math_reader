"""Private phase model for one retained chat attempt."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Literal
from uuid import UUID

from app.chat.runs.replacement import (
    AnsweredRegenerationReplacementPlan,
    EditReplacementPlan,
    UnansweredRegenerationReplacementPlan,
)
from app.chat.runs.service import PreparedChatRun
from app.chat.streaming.projection import (
    AssistantCommitProjection,
    CapturedLiveAssistant,
    LiveAssistantProjection,
)
from app.chat.streaming.protocol import StreamChunk


@dataclass(frozen=True, slots=True)
class SubmitRunCommand:
    human_message_id: UUID
    kind: Literal["submit"] = "submit"


@dataclass(frozen=True, slots=True)
class EditRunCommand:
    human_message_id: UUID
    kind: Literal["edit"] = "edit"


@dataclass(frozen=True, slots=True)
class RegenerateRunCommand:
    human_message_id: UUID
    expected_assistant_message_id: UUID | None
    kind: Literal["regenerate"] = "regenerate"


type ChatRunCommand = SubmitRunCommand | EditRunCommand | RegenerateRunCommand


@dataclass(frozen=True, slots=True)
class RunAdmission:
    """Stable canonical identity returned after atomic run admission."""

    thread_id: UUID
    human_message_id: UUID


@dataclass(frozen=True, slots=True)
class _Preparing:
    pass


@dataclass(frozen=True, slots=True)
class _AdmissionCommitting:
    prepared: PreparedChatRun


@dataclass(frozen=True, slots=True)
class _AdmissionCommittingThenCancel:
    prepared: PreparedChatRun


@dataclass(frozen=True, slots=True)
class _Generating:
    prepared: PreparedChatRun


@dataclass(frozen=True, slots=True)
class _Committing:
    prepared: PreparedChatRun


@dataclass(frozen=True, slots=True)
class _Committed:
    prepared: PreparedChatRun


@dataclass(frozen=True, slots=True)
class _CancellingPreparation:
    pass


@dataclass(frozen=True, slots=True)
class _CancellingRun:
    prepared: PreparedChatRun


type ActiveRunPhase = (
    _Preparing
    | _AdmissionCommitting
    | _AdmissionCommittingThenCancel
    | _Generating
    | _Committing
    | _Committed
    | _CancellingPreparation
    | _CancellingRun
)


@dataclass(slots=True, eq=False)
class ActiveRun:
    """Own the exact task, admitted input, live projection, and phase ordering."""

    thread_id: UUID
    command: ChatRunCommand
    admission: asyncio.Future[RunAdmission]
    phase: ActiveRunPhase = field(default_factory=_Preparing)
    task: asyncio.Task[None] | None = None
    _assistant: LiveAssistantProjection | None = field(
        default_factory=LiveAssistantProjection,
        repr=False,
    )

    @property
    def is_admitted(self) -> bool:
        return isinstance(
            self.phase,
            (_Generating, _Committing, _Committed, _CancellingRun),
        )

    @property
    def completion_won(self) -> bool:
        return isinstance(self.phase, _Committed)

    @property
    def permits_live_publication(self) -> bool:
        return isinstance(self.phase, (_Generating, _Committing))

    @property
    def stop_waits_for_settlement(self) -> bool:
        return not isinstance(
            self.phase,
            (_AdmissionCommittingThenCancel, _Committing, _Committed),
        )

    def begin_admission_commit(self, prepared: PreparedChatRun) -> None:
        if isinstance(self.phase, _CancellingPreparation):
            raise asyncio.CancelledError
        if not isinstance(self.phase, _Preparing):
            raise RuntimeError("Chat admission entered an invalid phase.")
        self.phase = _AdmissionCommitting(prepared)

    def finish_admission_commit(self, prepared: PreparedChatRun) -> bool:
        cancel_after_commit = isinstance(
            self.phase,
            _AdmissionCommittingThenCancel,
        )
        if not cancel_after_commit and not isinstance(
            self.phase,
            _AdmissionCommitting,
        ):
            raise RuntimeError("Chat admission commit lost its phase.")
        self.phase = (
            _CancellingRun(prepared) if cancel_after_commit else _Generating(prepared)
        )
        return cancel_after_commit

    def ensure_execution_allowed(self) -> None:
        if isinstance(self.phase, _CancellingRun):
            raise asyncio.CancelledError
        if not isinstance(self.phase, _Generating):
            raise RuntimeError("Admitted chat run is not ready to execute.")

    def verify_executor_completion(self) -> None:
        if isinstance(self.phase, _CancellingRun):
            raise asyncio.CancelledError
        if not isinstance(self.phase, _Committed):
            raise RuntimeError(
                "Chat executor returned without a durable assistant commit."
            )

    def cancel_from_request(self) -> bool:
        """Cancel only preparation; an admitted command is already detached."""

        if not isinstance(self.phase, _Preparing):
            return False
        self.phase = _CancellingPreparation()
        return True

    def request_stop(self) -> bool:
        """Order Stop against admission and assistant commit boundaries.

        Return whether the exact retained task should receive cancellation.
        """

        phase = self.phase
        if isinstance(phase, _Preparing):
            self.phase = _CancellingPreparation()
            return True
        if isinstance(phase, _AdmissionCommitting):
            self.phase = _AdmissionCommittingThenCancel(phase.prepared)
            return False
        if isinstance(phase, _Generating):
            self.phase = _CancellingRun(phase.prepared)
            return True
        return False

    def reserve_assistant_commit(self) -> AssistantCommitProjection | None:
        if isinstance(self.phase, _CancellingRun):
            raise asyncio.CancelledError
        if not isinstance(self.phase, _Generating):
            raise RuntimeError("Assistant commit reservation is out of order.")
        self.phase = _Committing(self.phase.prepared)
        assistant = self._assistant
        return None if assistant is None else assistant.commit_projection()

    def mark_assistant_committed(self) -> bool:
        if isinstance(self.phase, _Committed):
            return False
        if not isinstance(self.phase, _Committing):
            raise RuntimeError("Assistant commit notification is out of order.")
        self.phase = _Committed(self.phase.prepared)
        self._assistant = None
        return True

    def apply_chunk(self, chunk: StreamChunk) -> int | None:
        if isinstance(self.phase, _Committed):
            return None
        if isinstance(self.phase, _CancellingRun):
            raise asyncio.CancelledError
        if not isinstance(self.phase, (_Generating, _Committing)):
            return None
        assistant = self._assistant
        if assistant is None:
            return None
        return assistant.apply(chunk)

    def capture_live_assistant(self) -> CapturedLiveAssistant | None:
        assistant = self._assistant
        if not self.permits_live_publication or assistant is None:
            return None
        captured = assistant.capture()
        return captured if captured.assistant_id is not None else None

    def discard_live_assistant(self) -> None:
        self._assistant = None

    def matches_prepared_intent(self, prepared: PreparedChatRun) -> bool:
        """Match the complete admitted command to its immutable preparation."""

        return self.thread_id == prepared.thread_id and self.command == (
            _prepared_command_intent(prepared)
        )


def _prepared_command_intent(prepared: PreparedChatRun) -> ChatRunCommand:
    replacement = prepared.replacement_plan
    if replacement is None:
        return SubmitRunCommand(human_message_id=prepared.human_message_id)
    if (
        replacement.human_message_id != prepared.human_message_id
        or replacement.turn_id != prepared.turn_id
    ):
        raise RuntimeError(
            "Prepared replacement identity does not match the run snapshot."
        )
    if isinstance(replacement, EditReplacementPlan):
        return EditRunCommand(human_message_id=prepared.human_message_id)
    if isinstance(replacement, AnsweredRegenerationReplacementPlan):
        return RegenerateRunCommand(
            human_message_id=prepared.human_message_id,
            expected_assistant_message_id=replacement.expected_assistant_message_id,
        )
    if isinstance(replacement, UnansweredRegenerationReplacementPlan):
        return RegenerateRunCommand(
            human_message_id=prepared.human_message_id,
            expected_assistant_message_id=None,
        )
    raise TypeError("Unsupported prepared chat run replacement intent.")


__all__ = [
    "ActiveRun",
    "ChatRunCommand",
    "EditRunCommand",
    "RegenerateRunCommand",
    "RunAdmission",
    "SubmitRunCommand",
]
