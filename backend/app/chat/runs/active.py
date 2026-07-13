"""Small process-local ownership model for one retained chat task."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Literal
from uuid import UUID, uuid4

from app.chat.runs.replacement import (
    AnsweredRegenerationReplacementPlan,
    EditReplacementPlan,
    UnansweredRegenerationReplacementPlan,
)
from app.chat.runs.service import PreparedChatRun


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


@dataclass(slots=True, eq=False)
class ActiveThreadRun:
    """Retain the one task that currently owns a thread in this process."""

    thread_id: UUID
    command: ChatRunCommand
    admission: asyncio.Future[RunAdmission]
    run_id: UUID = field(default_factory=uuid4)
    task: asyncio.Task[None] | None = None


def prepared_command_intent(prepared: PreparedChatRun) -> ChatRunCommand:
    """Recover the public command identity represented by prepared inputs."""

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
    "ActiveThreadRun",
    "ChatRunCommand",
    "EditRunCommand",
    "RegenerateRunCommand",
    "RunAdmission",
    "SubmitRunCommand",
    "prepared_command_intent",
]
