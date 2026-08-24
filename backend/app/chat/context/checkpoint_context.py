"""Compact context continuity facts owned by checkpointed human messages."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

from app.chat.context.current_pdf import CurrentPdfContext
from app.projects.snapshots import ProjectDocumentSnapshot


CHECKPOINT_CONTEXT_FACTS_KEY = "app_pdf_chat_context"


@dataclass(frozen=True, slots=True)
class CheckpointContextFacts:
    """State needed to prepare the next turn without a SQL context ledger."""

    initial_current_pdf: CurrentPdfContext
    initial_document_snapshots: tuple[ProjectDocumentSnapshot, ...]
    latest_document_snapshots: tuple[ProjectDocumentSnapshot, ...]
    latest_reading_position: CurrentPdfContext | None

    def to_metadata(self) -> dict[str, object]:
        return {
            "initial_current_pdf": self.initial_current_pdf.to_metadata(),
            "initial_document_snapshots": [
                snapshot.to_metadata() for snapshot in self.initial_document_snapshots
            ],
            "latest_document_snapshots": [
                snapshot.to_metadata() for snapshot in self.latest_document_snapshots
            ],
            "latest_reading_position": (
                None
                if self.latest_reading_position is None
                else self.latest_reading_position.to_metadata()
            ),
        }

    @classmethod
    def from_metadata(cls, value: object) -> CheckpointContextFacts:
        if not isinstance(value, Mapping) or set(value) != {
            "initial_current_pdf",
            "initial_document_snapshots",
            "latest_document_snapshots",
            "latest_reading_position",
        }:
            raise ValueError("checkpoint context facts have an invalid shape")
        return cls(
            initial_current_pdf=CurrentPdfContext.from_metadata(
                value["initial_current_pdf"], context="checkpoint initial current PDF"
            ),
            initial_document_snapshots=_snapshots(
                value["initial_document_snapshots"],
                context="checkpoint initial document snapshots",
            ),
            latest_document_snapshots=_snapshots(
                value["latest_document_snapshots"],
                context="checkpoint latest document snapshots",
            ),
            latest_reading_position=(
                None
                if value["latest_reading_position"] is None
                else CurrentPdfContext.from_metadata(
                    value["latest_reading_position"],
                    context="checkpoint latest reading position",
                )
            ),
        )


class CheckpointContextState(StrEnum):
    """Compatibility state at the canonical checkpoint-history boundary."""

    NEW_THREAD = "new_thread"
    PRESENT = "present"
    PRE_SIDECAR = "pre_sidecar"


@dataclass(frozen=True, slots=True)
class CheckpointContextResult:
    """Distinguish an empty thread from current and pre-sidecar checkpoints."""

    state: CheckpointContextState
    facts: CheckpointContextFacts | None = None

    def __post_init__(self) -> None:
        if (self.state is CheckpointContextState.PRESENT) != isinstance(
            self.facts, CheckpointContextFacts
        ):
            raise ValueError("checkpoint context state does not match its facts")

    @classmethod
    def new_thread(cls) -> "CheckpointContextResult":
        return cls(state=CheckpointContextState.NEW_THREAD)

    @classmethod
    def present(cls, facts: CheckpointContextFacts) -> "CheckpointContextResult":
        return cls(state=CheckpointContextState.PRESENT, facts=facts)

    @classmethod
    def pre_sidecar(cls) -> "CheckpointContextResult":
        return cls(state=CheckpointContextState.PRE_SIDECAR)


def _snapshots(value: object, *, context: str) -> tuple[ProjectDocumentSnapshot, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{context} must be an array")
    snapshots: list[ProjectDocumentSnapshot] = []
    seen: set[str] = set()
    for raw in value:
        snapshot = ProjectDocumentSnapshot.from_metadata(raw)
        if snapshot is None or snapshot.id in seen:
            raise ValueError(f"{context} contains an invalid entry")
        snapshots.append(snapshot)
        seen.add(snapshot.id)
    return tuple(snapshots)


__all__ = [
    "CHECKPOINT_CONTEXT_FACTS_KEY",
    "CheckpointContextFacts",
    "CheckpointContextResult",
    "CheckpointContextState",
]
