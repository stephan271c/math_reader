from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, is_dataclass, replace
from uuid import UUID, uuid4

import pytest

from app.chat.context.generated_types import GeneratedContextMessageDraft
from app.chat.runs.replacement import (
    ChatMessageUpdatePlan,
    ChatReplacementPlan,
    apply_replacement_plan,
)


class _ReplacementRepositorySpy:
    def __init__(self, *, actual_tail: tuple[UUID, ...]) -> None:
        self.actual_tail = actual_tail
        self.updated_metadata_json: object = None
        self.context_metadata_jsons: tuple[object, ...] = ()

    async def list_visible_tail_message_ids(
        self,
        *,
        thread_id: UUID,
        limit: int,
    ) -> tuple[UUID, ...]:
        return self.actual_tail[:limit]

    async def replace_context_messages_for_human(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
        turn_id: UUID,
        generated_context_drafts: tuple[GeneratedContextMessageDraft, ...],
    ) -> None:
        self.context_metadata_jsons = tuple(
            draft.metadata_json for draft in generated_context_drafts
        )

    async def get_message(self, *, thread_id: UUID, message_id: UUID) -> object:
        return object()

    async def update_message(
        self,
        message: object,
        *,
        content: str,
        metadata_json: object,
        turn_id: UUID,
    ) -> object:
        self.updated_metadata_json = metadata_json
        return message

    async def list_messages_by_ids(
        self,
        *,
        thread_id: UUID,
        message_ids: tuple[UUID, ...],
    ) -> tuple[object, ...]:
        return ()


def test_replacement_plan_is_immutable_after_construction() -> None:
    human_message_id = uuid4()
    assistant_message_id = uuid4()
    plan = ChatReplacementPlan.for_rerun(
        assistant_message_id=assistant_message_id,
        human_message_id=human_message_id,
        turn_id=uuid4(),
    )

    with pytest.raises(FrozenInstanceError):
        plan.delete_message_ids = ()

    with pytest.raises(FrozenInstanceError):
        plan.expected_tail_message_ids = ()

    with pytest.raises(FrozenInstanceError):
        plan.human_message_id = uuid4()

    with pytest.raises(FrozenInstanceError):
        plan.turn_id = uuid4()

    with pytest.raises(FrozenInstanceError):
        plan.update_human_message = ChatMessageUpdatePlan(
            message_id=human_message_id,
            content="edited",
            metadata_json=None,
            turn_id=uuid4(),
        )


def test_message_update_plan_is_immutable_after_construction() -> None:
    update_plan = ChatMessageUpdatePlan(
        message_id=uuid4(),
        content="edited",
        metadata_json=None,
        turn_id=uuid4(),
    )

    with pytest.raises(FrozenInstanceError):
        update_plan.turn_id = uuid4()

    with pytest.raises(FrozenInstanceError):
        update_plan.message_id = uuid4()


def test_message_update_plan_metadata_is_copy_isolated() -> None:
    metadata_json = {
        "citation_context": {"current_pdf_document_id": "original-document"}
    }
    update_plan = ChatMessageUpdatePlan(
        message_id=uuid4(),
        content="edited",
        metadata_json=metadata_json,
        turn_id=uuid4(),
    )

    metadata_json["citation_context"]["current_pdf_document_id"] = "mutated-document"
    assert update_plan.metadata_json == {
        "citation_context": {"current_pdf_document_id": "original-document"}
    }

    projected_metadata = update_plan.metadata_json
    assert projected_metadata is not None
    projected_metadata["citation_context"]["current_pdf_document_id"] = (
        "accessor-mutated-document"
    )

    assert update_plan.metadata_json == {
        "citation_context": {"current_pdf_document_id": "original-document"}
    }


def test_generated_context_message_draft_is_simple_dataclass_dto() -> None:
    metadata_json = {
        "reading_position": {
            "current_pdf_name": "original.pdf",
            "document_id": "document-1",
        },
        "current_pdf_page": None,
    }
    draft = GeneratedContextMessageDraft(
        event="reading_position",
        content="Reading original.pdf",
        metadata_json=metadata_json,
    )

    assert is_dataclass(draft)
    assert [field.name for field in fields(draft)] == [
        "event",
        "content",
        "metadata_json",
    ]
    assert replace(draft, content="Updated").metadata_json is metadata_json

    metadata_json["reading_position"]["current_pdf_name"] = "mutated.pdf"
    assert draft.metadata_json["reading_position"]["current_pdf_name"] == "mutated.pdf"


def test_generated_context_draft_metadata_is_copy_isolated_in_replacement_plan() -> (
    None
):
    metadata_json = {
        "reading_position": {
            "current_pdf_name": "original.pdf",
            "document_id": "document-1",
        },
        "current_pdf_page": None,
    }
    draft = GeneratedContextMessageDraft(
        event="reading_position",
        content="Reading original.pdf",
        metadata_json=metadata_json,
    )
    plan = ChatReplacementPlan.for_rerun(
        assistant_message_id=uuid4(),
        human_message_id=uuid4(),
        turn_id=uuid4(),
        generated_context_drafts=(draft,),
    )

    assert "generated_context_drafts" not in {
        field.name for field in fields(ChatReplacementPlan)
    }

    metadata_json["reading_position"]["current_pdf_name"] = "mutated.pdf"
    first_property_projection = plan.generated_context_drafts
    assert first_property_projection[0].metadata_json == {
        "reading_position": {
            "current_pdf_name": "original.pdf",
            "document_id": "document-1",
        },
        "current_pdf_page": None,
    }

    projected_metadata = plan.generated_context_draft_projections()[0].metadata_json
    projected_metadata["reading_position"]["current_pdf_name"] = "accessor-mutated.pdf"

    first_property_projection[0].metadata_json["reading_position"][
        "current_pdf_name"
    ] = "property-view-mutated.pdf"

    second_property_projection = plan.generated_context_drafts
    assert (
        first_property_projection[0].metadata_json
        is not second_property_projection[0].metadata_json
    )
    assert second_property_projection[0].metadata_json == {
        "reading_position": {
            "current_pdf_name": "original.pdf",
            "document_id": "document-1",
        },
        "current_pdf_page": None,
    }

    assert plan.generated_context_draft_projections()[0].metadata_json == {
        "reading_position": {
            "current_pdf_name": "original.pdf",
            "document_id": "document-1",
        },
        "current_pdf_page": None,
    }


async def test_apply_replacement_plan_uses_stable_metadata_projections() -> None:
    human_message_id = uuid4()
    turn_id = uuid4()
    assistant_message_id = uuid4()
    update_metadata_json = {
        "citation_context": {"current_pdf_document_id": "original-document"}
    }
    context_metadata_json = {
        "reading_position": {
            "current_pdf_name": "original.pdf",
            "document_id": "document-1",
        },
        "current_pdf_page": None,
    }
    update_plan = ChatMessageUpdatePlan(
        message_id=human_message_id,
        content="edited",
        metadata_json=update_metadata_json,
        turn_id=turn_id,
    )
    draft = GeneratedContextMessageDraft(
        event="reading_position",
        content="Reading original.pdf",
        metadata_json=context_metadata_json,
    )
    plan = ChatReplacementPlan.for_edit(
        human_message_id=human_message_id,
        turn_id=turn_id,
        delete_message_ids=(assistant_message_id,),
        update_human_message=update_plan,
        generated_context_drafts=(draft,),
    )

    update_metadata_json["citation_context"]["current_pdf_document_id"] = (
        "mutated-document"
    )
    context_metadata_json["reading_position"]["current_pdf_name"] = "mutated.pdf"
    assert plan.update_human_message is not None
    update_projection = plan.update_human_message.metadata_json
    assert update_projection is not None
    update_projection["citation_context"]["current_pdf_document_id"] = (
        "accessor-mutated-document"
    )
    context_projection = plan.generated_context_drafts[0].metadata_json
    context_projection["reading_position"]["current_pdf_name"] = "accessor-mutated.pdf"

    repository = _ReplacementRepositorySpy(
        actual_tail=(human_message_id, assistant_message_id)
    )

    await apply_replacement_plan(
        repository=repository,
        thread_id=uuid4(),
        replacement_plan=plan,
    )

    assert repository.updated_metadata_json == {
        "citation_context": {"current_pdf_document_id": "original-document"}
    }
    assert repository.context_metadata_jsons == (
        {
            "reading_position": {
                "current_pdf_name": "original.pdf",
                "document_id": "document-1",
            },
            "current_pdf_page": None,
        },
    )


def test_replacement_plan_normalizes_list_inputs_to_tuples() -> None:
    human_message_id = uuid4()
    turn_id = uuid4()
    assistant_message_id = uuid4()
    update_plan = ChatMessageUpdatePlan(
        message_id=human_message_id,
        content="edited",
        metadata_json=None,
        turn_id=turn_id,
    )

    plan = ChatReplacementPlan(
        expected_tail_message_ids=[human_message_id, assistant_message_id],
        human_message_id=human_message_id,
        turn_id=turn_id,
        delete_message_ids=[assistant_message_id],
        update_human_message=update_plan,
        generated_context_drafts=[],
    )

    assert plan.expected_tail_message_ids == (human_message_id, assistant_message_id)
    assert plan.delete_message_ids == (assistant_message_id,)
    assert plan.generated_context_drafts == ()
    assert isinstance(plan.expected_tail_message_ids, tuple)
    assert isinstance(plan.delete_message_ids, tuple)
    assert isinstance(plan.generated_context_drafts, tuple)


def test_replacement_plan_rejects_invalid_edit_update_message_id() -> None:
    human_message_id = uuid4()
    turn_id = uuid4()

    with pytest.raises(ValueError, match="update message id"):
        ChatReplacementPlan(
            expected_tail_message_ids=(human_message_id,),
            human_message_id=human_message_id,
            turn_id=turn_id,
            update_human_message=ChatMessageUpdatePlan(
                message_id=uuid4(),
                content="edited",
                metadata_json=None,
                turn_id=turn_id,
            ),
        )


def test_replacement_plan_rejects_invalid_edit_update_turn_id() -> None:
    human_message_id = uuid4()

    with pytest.raises(ValueError, match="update turn id"):
        ChatReplacementPlan(
            expected_tail_message_ids=(human_message_id,),
            human_message_id=human_message_id,
            turn_id=uuid4(),
            update_human_message=ChatMessageUpdatePlan(
                message_id=human_message_id,
                content="edited",
                metadata_json=None,
                turn_id=uuid4(),
            ),
        )


def test_replacement_plan_rejects_invalid_rerun_delete_ids() -> None:
    assistant_message_id = uuid4()

    with pytest.raises(ValueError, match="delete ids"):
        ChatReplacementPlan(
            expected_tail_message_ids=(assistant_message_id,),
            human_message_id=uuid4(),
            turn_id=uuid4(),
            delete_message_ids=(uuid4(),),
        )


def test_replacement_plan_rejects_rerun_deleting_human_message() -> None:
    human_message_id = uuid4()

    with pytest.raises(ValueError, match="must differ from the human message id"):
        ChatReplacementPlan(
            expected_tail_message_ids=(human_message_id,),
            human_message_id=human_message_id,
            turn_id=uuid4(),
            delete_message_ids=(human_message_id,),
        )


def test_replacement_plan_rejects_edit_tail_without_human_message_first() -> None:
    human_message_id = uuid4()
    turn_id = uuid4()

    with pytest.raises(ValueError, match="expected tail must start"):
        ChatReplacementPlan(
            expected_tail_message_ids=(uuid4(),),
            human_message_id=human_message_id,
            turn_id=turn_id,
            update_human_message=ChatMessageUpdatePlan(
                message_id=human_message_id,
                content="edited",
                metadata_json=None,
                turn_id=turn_id,
            ),
        )


def test_replacement_plan_rejects_edit_deleting_human_message() -> None:
    human_message_id = uuid4()
    turn_id = uuid4()

    with pytest.raises(ValueError, match="must not include the human message id"):
        ChatReplacementPlan(
            expected_tail_message_ids=(human_message_id, human_message_id),
            human_message_id=human_message_id,
            turn_id=turn_id,
            delete_message_ids=(human_message_id,),
            update_human_message=ChatMessageUpdatePlan(
                message_id=human_message_id,
                content="edited",
                metadata_json=None,
                turn_id=turn_id,
            ),
        )


def test_replacement_plan_rejects_edit_duplicate_delete_ids() -> None:
    human_message_id = uuid4()
    turn_id = uuid4()
    assistant_message_id = uuid4()

    with pytest.raises(ValueError, match="duplicate ids"):
        ChatReplacementPlan(
            expected_tail_message_ids=(
                human_message_id,
                assistant_message_id,
                assistant_message_id,
            ),
            human_message_id=human_message_id,
            turn_id=turn_id,
            delete_message_ids=(assistant_message_id, assistant_message_id),
            update_human_message=ChatMessageUpdatePlan(
                message_id=human_message_id,
                content="edited",
                metadata_json=None,
                turn_id=turn_id,
            ),
        )


def test_replacement_plan_named_constructors_build_valid_rerun_and_edit_plans() -> None:
    human_message_id = uuid4()
    turn_id = uuid4()
    assistant_message_id = uuid4()
    update_plan = ChatMessageUpdatePlan(
        message_id=human_message_id,
        content="edited",
        metadata_json=None,
        turn_id=turn_id,
    )

    rerun_plan = ChatReplacementPlan.for_rerun(
        assistant_message_id=assistant_message_id,
        human_message_id=human_message_id,
        turn_id=turn_id,
    )
    edit_plan = ChatReplacementPlan.for_edit(
        human_message_id=human_message_id,
        turn_id=turn_id,
        delete_message_ids=(assistant_message_id,),
        update_human_message=update_plan,
    )

    assert rerun_plan.expected_tail_message_ids == (assistant_message_id,)
    assert rerun_plan.delete_message_ids == (assistant_message_id,)
    assert rerun_plan.update_human_message is None
    assert edit_plan.expected_tail_message_ids == (
        human_message_id,
        assistant_message_id,
    )
    assert edit_plan.delete_message_ids == (assistant_message_id,)
    assert edit_plan.update_human_message == update_plan
