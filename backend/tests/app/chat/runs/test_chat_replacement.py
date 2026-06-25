from __future__ import annotations

from dataclasses import FrozenInstanceError
from uuid import uuid4

import pytest

from app.chat.runs.replacement import ChatMessageUpdatePlan, ChatReplacementPlan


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
