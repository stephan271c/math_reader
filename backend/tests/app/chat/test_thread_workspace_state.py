from __future__ import annotations

from types import MappingProxyType
from uuid import uuid4

import pytest

from app.chat.exceptions import ChatWorkspaceStateInvalidError
from app.chat.thread_workspace_state import (
    ThreadWorkspaceState,
    ThreadWorkspaceStateInvariantError,
    empty_thread_workspace_state,
    reconcile_project_documents,
    workspace_state_from_input,
    workspace_state_from_metadata,
    workspace_state_to_metadata,
)


def test_typed_workspace_input_constructs_canonical_state() -> None:
    first_document_id = uuid4()
    second_document_id = uuid4()
    input_pages = {second_document_id: 8, first_document_id: 3}

    state = workspace_state_from_input(
        open_document_ids=[first_document_id, second_document_id],
        active_document_id=second_document_id,
        page_by_document_id=input_pages,
        valid_document_ids={first_document_id, second_document_id},
    )
    input_pages[first_document_id] = 12

    assert state.open_document_ids == (first_document_id, second_document_id)
    assert state.active_document_id == second_document_id
    assert state.page_by_document_id == {
        first_document_id: 3,
        second_document_id: 8,
    }
    assert list(state.page_by_document_id.items()) == [
        (first_document_id, 3),
        (second_document_id, 8),
    ]


def test_workspace_state_detaches_and_freezes_direct_constructor_page_mapping() -> None:
    first_document_id = uuid4()
    second_document_id = uuid4()
    input_pages = {second_document_id: 2, first_document_id: 5}
    state = ThreadWorkspaceState(
        schema_version=1,
        open_document_ids=(first_document_id, second_document_id),
        active_document_id=first_document_id,
        page_by_document_id=input_pages,
    )

    input_pages[second_document_id] = 7

    assert list(state.page_by_document_id.items()) == [
        (second_document_id, 2),
        (first_document_id, 5),
    ]
    with pytest.raises(TypeError):
        state.page_by_document_id[first_document_id] = 9  # type: ignore[index]


def test_empty_workspace_state_has_an_immutable_empty_page_mapping() -> None:
    state = empty_thread_workspace_state()

    assert state.open_document_ids == ()
    assert list(state.page_by_document_id.items()) == []


@pytest.mark.parametrize("inconsistency", ["duplicate", "active", "page", "project"])
def test_workspace_input_rejects_cross_field_inconsistencies(
    inconsistency: str,
) -> None:
    linked_document_id = uuid4()
    other_document_id = uuid4()
    open_document_ids = [linked_document_id]
    active_document_id = linked_document_id
    page_by_document_id = {linked_document_id: 2}
    valid_document_ids = {linked_document_id, other_document_id}
    if inconsistency == "duplicate":
        open_document_ids.append(linked_document_id)
    elif inconsistency == "active":
        active_document_id = other_document_id
    elif inconsistency == "page":
        page_by_document_id = {other_document_id: 2}
    else:
        open_document_ids = [other_document_id]
        active_document_id = other_document_id
        page_by_document_id = {other_document_id: 2}
        valid_document_ids = {linked_document_id}

    with pytest.raises(ChatWorkspaceStateInvalidError):
        workspace_state_from_input(
            open_document_ids=open_document_ids,
            active_document_id=active_document_id,
            page_by_document_id=page_by_document_id,
            valid_document_ids=valid_document_ids,
        )


def test_workspace_metadata_round_trips_exactly() -> None:
    first_document_id = uuid4()
    second_document_id = uuid4()
    state = workspace_state_from_input(
        open_document_ids=[first_document_id, second_document_id],
        active_document_id=first_document_id,
        page_by_document_id={second_document_id: 9, first_document_id: 4},
        valid_document_ids={first_document_id, second_document_id},
    )

    metadata = workspace_state_to_metadata(state)
    hydrated = workspace_state_from_metadata(metadata)

    assert list(metadata["page_by_document_id"].items()) == [
        (str(first_document_id), 4),
        (str(second_document_id), 9),
    ]
    assert hydrated == state
    assert list(hydrated.page_by_document_id.items()) == [
        (first_document_id, 4),
        (second_document_id, 9),
    ]
    assert workspace_state_to_metadata(hydrated) == metadata


def test_workspace_metadata_serialization_returns_fresh_writable_containers() -> None:
    document_id = uuid4()
    state = workspace_state_from_input(
        open_document_ids=[document_id],
        active_document_id=document_id,
        page_by_document_id={document_id: 4},
        valid_document_ids={document_id},
    )
    expected_metadata = {
        "schema_version": 1,
        "open_document_ids": [str(document_id)],
        "active_document_id": str(document_id),
        "page_by_document_id": {str(document_id): 4},
    }

    metadata = workspace_state_to_metadata(state)
    metadata["open_document_ids"].clear()
    metadata["page_by_document_id"][str(document_id)] = 11

    assert list(state.page_by_document_id.items()) == [(document_id, 4)]
    assert workspace_state_to_metadata(state) == expected_metadata


@pytest.mark.parametrize(
    "metadata",
    [
        None,
        [],
        {},
        {"schema_version": 2},
        {
            "schema_version": 1,
            "open_document_ids": ["not-a-uuid"],
            "active_document_id": None,
            "page_by_document_id": {},
        },
    ],
)
def test_present_undecodable_workspace_metadata_fails_loudly(
    metadata: object,
) -> None:
    with pytest.raises(
        ThreadWorkspaceStateInvariantError,
        match="Persisted thread workspace state metadata is invalid",
    ):
        workspace_state_from_metadata(metadata)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda value: value | {"extra": True},
        lambda value: {
            key: item for key, item in value.items() if key != "active_document_id"
        },
        lambda value: MappingProxyType(value),
        lambda value: value | {"page_by_document_id": MappingProxyType({})},
    ],
)
def test_workspace_metadata_requires_exact_plain_v1_containers(mutation) -> None:
    value = {
        "schema_version": 1,
        "open_document_ids": [],
        "active_document_id": None,
        "page_by_document_id": {},
    }

    with pytest.raises(ThreadWorkspaceStateInvariantError):
        workspace_state_from_metadata(mutation(value))


@pytest.mark.parametrize(
    "field_name,invalid_value",
    [
        ("schema_version", 1.0),
        ("schema_version", True),
        ("open_document_ids", {}),
        ("open_document_ids", [uuid4()]),
        ("active_document_id", uuid4()),
        ("page_by_document_id", []),
        ("page_by_document_id", {uuid4(): 2}),
        ("page_by_document_id", {str(uuid4()): 2.0}),
        ("page_by_document_id", {str(uuid4()): True}),
    ],
)
def test_workspace_metadata_rejects_mechanically_invalid_nested_dto_fields(
    field_name: str,
    invalid_value: object,
) -> None:
    document_id = uuid4()
    metadata: dict[str, object] = {
        "schema_version": 1,
        "open_document_ids": [str(document_id)],
        "active_document_id": str(document_id),
        "page_by_document_id": {str(document_id): 2},
    }
    metadata[field_name] = invalid_value

    with pytest.raises(
        ThreadWorkspaceStateInvariantError,
        match="Persisted thread workspace state metadata is invalid",
    ):
        workspace_state_from_metadata(metadata)


def test_workspace_metadata_hydration_does_not_rerun_domain_admission() -> None:
    open_document_id = uuid4()
    other_document_id = uuid4()

    state = workspace_state_from_metadata(
        {
            "schema_version": 1,
            "open_document_ids": [
                str(open_document_id),
                str(open_document_id),
            ],
            "active_document_id": str(other_document_id),
            "page_by_document_id": {
                str(open_document_id): 0,
                str(other_document_id): -3,
            },
        }
    )

    assert state.open_document_ids == (open_document_id, open_document_id)
    assert state.active_document_id == other_document_id
    assert state.page_by_document_id == {
        open_document_id: 0,
        other_document_id: -3,
    }
    assert list(state.page_by_document_id.items()) == [
        (open_document_id, 0),
        (other_document_id, -3),
    ]


def test_reconcile_project_documents_is_an_ordered_non_mutating_projection() -> None:
    first_document_id = uuid4()
    unlinked_document_id = uuid4()
    third_document_id = uuid4()
    state = workspace_state_from_input(
        open_document_ids=[first_document_id, unlinked_document_id, third_document_id],
        active_document_id=unlinked_document_id,
        page_by_document_id={
            first_document_id: 2,
            unlinked_document_id: 5,
            third_document_id: 7,
        },
        valid_document_ids={
            first_document_id,
            unlinked_document_id,
            third_document_id,
        },
    )

    reconciled = reconcile_project_documents(
        state,
        valid_document_ids={first_document_id, third_document_id},
    )

    assert reconciled.open_document_ids == (first_document_id, third_document_id)
    assert reconciled.active_document_id is None
    assert reconciled.page_by_document_id == {
        first_document_id: 2,
        third_document_id: 7,
    }
    assert list(reconciled.page_by_document_id.items()) == [
        (first_document_id, 2),
        (third_document_id, 7),
    ]
    assert state.open_document_ids == (
        first_document_id,
        unlinked_document_id,
        third_document_id,
    )
    assert state.active_document_id == unlinked_document_id
    assert state.page_by_document_id[unlinked_document_id] == 5
