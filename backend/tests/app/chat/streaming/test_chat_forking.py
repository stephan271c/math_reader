from __future__ import annotations

from uuid import UUID


async def _create_thread(client, project_id: str, *, title: str) -> dict:
    response = await client.post(
        f"/api/v1/projects/{project_id}/chat/threads",
        json={"title": title},
    )
    assert response.status_code == 201, response.text
    return response.json()


async def _run(client, thread_id: str, message: str) -> None:
    response = await client.post(
        f"/api/v1/chat/threads/{thread_id}/runs/stream",
        json={"message": message},
    )
    assert response.status_code == 200, response.text


async def _messages(client, thread_id: str) -> list[dict]:
    response = await client.get(f"/api/v1/chat/threads/{thread_id}/messages")
    assert response.status_code == 200, response.text
    return response.json()


async def _fork(client, thread_id: str, assistant_message_id: str) -> dict:
    response = await client.post(
        f"/api/v1/chat/threads/{thread_id}/messages/{assistant_message_id}/fork"
    )
    assert response.status_code == 201, response.text
    return response.json()


async def test_fork_creates_named_thread_with_history_through_target(client) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Forks"})).json()
    source = await _create_thread(client, project["id"], title="Thread A")
    await _run(client, source["id"], "First question")
    await _run(client, source["id"], "Second question")
    source_messages = await _messages(client, source["id"])

    first_fork = await _fork(client, source["id"], source_messages[1]["id"])

    assert first_fork["title"] == "Thread A (2)"
    fork_messages = await _messages(client, first_fork["id"])
    assert [(message["role"], message["content"]) for message in fork_messages] == [
        ("human", "First question"),
        ("ai", "Echo: First question"),
    ]
    assert {message["id"] for message in fork_messages}.isdisjoint(
        {message["id"] for message in source_messages}
    )

    await _run(client, first_fork["id"], "Fork-only question")
    continued_messages = await _messages(client, first_fork["id"])
    assert [message["content"] for message in continued_messages] == [
        "First question",
        "Echo: First question",
        "Fork-only question",
        "Echo: Fork-only question",
    ]
    assert [
        message["content"] for message in await _messages(client, source["id"])
    ] == [
        "First question",
        "Echo: First question",
        "Second question",
        "Echo: Second question",
    ]


async def test_fork_names_increment_across_the_same_lineage(client) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Fork names"})
    ).json()
    source = await _create_thread(client, project["id"], title="Thread A")
    await _run(client, source["id"], "Question")
    source_assistant = (await _messages(client, source["id"]))[1]

    second = await _fork(client, source["id"], source_assistant["id"])
    third = await _fork(client, source["id"], source_assistant["id"])
    second_assistant = (await _messages(client, second["id"]))[1]
    fourth = await _fork(client, second["id"], second_assistant["id"])

    assert [second["title"], third["title"], fourth["title"]] == [
        "Thread A (2)",
        "Thread A (3)",
        "Thread A (4)",
    ]


async def test_renamed_fork_starts_new_naming_lineage_without_reusing_old_number(
    client,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Renamed forks"})
    ).json()
    source = await _create_thread(client, project["id"], title="Thread A")
    await _run(client, source["id"], "Question")
    source_assistant = (await _messages(client, source["id"]))[1]
    second = await _fork(client, source["id"], source_assistant["id"])

    rename_response = await client.patch(
        f"/api/v1/chat/threads/{second['id']}",
        json={"title": "  My   fork  "},
    )
    assert rename_response.status_code == 200, rename_response.text
    assert rename_response.json()["title"] == "My fork"

    renamed_assistant = (await _messages(client, second["id"]))[1]
    renamed_child = await _fork(client, second["id"], renamed_assistant["id"])
    original_child = await _fork(client, source["id"], source_assistant["id"])

    assert renamed_child["title"] == "My fork (2)"
    assert original_child["title"] == "Thread A (3)"


async def test_fork_rejects_non_assistant_target(client) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Invalid fork"})
    ).json()
    thread = await _create_thread(client, project["id"], title="Thread")
    await _run(client, thread["id"], "Question")
    human_message = (await _messages(client, thread["id"]))[0]

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{human_message['id']}/fork"
    )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "chat_invalid_fork_target"


async def test_fork_rolls_back_thread_when_checkpoint_history_is_missing(
    client,
    app,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Missing checkpoint"})
    ).json()
    source = await _create_thread(client, project["id"], title="Source")
    await _run(client, source["id"], "Question")
    assistant_message = (await _messages(client, source["id"]))[1]
    await app.state.pdf_chat_checkpoint_history.delete_thread(UUID(source["id"]))

    response = await client.post(
        f"/api/v1/chat/threads/{source['id']}/messages/{assistant_message['id']}/fork"
    )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "chat_checkpoint_unavailable"
    threads = (
        await client.get(f"/api/v1/projects/{project['id']}/chat/threads")
    ).json()
    assert [thread["id"] for thread in threads] == [source["id"]]
