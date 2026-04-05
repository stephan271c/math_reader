from __future__ import annotations


async def test_thread_document_scope_defaults_and_replacement(client, pdf_bytes: bytes) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Topology"})).json()
    first_doc = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("one.pdf", pdf_bytes, "application/pdf")},
        )
    ).json()
    second_doc = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("two.pdf", pdf_bytes + b'2', "application/pdf")},
        )
    ).json()

    thread = (
        await client.post(
            f"/api/v1/projects/{project['id']}/threads",
            json={"title": "All docs"},
        )
    ).json()
    assert thread["scope"]["uses_project_documents"] is True
    assert set(thread["scope"]["document_ids"]) == {first_doc["id"], second_doc["id"]}

    pinned_thread = (
        await client.post(
            f"/api/v1/projects/{project['id']}/threads",
            json={"title": "Pinned", "document_ids": [first_doc["id"]]},
        )
    ).json()
    assert pinned_thread["scope"]["uses_project_documents"] is False
    assert pinned_thread["scope"]["document_ids"] == [first_doc["id"]]

    replace = await client.put(
        f"/api/v1/threads/{pinned_thread['id']}/documents",
        json={"document_ids": [second_doc["id"]]},
    )
    assert replace.status_code == 200
    assert replace.json()["scope"]["document_ids"] == [second_doc["id"]]

    clear = await client.put(
        f"/api/v1/threads/{pinned_thread['id']}/documents",
        json={"document_ids": []},
    )
    assert clear.status_code == 200
    assert clear.json()["scope"]["uses_project_documents"] is True
    assert set(clear.json()["scope"]["document_ids"]) == {first_doc["id"], second_doc["id"]}

