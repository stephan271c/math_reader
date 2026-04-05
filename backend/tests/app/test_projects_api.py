from __future__ import annotations


async def test_create_list_and_update_projects(client) -> None:
    create_response = await client.post(
        "/api/v1/projects",
        json={"name": "Geometry", "description": "Research notes"},
    )
    assert create_response.status_code == 201
    project = create_response.json()
    assert project["name"] == "Geometry"

    list_response = await client.get("/api/v1/projects")
    assert list_response.status_code == 200
    assert len(list_response.json()) == 1

    update_response = await client.patch(
        f"/api/v1/projects/{project['id']}",
        json={"description": "Updated description"},
    )
    assert update_response.status_code == 200
    assert update_response.json()["description"] == "Updated description"

