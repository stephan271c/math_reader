from __future__ import annotations


async def test_create_list_and_update_projects(client) -> None:
    create_response = await client.post(
        "/api/v1/projects",
        json={"name": "Geometry"},
    )
    assert create_response.status_code == 201
    project = create_response.json()
    assert project["name"] == "Geometry"
    assert "description" not in project

    list_response = await client.get("/api/v1/projects")
    assert list_response.status_code == 200
    assert len(list_response.json()) == 1
    assert "description" not in list_response.json()[0]

    update_response = await client.patch(
        f"/api/v1/projects/{project['id']}",
        json={"name": "Topology"},
    )
    assert update_response.status_code == 200
    assert update_response.json()["name"] == "Topology"
    assert "description" not in update_response.json()


async def test_project_description_is_not_accepted(client) -> None:
    create_response = await client.post(
        "/api/v1/projects",
        json={"name": "Geometry", "description": "Research notes"},
    )
    assert create_response.status_code == 422
