from __future__ import annotations

from uuid import uuid4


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


async def test_get_project_returns_404_for_missing_project(client) -> None:
    response = await client.get(f"/api/v1/projects/{uuid4()}")

    assert response.status_code == 404
    assert response.json() == {"detail": "Project not found."}


async def test_create_project_returns_409_for_duplicate_name(client) -> None:
    first_response = await client.post(
        "/api/v1/projects",
        json={"name": "Geometry"},
    )
    assert first_response.status_code == 201

    duplicate_response = await client.post(
        "/api/v1/projects",
        json={"name": "Geometry"},
    )

    assert duplicate_response.status_code == 409
    assert duplicate_response.json() == {
        "detail": "A project with this name already exists."
    }


async def test_update_project_returns_409_for_duplicate_name(client) -> None:
    first_response = await client.post(
        "/api/v1/projects",
        json={"name": "Geometry"},
    )
    assert first_response.status_code == 201
    second_response = await client.post(
        "/api/v1/projects",
        json={"name": "Topology"},
    )
    assert second_response.status_code == 201

    update_response = await client.patch(
        f"/api/v1/projects/{second_response.json()['id']}",
        json={"name": "Geometry"},
    )

    assert update_response.status_code == 409
    assert update_response.json() == {
        "detail": "A project with this name already exists."
    }
