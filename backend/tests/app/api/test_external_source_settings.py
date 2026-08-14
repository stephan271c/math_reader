from __future__ import annotations

import pytest


async def test_list_returns_all_canonical_defaults_in_stable_order(client) -> None:
    response = await client.get("/api/v1/settings/external-sources")

    assert response.status_code == 200
    payload = response.json()
    assert [row["source"] for row in payload] == [
        "nlab",
        "stacks",
        "arxiv",
        "wikipedia",
    ]
    assert [row["enabled"] for row in payload] == [True, True, True, False]
    assert [row["preference_version"] for row in payload] == [1, 1, 1, 1]
    assert all(row["created_at"] and row["updated_at"] for row in payload)


@pytest.mark.parametrize("source", ["nlab", "stacks", "arxiv", "wikipedia"])
async def test_update_accepts_every_canonical_source_and_returns_committed_value(
    client,
    source: str,
) -> None:
    initial = await client.get("/api/v1/settings/external-sources")
    previous = next(row for row in initial.json() if row["source"] == source)

    response = await client.put(
        f"/api/v1/settings/external-sources/{source}",
        json={"enabled": not previous["enabled"]},
    )

    assert response.status_code == 200
    assert response.json()["source"] == source
    assert response.json()["enabled"] is not previous["enabled"]
    assert response.json()["preference_version"] == previous["preference_version"] + 1


@pytest.mark.parametrize(
    ("source", "body"),
    [
        ("mathoverflow", {"enabled": True}),
        ("nlab", {"enabled": "true"}),
        ("nlab", {"enabled": True, "status": "due"}),
        ("nlab", {}),
    ],
)
async def test_update_rejects_unknown_sources_and_invalid_bodies(
    client,
    source: str,
    body: dict[str, object],
) -> None:
    response = await client.put(
        f"/api/v1/settings/external-sources/{source}", json=body
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "request_validation_failed"
