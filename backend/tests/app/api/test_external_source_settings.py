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
    assert all(set(row) == {"source", "enabled"} for row in payload)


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
    assert response.json() == {
        "source": source,
        "enabled": not previous["enabled"],
    }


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


@pytest.mark.parametrize("source", ["nlab", "stacks", "wikipedia"])
async def test_reenable_wakes_scheduler_after_preference_is_committed(
    app,
    client,
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
) -> None:
    from app.external_sources.models import ExternalSourceSetting

    await client.put(
        f"/api/v1/settings/external-sources/{source}", json={"enabled": False}
    )
    wakes = 0

    def wake():
        nonlocal wakes
        wakes += 1

    monkeypatch.setattr(app.state.external_source_scheduler, "wake", wake)
    response = await client.put(
        f"/api/v1/settings/external-sources/{source}", json={"enabled": True}
    )

    assert response.status_code == 200
    assert wakes == 1
    async with session_factory() as session:
        setting = await session.get(ExternalSourceSetting, source)
        assert setting is not None and setting.enabled
