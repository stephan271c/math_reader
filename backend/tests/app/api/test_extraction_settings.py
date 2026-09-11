from __future__ import annotations


async def test_get_extraction_settings_reports_backend_defaults(app, client) -> None:
    app.state.settings = app.state.settings.model_copy(
        update={"app_extraction_concurrency": 3}
    )
    response = await client.get("/api/v1/settings/extraction")

    assert response.status_code == 200
    assert response.json() == {"chunk_limit": 30_000, "concurrency": 3}
