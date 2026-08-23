from __future__ import annotations


async def test_get_extraction_settings_reports_backend_chunk_limit(client) -> None:
    response = await client.get("/api/v1/settings/extraction")

    assert response.status_code == 200
    assert response.json() == {"chunk_limit": 30_000}
