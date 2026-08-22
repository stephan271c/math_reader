from __future__ import annotations

from pathlib import Path


async def test_get_defaults_vector_embeddings_to_gpu(client) -> None:
    response = await client.get("/api/v1/settings/vector-embeddings")

    assert response.status_code == 200
    assert response.json() == {
        "active": {"device": "gpu"},
        "configured": {"device": "gpu"},
    }


async def test_put_changes_configured_mode_until_restart(client, app) -> None:
    changed = await client.put(
        "/api/v1/settings/vector-embeddings",
        json={"device": "cpu"},
    )

    assert changed.status_code == 200
    assert changed.json() == {
        "active": {"device": "gpu"},
        "configured": {"device": "cpu"},
    }
    assert (await client.get("/api/v1/settings/vector-embeddings")).json() == (
        changed.json()
    )

    config_path = Path(app.state.ocr_settings_service.repository.path)
    assert '"device": "cpu"' in config_path.read_text(encoding="utf-8")


async def test_vector_embedding_update_preserves_ocr_preference(client) -> None:
    ocr = {
        "provider": "mineru",
        "mineru_executable": "/opt/mineru/bin/mineru",
    }
    assert (await client.put("/api/v1/settings/ocr", json=ocr)).status_code == 200

    response = await client.put(
        "/api/v1/settings/vector-embeddings",
        json={"device": "cpu"},
    )

    assert response.status_code == 200
    ocr_status = (await client.get("/api/v1/settings/ocr")).json()
    assert ocr_status["configured"] == ocr


async def test_invalid_vector_embedding_mode_preserves_setting(client) -> None:
    previous = await client.get("/api/v1/settings/vector-embeddings")

    response = await client.put(
        "/api/v1/settings/vector-embeddings",
        json={"device": "metal"},
    )

    assert response.status_code == 422
    assert (await client.get("/api/v1/settings/vector-embeddings")).json() == (
        previous.json()
    )
