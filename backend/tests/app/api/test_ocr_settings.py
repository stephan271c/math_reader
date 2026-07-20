from __future__ import annotations

from pathlib import Path

import pytest

from app.settings.ocr import (
    MineruOcrPreference,
    MineruRuntimeStatus,
    OcrSettingsService,
)


async def test_get_ocr_settings_reports_default_active_and_configured(client) -> None:
    response = await client.get("/api/v1/settings/ocr")

    assert response.status_code == 200
    assert response.json() == {
        "active": {"provider": "glmocr"},
        "configured": {"provider": "glmocr"},
        "restart_required": False,
        "active_mineru_runtime": None,
    }


async def test_put_changes_configured_without_changing_active_and_can_revert(
    client,
) -> None:
    executable = "/opt/mineru/.venv/bin/mineru"
    changed = await client.put(
        "/api/v1/settings/ocr",
        json={
            "provider": "mineru",
            "mineru_executable": executable,
        },
    )

    assert changed.status_code == 200
    assert changed.json() == {
        "active": {"provider": "glmocr"},
        "configured": {
            "provider": "mineru",
            "mineru_executable": executable,
        },
        "restart_required": True,
        "active_mineru_runtime": None,
    }
    reread = await client.get("/api/v1/settings/ocr")
    assert reread.json() == changed.json()

    restored = await client.put(
        "/api/v1/settings/ocr",
        json={"provider": "glmocr"},
    )

    assert restored.status_code == 200
    assert restored.json() == {
        "active": {"provider": "glmocr"},
        "configured": {"provider": "glmocr"},
        "restart_required": False,
        "active_mineru_runtime": None,
    }


async def test_put_preserves_mineru_null_discovery(client) -> None:
    response = await client.put(
        "/api/v1/settings/ocr",
        json={"provider": "mineru", "mineru_executable": None},
    )

    assert response.status_code == 200
    assert response.json()["configured"] == {
        "provider": "mineru",
        "mineru_executable": None,
    }
    assert response.json()["active_mineru_runtime"] is None


async def test_get_and_put_reuse_cached_active_mineru_readiness(
    client,
    app,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    existing_service = app.state.ocr_settings_service
    active = MineruOcrPreference(
        provider="mineru",
        mineru_executable="/opt/MinerU Install/bin/mineru",
    )
    readiness = MineruRuntimeStatus(
        available=True,
        executable=active.mineru_executable,
        version="2.7.1",
        discovery_source="configured",
        reason=None,
    )
    existing_service.repository.write(active)
    app.state.ocr_settings_service = OcrSettingsService(
        existing_service.repository,
        active=active,
        active_mineru_runtime=readiness,
    )
    monkeypatch.setattr(
        "app.ingestion.ocr_providers.mineru_runtime.shutil.which",
        lambda name: pytest.fail(f"settings request probed configured runtime: {name}"),
    )

    current = await client.get("/api/v1/settings/ocr")
    changed = await client.put(
        "/api/v1/settings/ocr",
        json={"provider": "mineru", "mineru_executable": None},
    )

    expected_runtime = {
        "available": True,
        "executable": active.mineru_executable,
        "version": "2.7.1",
        "discovery_source": "configured",
        "reason": None,
    }
    assert current.status_code == 200
    assert current.json()["active_mineru_runtime"] == expected_runtime
    assert changed.status_code == 200
    assert changed.json()["active_mineru_runtime"] == expected_runtime
    assert changed.json()["restart_required"] is True


async def test_active_mineru_unavailable_status_still_succeeds(client, app) -> None:
    existing_service = app.state.ocr_settings_service
    active = MineruOcrPreference(provider="mineru", mineru_executable=None)
    existing_service.repository.write(active)
    app.state.ocr_settings_service = OcrSettingsService(
        existing_service.repository,
        active=active,
        active_mineru_runtime=MineruRuntimeStatus(
            available=False,
            executable=None,
            version=None,
            discovery_source="path",
            reason="MinerU executable was not found on PATH.",
        ),
    )

    response = await client.get("/api/v1/settings/ocr")

    assert response.status_code == 200
    assert response.json()["active_mineru_runtime"] == {
        "available": False,
        "executable": None,
        "version": None,
        "discovery_source": "path",
        "reason": "MinerU executable was not found on PATH.",
    }


async def test_invalid_put_preserves_existing_config_bytes_and_status(
    client,
    app,
) -> None:
    service = app.state.ocr_settings_service
    existing = MineruOcrPreference(
        provider="mineru",
        mineru_executable="/opt/Existing MinerU/bin/mineru",
    )
    service.repository.write(existing)
    config_path = Path(service.repository.path)
    previous_bytes = config_path.read_bytes()
    previous_response = await client.get("/api/v1/settings/ocr")
    assert previous_response.status_code == 200
    previous_status = previous_response.json()
    assert previous_status["configured"] == existing.model_dump(mode="json")

    invalid_bodies = [
        {"schema_version": 1, "ocr": {"provider": "glmocr"}},
        {
            "active": {"provider": "glmocr"},
            "configured": {"provider": "glmocr"},
            "restart_required": False,
        },
        {"provider": "glmocr", "mineru_executable": None},
        {"provider": "mineru"},
        {"provider": "mineru", "mineru_executable": "relative/mineru"},
        {"provider": "unknown"},
    ]

    for body in invalid_bodies:
        response = await client.put("/api/v1/settings/ocr", json=body)
        assert response.status_code == 422, body
        assert response.json()["error"]["code"] == "request_validation_failed"
        assert config_path.read_bytes() == previous_bytes, body

        current = await client.get("/api/v1/settings/ocr")
        assert current.status_code == 200
        assert current.json() == previous_status, body


async def test_present_malformed_config_fails_explicitly(client, app) -> None:
    service = app.state.ocr_settings_service
    config_path = Path(service.repository.path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text("{invalid", encoding="utf-8")

    response = await client.get("/api/v1/settings/ocr")

    assert response.status_code == 500
    error = response.json()["error"]
    assert error["code"] == "ocr_configuration_error"
    assert error["details"]["config_path"] == str(config_path)
    assert error["details"]["operation"] == "validate"
