from __future__ import annotations

from pathlib import Path

import pytest

from app.settings.application_preferences import (
    MineruOcrPreference,
    OcrSettingsService,
)


async def test_get_ocr_settings_reports_default_active_and_configured(client) -> None:
    response = await client.get("/api/v1/settings/ocr")

    assert response.status_code == 200
    assert response.json() == {
        "active": {"provider": "glmocr"},
        "configured": {"provider": "glmocr"},
    }


async def test_put_changes_configured_without_changing_active_and_can_revert(
    client,
) -> None:
    executable = "/opt/mineru/.venv/bin/mineru"
    changed = await client.put(
        "/api/v1/settings/ocr",
        json={
            "provider": "mineru",
            "mineru_path": executable,
        },
    )

    assert changed.status_code == 200
    assert changed.json() == {
        "active": {"provider": "glmocr"},
        "configured": {
            "provider": "mineru",
            "mineru_path": executable,
        },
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
    }


async def test_put_preserves_mineru_null_discovery(client) -> None:
    response = await client.put(
        "/api/v1/settings/ocr",
        json={"provider": "mineru", "mineru_path": None},
    )

    assert response.status_code == 200
    assert response.json()["configured"] == {
        "provider": "mineru",
        "mineru_path": None,
    }
    assert "active_mineru_runtime" not in response.json()


async def test_get_and_put_do_not_probe_or_report_active_mineru_readiness(
    client,
    app,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    existing_service = app.state.ocr_settings_service
    active = MineruOcrPreference(
        provider="mineru",
        mineru_path="/opt/MinerU Install/bin/mineru",
    )
    existing_service.repository.write_ocr(active)
    app.state.ocr_settings_service = OcrSettingsService(
        existing_service.repository,
        active=active,
    )
    monkeypatch.setattr(
        "app.ingestion.ocr_providers.mineru_runtime.discover_mineru",
        lambda name: pytest.fail(f"settings request probed configured runtime: {name}"),
    )

    current = await client.get("/api/v1/settings/ocr")
    changed = await client.put(
        "/api/v1/settings/ocr",
        json={"provider": "mineru", "mineru_path": None},
    )

    assert current.status_code == 200
    assert current.json() == {
        "active": active.model_dump(mode="json"),
        "configured": active.model_dump(mode="json"),
    }
    assert changed.status_code == 200
    assert "active_mineru_runtime" not in changed.json()
    assert set(changed.json()) == {"active", "configured"}


@pytest.mark.parametrize(
    "invalid_body",
    [
        pytest.param(
            {"schema_version": 1, "ocr": {"provider": "glmocr"}},
            id="repository-envelope",
        ),
        pytest.param(
            {
                "active": {"provider": "glmocr"},
                "configured": {"provider": "glmocr"},
            },
            id="status-response",
        ),
        pytest.param(
            {"provider": "glmocr", "mineru_path": None},
            id="glm-with-mineru-field",
        ),
        pytest.param({"provider": "mineru"}, id="mineru-missing-path"),
        pytest.param(
            {"provider": "mineru", "mineru_path": "relative/mineru"},
            id="relative-path",
        ),
        pytest.param(
            {
                "provider": "mineru",
                "mineru_path": "/opt/mineru-project",
                "mineru_executable": "/opt/mineru-project/.venv/bin/mineru",
            },
            id="legacy-executable-field",
        ),
        pytest.param({"provider": "unknown"}, id="unknown-provider"),
    ],
)
async def test_invalid_put_preserves_existing_config_bytes_and_status(
    client,
    app,
    invalid_body: dict[str, object],
) -> None:
    service = app.state.ocr_settings_service
    existing = MineruOcrPreference(
        provider="mineru",
        mineru_path="/opt/Existing MinerU/bin/mineru",
    )
    service.repository.write_ocr(existing)
    config_path = Path(service.repository.path)
    previous_bytes = config_path.read_bytes()
    previous_response = await client.get("/api/v1/settings/ocr")
    assert previous_response.status_code == 200
    previous_status = previous_response.json()
    assert previous_status["configured"] == existing.model_dump(mode="json")

    response = await client.put("/api/v1/settings/ocr", json=invalid_body)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "request_validation_failed"
    assert config_path.read_bytes() == previous_bytes

    current = await client.get("/api/v1/settings/ocr")
    assert current.status_code == 200
    assert current.json() == previous_status


async def test_present_malformed_config_fails_explicitly(client, app) -> None:
    service = app.state.ocr_settings_service
    config_path = Path(service.repository.path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text("{invalid", encoding="utf-8")

    response = await client.get("/api/v1/settings/ocr")

    assert response.status_code == 500
    error = response.json()["error"]
    assert error["code"] == "application_preferences_error"
    assert error["details"]["config_path"] == str(config_path)
    assert error["details"]["operation"] == "validate"
