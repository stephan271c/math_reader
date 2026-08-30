from __future__ import annotations

import json
import os
from pathlib import Path, PurePosixPath
import stat

import pytest
from pydantic import ValidationError

import app.settings.application_preferences as application_preferences_module
from app.host_tools.runtime import HostToolProcessState
from app.ingestion.ocr_providers.mineru_runtime import (
    AvailableMineruRuntime,
    MineruProcessState,
    UnavailableMineruRuntime,
)
from app.settings.application_preferences import (
    ApplicationPreferencesError,
    ApplicationPreferencesFile,
    ApplicationPreferencesRepository,
    DEFAULT_OCR_PREFERENCE,
    GlmOcrPreference,
    MineruOcrPreference,
    OCR_BOOT_PREFERENCE_ENV,
    OcrSettingsService,
    get_process_boot_ocr_preference,
    resolve_boot_ocr_preference,
    resolve_application_preferences_path,
    serialize_ocr_boot_preference,
)


def test_linux_config_path_honors_absolute_xdg_home() -> None:
    assert resolve_application_preferences_path(
        platform="linux",
        environ={"XDG_CONFIG_HOME": "/mnt/user-config"},
        home="/home/reader",
    ) == PurePosixPath("/mnt/user-config/math_reader/config.json")


@pytest.mark.parametrize("xdg_home", [None, "relative/config"])
def test_linux_config_path_falls_back_to_home_for_unusable_xdg_home(
    xdg_home: str | None,
) -> None:
    environ = {} if xdg_home is None else {"XDG_CONFIG_HOME": xdg_home}

    assert resolve_application_preferences_path(
        platform="linux",
        environ=environ,
        home="/home/reader",
    ) == PurePosixPath("/home/reader/.config/math_reader/config.json")


def test_macos_config_path_uses_application_support() -> None:
    assert resolve_application_preferences_path(
        platform="darwin",
        environ={},
        home="/Users/reader",
    ) == PurePosixPath(
        "/Users/reader/Library/Application Support/Math Reader/config.json"
    )


@pytest.mark.parametrize(
    ("platform", "override"),
    [("linux", "portable/config.json"), ("darwin", "Applications/config.json")],
)
def test_explicit_config_path_override_wins_without_requiring_absolute(
    platform: str,
    override: str,
) -> None:
    resolved = resolve_application_preferences_path(
        platform=platform,
        environ={
            "MATH_READER_CONFIG_PATH": override,
            "XDG_CONFIG_HOME": "/ignored",
        },
        home="/ignored-home",
    )

    assert resolved == PurePosixPath(override)


def test_config_path_rejects_unsupported_platforms() -> None:
    with pytest.raises(ApplicationPreferencesError, match="Unsupported platform"):
        resolve_application_preferences_path(
            platform="win32",
            environ={"MATH_READER_CONFIG_PATH": "portable/config.json"},
            home="/home/reader",
        )


def test_present_blank_config_path_override_fails_explicitly() -> None:
    with pytest.raises(
        ApplicationPreferencesError,
        match="MATH_READER_CONFIG_PATH must be nonblank when present",
    ):
        resolve_application_preferences_path(
            platform="linux",
            environ={
                "MATH_READER_CONFIG_PATH": " ",
                "XDG_CONFIG_HOME": "/must-not-be-used",
            },
            home="/must-not-be-used",
        )


def test_missing_config_defaults_to_glm_without_writing(tmp_path: Path) -> None:
    path = tmp_path / "missing" / "config.json"
    repository = ApplicationPreferencesRepository(path)

    assert repository.read_ocr() == DEFAULT_OCR_PREFERENCE
    assert not path.exists()
    assert not path.parent.exists()


@pytest.mark.parametrize(
    "preference",
    [
        GlmOcrPreference(provider="glmocr"),
        MineruOcrPreference(provider="mineru", mineru_path=None),
        MineruOcrPreference(
            provider="mineru",
            mineru_path="/opt/mineru-project",
        ),
        MineruOcrPreference(
            provider="mineru",
            mineru_path="/opt/mineru-project/.venv/bin/mineru",
        ),
    ],
)
def test_valid_config_round_trip_preserves_versioned_schema(
    tmp_path: Path,
    preference: GlmOcrPreference | MineruOcrPreference,
) -> None:
    path = tmp_path / "config" / "config.json"
    repository = ApplicationPreferencesRepository(path)

    repository.write_ocr(preference)

    assert repository.read_ocr() == preference
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload == {
        "schema_version": 1,
        "ocr": preference.model_dump(mode="json"),
        "vector_embeddings": {"device": "gpu"},
    }
    assert "mineru_executable" not in payload["ocr"]


def test_posix_mineru_path_with_spaces_is_preserved_exactly() -> None:
    executable = "/opt/MinerU Install/.venv/bin/mineru"

    config = ApplicationPreferencesFile.model_validate(
        {
            "schema_version": 1,
            "ocr": {
                "provider": "mineru",
                "mineru_path": executable,
            },
        }
    )

    assert config.ocr.mineru_path == executable
    assert config.model_dump(mode="json")["ocr"]["mineru_path"] == executable


@pytest.mark.parametrize(
    "executable",
    [
        "bin/mineru",
        "Applications/MinerU/mineru",
    ],
)
def test_mineru_rejects_relative_posix_path(executable: str) -> None:
    with pytest.raises(ValidationError, match="absolute POSIX path"):
        ApplicationPreferencesFile.model_validate(
            {
                "schema_version": 1,
                "ocr": {
                    "provider": "mineru",
                    "mineru_path": executable,
                },
            }
        )


def test_mineru_rejects_blank_path() -> None:
    with pytest.raises(ValidationError, match="nonblank"):
        MineruOcrPreference(provider="mineru", mineru_path=" \t")


def test_mineru_rejects_nul_in_path() -> None:
    with pytest.raises(ValidationError, match="NUL characters"):
        ApplicationPreferencesFile.model_validate(
            {
                "schema_version": 1,
                "ocr": {
                    "provider": "mineru",
                    "mineru_path": "/opt/mineru/bin/min\x00eru",
                },
            }
        )


def test_mineru_rejects_legacy_executable_field() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ApplicationPreferencesFile.model_validate(
            {
                "schema_version": 1,
                "ocr": {
                    "provider": "mineru",
                    "mineru_path": "/opt/mineru-project",
                    "mineru_executable": "/opt/mineru-project/.venv/bin/mineru",
                },
            }
        )


def test_glm_variant_rejects_mineru_only_field() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ApplicationPreferencesFile.model_validate(
            {
                "schema_version": 1,
                "ocr": {
                    "provider": "glmocr",
                    "mineru_path": None,
                },
            }
        )


@pytest.mark.parametrize(
    "schema_version",
    [
        pytest.param(True, id="true"),
        pytest.param(1.0, id="float"),
        pytest.param("1", id="string"),
        pytest.param(0, id="zero"),
        pytest.param(2, id="future"),
    ],
)
def test_config_file_rejects_non_exact_schema_version(schema_version: object) -> None:
    payload = json.dumps(
        {"schema_version": schema_version, "ocr": {"provider": "glmocr"}}
    )

    with pytest.raises(ValidationError):
        ApplicationPreferencesFile.model_validate_json(payload)


def test_config_file_accepts_json_integer_schema_version_one() -> None:
    config = ApplicationPreferencesFile.model_validate_json(
        '{"schema_version":1,"ocr":{"provider":"glmocr"}}'
    )

    assert config.schema_version == 1


@pytest.mark.parametrize(
    ("payload", "expected_issue"),
    [
        (b"{not-json", "Invalid JSON"),
        (
            json.dumps({"schema_version": 1, "ocr": {"provider": "unknown"}}).encode(),
            "Input tag 'unknown'",
        ),
    ],
)
def test_present_invalid_config_fails_explicitly(
    tmp_path: Path,
    payload: bytes,
    expected_issue: str,
) -> None:
    path = tmp_path / "config.json"
    path.write_bytes(payload)

    with pytest.raises(ApplicationPreferencesError) as exc_info:
        ApplicationPreferencesRepository(path).read_ocr()

    assert str(path) in str(exc_info.value)
    assert expected_issue in json.dumps(exc_info.value.details)


def test_write_uses_same_directory_atomic_replace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "settings" / "config.json"
    repository = ApplicationPreferencesRepository(path)
    replace_calls: list[tuple[Path, Path]] = []
    real_replace = os.replace

    def capture_replace(source: str | os.PathLike[str], target: str | os.PathLike[str]):
        replace_calls.append((Path(source), Path(target)))
        real_replace(source, target)

    monkeypatch.setattr(application_preferences_module.os, "replace", capture_replace)

    repository.write_ocr(GlmOcrPreference(provider="glmocr"))

    assert len(replace_calls) == 1
    temporary_path, target_path = replace_calls[0]
    assert temporary_path.parent == path.parent
    assert target_path == path
    assert repository.read_ocr() == DEFAULT_OCR_PREFERENCE


def test_failed_atomic_replace_preserves_previous_config_and_cleans_temporary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "settings" / "config.json"
    repository = ApplicationPreferencesRepository(path)
    repository.write_ocr(GlmOcrPreference(provider="glmocr"))
    previous_payload = path.read_bytes()

    def fail_replace(source: object, target: object) -> None:
        del source, target
        raise OSError("replace failed")

    monkeypatch.setattr(application_preferences_module.os, "replace", fail_replace)

    with pytest.raises(ApplicationPreferencesError, match="replace failed"):
        repository.write_ocr(MineruOcrPreference(provider="mineru", mineru_path=None))

    assert path.read_bytes() == previous_payload
    assert list(path.parent.glob(f".{path.name}.*.tmp")) == []


@pytest.mark.skipif(os.name != "posix", reason="POSIX mode contract")
def test_write_applies_restrictive_posix_permissions(tmp_path: Path) -> None:
    parent = tmp_path / "new-settings"
    path = parent / "config.json"

    ApplicationPreferencesRepository(path).write_ocr(DEFAULT_OCR_PREFERENCE)

    assert stat.S_IMODE(parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_service_update_persists_and_returns_preference_without_rereading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "config.json"
    repository = ApplicationPreferencesRepository(path)
    active = MineruOcrPreference(
        provider="mineru",
        mineru_path="/opt/mineru/bin/mineru",
    )
    service = OcrSettingsService(
        repository,
        active=active,
    )
    configured = MineruOcrPreference(
        provider="mineru",
        mineru_path="/srv/mineru/bin/mineru",
    )

    def fail_on_read() -> None:
        pytest.fail("OcrSettingsService.update reread the repository after writing")

    monkeypatch.setattr(repository, "read_ocr", fail_on_read)

    changed = service.update(configured)

    assert ApplicationPreferencesRepository(path).read_ocr() == configured
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "schema_version": 1,
        "ocr": configured.model_dump(mode="json"),
        "vector_embeddings": {"device": "gpu"},
    }
    assert changed.configured is configured
    assert changed.active is active
    assert set(changed.model_dump()) == {"active", "configured"}

    restored = service.update(active)

    assert ApplicationPreferencesRepository(path).read_ocr() == active
    assert restored.configured is active
    assert restored.active is active


def test_runtime_status_is_not_part_of_preference_or_config_file() -> None:
    executable = "/opt/mineru/bin/mineru"
    runtime_payload = {
        "available": True,
        "executable": executable,
        "version": "2.7.1",
        "discovery_source": "configured",
        "reason": None,
    }

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ApplicationPreferencesFile.model_validate(
            {
                "schema_version": 1,
                "ocr": {
                    "provider": "mineru",
                    "mineru_path": executable,
                    "active_mineru_runtime": runtime_payload,
                },
            }
        )


@pytest.mark.parametrize(
    "configured_path",
    [
        "/opt/MinerU Install",
        "/opt/MinerU Install/bin/mineru",
    ],
)
def test_boot_preference_snapshot_wins_over_later_repository_edits(
    tmp_path: Path,
    configured_path: str,
) -> None:
    repository = ApplicationPreferencesRepository(tmp_path / "config.json")
    repository.write_ocr(GlmOcrPreference(provider="glmocr"))
    active = MineruOcrPreference(
        provider="mineru",
        mineru_path=configured_path,
    )
    payload = serialize_ocr_boot_preference(active)

    assert (
        resolve_boot_ocr_preference(environ={OCR_BOOT_PREFERENCE_ENV: payload})
        == active
    )

    repository.write_ocr(MineruOcrPreference(provider="mineru", mineru_path=None))

    assert (
        resolve_boot_ocr_preference(environ={OCR_BOOT_PREFERENCE_ENV: payload})
        == active
    )


def test_worker_initialization_captures_required_snapshot_before_first_task(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.celery_app as celery_module

    path = tmp_path / "config.json"
    repository = ApplicationPreferencesRepository(path)
    repository.write_ocr(GlmOcrPreference(provider="glmocr"))
    monkeypatch.setenv("MATH_READER_CONFIG_PATH", str(path))
    monkeypatch.setenv(
        OCR_BOOT_PREFERENCE_ENV,
        serialize_ocr_boot_preference(GlmOcrPreference(provider="glmocr")),
    )
    get_process_boot_ocr_preference.cache_clear()
    monkeypatch.setattr(
        celery_module,
        "mineru_process_state",
        MineruProcessState(),
    )
    try:
        celery_module.celery_app.Worker(pool="solo")
        repository.write_ocr(MineruOcrPreference(provider="mineru", mineru_path=None))

        assert get_process_boot_ocr_preference() == GlmOcrPreference(provider="glmocr")
    finally:
        get_process_boot_ocr_preference.cache_clear()


def test_worker_initialization_captures_active_mineru_readiness_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.celery_app as celery_module

    preference = MineruOcrPreference(
        provider="mineru",
        mineru_path="/opt/mineru/bin/mineru",
    )
    monkeypatch.setenv(
        OCR_BOOT_PREFERENCE_ENV,
        serialize_ocr_boot_preference(preference),
    )
    get_process_boot_ocr_preference.cache_clear()
    calls: list[object] = []

    class _Resolver:
        async def resolve(self, active_preference):
            calls.append(active_preference)
            return UnavailableMineruRuntime(
                reason="MinerU executable could not be started.",
                discovery_source="configured",
                configured_path=active_preference.mineru_path,
            )

    monkeypatch.setattr(celery_module, "mineru_process_state", MineruProcessState())
    monkeypatch.setattr(celery_module, "mineru_runtime_resolver", _Resolver())
    warnings: list[str] = []
    monkeypatch.setattr(
        celery_module.logger,
        "warning",
        lambda message, *args: warnings.append(message % args),
    )
    try:
        celery_module.celery_app.Worker(pool="solo")
    finally:
        get_process_boot_ocr_preference.cache_clear()

    assert calls == [preference]
    assert warnings == [
        "MinerU OCR is unavailable for this worker: "
        "MinerU executable could not be started."
    ]


def test_worker_initialization_reports_resolved_mineru_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.celery_app as celery_module

    preference = MineruOcrPreference(
        provider="mineru",
        mineru_path="/opt/mineru-project",
    )
    runtime = AvailableMineruRuntime(
        configured_path=preference.mineru_path,
        executable="/opt/mineru-project/.venv/bin/mineru",
        version="3.4.2",
        discovery_source="configured",
    )
    monkeypatch.setenv(
        OCR_BOOT_PREFERENCE_ENV,
        serialize_ocr_boot_preference(preference),
    )
    get_process_boot_ocr_preference.cache_clear()

    class _Resolver:
        async def resolve(self, active_preference):
            assert active_preference == preference
            return runtime

    monkeypatch.setattr(celery_module, "mineru_process_state", MineruProcessState())
    monkeypatch.setattr(
        celery_module, "host_tool_process_state", HostToolProcessState()
    )
    monkeypatch.setattr(celery_module, "mineru_runtime_resolver", _Resolver())
    messages: list[str] = []
    monkeypatch.setattr(
        celery_module.logger,
        "info",
        lambda message, *args: messages.append(message % args),
    )
    try:
        celery_module.celery_app.Worker(pool="solo")
    finally:
        get_process_boot_ocr_preference.cache_clear()

    assert messages == [
        "MinerU OCR is available for this worker: version=3.4.2; "
        "executable='/opt/mineru-project/.venv/bin/mineru'; "
        "configured_path='/opt/mineru-project'; discovery_source=configured"
    ]


def test_worker_initialization_rejects_invalid_boot_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.celery_app import celery_app

    monkeypatch.setenv(OCR_BOOT_PREFERENCE_ENV, '{"provider":"unknown"}')
    get_process_boot_ocr_preference.cache_clear()

    with pytest.raises(ApplicationPreferencesError, match="invalid OCR preference"):
        celery_app.Worker(pool="solo")


@pytest.mark.parametrize(
    ("environ", "message"),
    [
        pytest.param({}, "required for process startup", id="missing"),
        pytest.param(
            {OCR_BOOT_PREFERENCE_ENV: "  "},
            "must be nonblank",
            id="blank",
        ),
        pytest.param(
            {OCR_BOOT_PREFERENCE_ENV: '{"provider":"unknown"}'},
            "invalid OCR preference",
            id="malformed",
        ),
    ],
)
def test_boot_preference_requires_valid_environment_payload(
    environ: dict[str, str],
    message: str,
) -> None:
    with pytest.raises(ApplicationPreferencesError, match=message):
        resolve_boot_ocr_preference(environ=environ)


def test_boot_preference_missing_environment_never_reads_configured_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = ApplicationPreferencesRepository(tmp_path / "config.json")
    repository.write_ocr(MineruOcrPreference(provider="mineru", mineru_path=None))
    monkeypatch.setenv("MATH_READER_CONFIG_PATH", str(repository.path))

    with pytest.raises(
        ApplicationPreferencesError, match="required for process startup"
    ):
        resolve_boot_ocr_preference(environ={})
