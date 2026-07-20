from __future__ import annotations

import argparse
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import stat

import pytest
from pydantic import ValidationError

import app.settings.ocr as ocr_module
from app.settings.ocr import (
    DEFAULT_OCR_PREFERENCE,
    GlmOcrPreference,
    MineruOcrPreference,
    MineruRuntimeStatus,
    OCR_BOOT_PREFERENCE_ENV,
    OcrConfigFile,
    OcrConfigRepository,
    OcrConfigurationError,
    OcrSettingsService,
    get_process_boot_ocr_preference,
    main,
    resolve_boot_ocr_preference,
    resolve_ocr_config_path,
    run_cli,
    serialize_ocr_boot_preference,
)


def test_linux_config_path_honors_absolute_xdg_home() -> None:
    assert resolve_ocr_config_path(
        platform="linux",
        environ={"XDG_CONFIG_HOME": "/mnt/user-config"},
        home="/home/reader",
    ) == PurePosixPath("/mnt/user-config/math_reader/config.json")


@pytest.mark.parametrize("xdg_home", [None, "", "relative/config"])
def test_linux_config_path_falls_back_to_home_for_unusable_xdg_home(
    xdg_home: str | None,
) -> None:
    environ = {} if xdg_home is None else {"XDG_CONFIG_HOME": xdg_home}

    assert resolve_ocr_config_path(
        platform="linux",
        environ=environ,
        home="/home/reader",
    ) == PurePosixPath("/home/reader/.config/math_reader/config.json")


def test_macos_config_path_uses_application_support() -> None:
    assert resolve_ocr_config_path(
        platform="darwin",
        environ={},
        home="/Users/reader",
    ) == PurePosixPath(
        "/Users/reader/Library/Application Support/Math Reader/config.json"
    )


def test_windows_config_path_uses_appdata_with_native_spelling() -> None:
    assert resolve_ocr_config_path(
        platform="win32",
        environ={"APPDATA": r"C:\Users\Reader\AppData\Roaming"},
        home=r"C:\Users\Reader",
    ) == PureWindowsPath(r"C:\Users\Reader\AppData\Roaming\Math Reader\config.json")


@pytest.mark.parametrize("platform", ["linux", "darwin", "win32"])
@pytest.mark.parametrize(
    "override",
    ["portable/config.json", "/var/lib/math-reader/config.json"],
)
def test_explicit_config_path_override_wins_without_requiring_absolute(
    platform: str,
    override: str,
) -> None:
    resolved = resolve_ocr_config_path(
        platform=platform,
        environ={
            "MATH_READER_CONFIG_PATH": override,
            "XDG_CONFIG_HOME": "/ignored",
            "APPDATA": r"C:\ignored",
        },
        home="/ignored-home",
    )

    path_type = PureWindowsPath if platform == "win32" else PurePosixPath
    assert resolved == path_type(override)


def test_explicit_config_path_override_wins_on_other_platforms() -> None:
    assert resolve_ocr_config_path(
        platform="freebsd14",
        environ={"MATH_READER_CONFIG_PATH": "portable/config.json"},
        home="/home/reader",
    ) == PurePosixPath("portable/config.json")


@pytest.mark.parametrize("platform", ["linux", "darwin", "win32", "freebsd14"])
@pytest.mark.parametrize("override", ["", " \t"])
def test_present_blank_config_path_override_fails_explicitly(
    platform: str,
    override: str,
) -> None:
    with pytest.raises(
        OcrConfigurationError,
        match="MATH_READER_CONFIG_PATH must be nonblank when present",
    ):
        resolve_ocr_config_path(
            platform=platform,
            environ={
                "MATH_READER_CONFIG_PATH": override,
                "XDG_CONFIG_HOME": "/must-not-be-used",
                "APPDATA": r"C:\must-not-be-used",
            },
            home="/must-not-be-used",
        )


def test_windows_config_path_requires_appdata() -> None:
    with pytest.raises(OcrConfigurationError, match="APPDATA is required"):
        resolve_ocr_config_path(
            platform="win32",
            environ={},
            home=r"C:\Users\Reader",
        )


def test_missing_config_defaults_to_glm_without_writing(tmp_path: Path) -> None:
    path = tmp_path / "missing" / "config.json"
    repository = OcrConfigRepository(path)

    assert repository.read() == DEFAULT_OCR_PREFERENCE
    assert not path.exists()
    assert not path.parent.exists()


@pytest.mark.parametrize(
    "preference",
    [
        GlmOcrPreference(provider="glmocr"),
        MineruOcrPreference(provider="mineru", mineru_executable=None),
        MineruOcrPreference(
            provider="mineru",
            mineru_executable="/opt/mineru/.venv/bin/mineru",
        ),
    ],
)
def test_valid_config_round_trip_preserves_versioned_schema(
    tmp_path: Path,
    preference: GlmOcrPreference | MineruOcrPreference,
) -> None:
    path = tmp_path / "config" / "config.json"
    repository = OcrConfigRepository(path, platform="linux")

    repository.write(preference)

    assert repository.read() == preference
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload == {
        "schema_version": 1,
        "ocr": preference.model_dump(mode="json"),
    }


def test_windows_mineru_path_is_validated_natively_and_preserved_exactly() -> None:
    executable = r"C:\Program Files\MinerU\.venv\Scripts\mineru.exe"

    config = OcrConfigFile.model_validate(
        {
            "schema_version": 1,
            "ocr": {
                "provider": "mineru",
                "mineru_executable": executable,
            },
        },
        context={"platform": "win32"},
    )

    assert config.ocr.mineru_executable == executable
    assert config.model_dump(mode="json")["ocr"]["mineru_executable"] == executable


@pytest.mark.parametrize(
    ("platform", "executable"),
    [
        ("linux", "bin/mineru"),
        ("darwin", "Applications/MinerU/mineru"),
        ("win32", r"C:relative\mineru.exe"),
    ],
)
def test_mineru_rejects_relative_native_executable(
    platform: str,
    executable: str,
) -> None:
    with pytest.raises(ValidationError, match="absolute native path"):
        OcrConfigFile.model_validate(
            {
                "schema_version": 1,
                "ocr": {
                    "provider": "mineru",
                    "mineru_executable": executable,
                },
            },
            context={"platform": platform},
        )


def test_mineru_rejects_blank_executable() -> None:
    with pytest.raises(ValidationError, match="nonblank"):
        MineruOcrPreference(provider="mineru", mineru_executable=" \t")


@pytest.mark.parametrize(
    ("platform", "executable"),
    [
        ("linux", "/opt/mineru/bin/min\x00eru"),
        ("win32", "C:\\MinerU\\min\x00eru.exe"),
    ],
)
def test_mineru_rejects_nul_in_executable_path(
    platform: str,
    executable: str,
) -> None:
    with pytest.raises(ValidationError, match="NUL characters"):
        OcrConfigFile.model_validate(
            {
                "schema_version": 1,
                "ocr": {
                    "provider": "mineru",
                    "mineru_executable": executable,
                },
            },
            context={"platform": platform},
        )


def test_glm_variant_rejects_mineru_only_field() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        OcrConfigFile.model_validate(
            {
                "schema_version": 1,
                "ocr": {
                    "provider": "glmocr",
                    "mineru_executable": None,
                },
            }
        )


@pytest.mark.parametrize(
    ("payload", "expected_issue"),
    [
        (b"{not-json", "Invalid JSON"),
        (
            json.dumps({"schema_version": 1, "ocr": {"provider": "unknown"}}).encode(),
            "Input tag 'unknown'",
        ),
        (
            json.dumps({"schema_version": 2, "ocr": {"provider": "glmocr"}}).encode(),
            "Input should be 1",
        ),
        (
            json.dumps(
                {
                    "schema_version": 1,
                    "ocr": {"provider": "glmocr"},
                    "unexpected": True,
                }
            ).encode(),
            "Extra inputs are not permitted",
        ),
        (
            json.dumps(
                {
                    "schema_version": 1,
                    "ocr": {
                        "provider": "mineru",
                        "mineru_executable": "relative/mineru",
                    },
                }
            ).encode(),
            "absolute native path",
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

    with pytest.raises(OcrConfigurationError) as exc_info:
        OcrConfigRepository(path, platform="linux").read()

    assert str(path) in str(exc_info.value)
    assert expected_issue in json.dumps(exc_info.value.details)


def test_write_uses_same_directory_atomic_replace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "settings" / "config.json"
    repository = OcrConfigRepository(path)
    replace_calls: list[tuple[Path, Path]] = []
    real_replace = os.replace

    def capture_replace(source: str | os.PathLike[str], target: str | os.PathLike[str]):
        replace_calls.append((Path(source), Path(target)))
        real_replace(source, target)

    monkeypatch.setattr(ocr_module.os, "replace", capture_replace)

    repository.write(GlmOcrPreference(provider="glmocr"))

    assert len(replace_calls) == 1
    temporary_path, target_path = replace_calls[0]
    assert temporary_path.parent == path.parent
    assert target_path == path
    assert repository.read() == DEFAULT_OCR_PREFERENCE


def test_failed_atomic_replace_preserves_previous_config_and_cleans_temporary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "settings" / "config.json"
    repository = OcrConfigRepository(path)
    repository.write(GlmOcrPreference(provider="glmocr"))
    previous_payload = path.read_bytes()

    def fail_replace(source: object, target: object) -> None:
        del source, target
        raise OSError("replace failed")

    monkeypatch.setattr(ocr_module.os, "replace", fail_replace)

    with pytest.raises(OcrConfigurationError, match="replace failed"):
        repository.write(MineruOcrPreference(provider="mineru", mineru_executable=None))

    assert path.read_bytes() == previous_payload
    assert list(path.parent.glob(f".{path.name}.*.tmp")) == []


@pytest.mark.skipif(os.name != "posix", reason="POSIX mode contract")
def test_write_applies_restrictive_posix_permissions(tmp_path: Path) -> None:
    parent = tmp_path / "new-settings"
    path = parent / "config.json"

    OcrConfigRepository(path).write(DEFAULT_OCR_PREFERENCE)

    assert stat.S_IMODE(parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_service_compares_full_configured_preference_with_active(
    tmp_path: Path,
) -> None:
    repository = OcrConfigRepository(tmp_path / "config.json")
    active = MineruOcrPreference(
        provider="mineru",
        mineru_executable="/opt/mineru/bin/mineru",
    )
    repository.write(active)
    readiness = MineruRuntimeStatus(
        available=True,
        executable=active.mineru_executable,
        version="2.7.1",
        discovery_source="configured",
        reason=None,
    )
    service = OcrSettingsService(
        repository,
        active=active,
        active_mineru_runtime=readiness,
    )

    changed = service.update(
        MineruOcrPreference(
            provider="mineru",
            mineru_executable="/srv/mineru/bin/mineru",
        )
    )
    restored = service.update(active)

    assert changed.active == active
    assert changed.active_mineru_runtime == readiness
    assert changed.restart_required is True
    assert restored.active == active
    assert restored.configured == active
    assert restored.restart_required is False


def test_runtime_status_is_not_part_of_preference_or_config_file() -> None:
    runtime_payload = {
        "available": True,
        "executable": "/opt/mineru/bin/mineru",
        "version": "2.7.1",
        "discovery_source": "configured",
        "reason": None,
    }

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        OcrConfigFile.model_validate(
            {
                "schema_version": 1,
                "ocr": {
                    "provider": "mineru",
                    "mineru_executable": "/opt/mineru/bin/mineru",
                    "active_mineru_runtime": runtime_payload,
                },
            }
        )


def test_settings_service_rejects_runtime_for_wrong_active_provider(
    tmp_path: Path,
) -> None:
    repository = OcrConfigRepository(tmp_path / "config.json")
    readiness = MineruRuntimeStatus(
        available=False,
        executable=None,
        version=None,
        discovery_source="path",
        reason="MinerU executable was not found on PATH.",
    )

    with pytest.raises(ValueError, match="cannot have MinerU readiness"):
        OcrSettingsService(
            repository,
            active=GlmOcrPreference(provider="glmocr"),
            active_mineru_runtime=readiness,
        )


def test_boot_preference_snapshot_wins_over_later_repository_edits(
    tmp_path: Path,
) -> None:
    repository = OcrConfigRepository(tmp_path / "config.json")
    repository.write(GlmOcrPreference(provider="glmocr"))
    active = MineruOcrPreference(
        provider="mineru",
        mineru_executable="/opt/MinerU Install/bin/mineru",
    )
    payload = serialize_ocr_boot_preference(active)

    assert (
        resolve_boot_ocr_preference(
            platform="linux",
            environ={OCR_BOOT_PREFERENCE_ENV: payload},
        )
        == active
    )

    repository.write(MineruOcrPreference(provider="mineru", mineru_executable=None))

    assert (
        resolve_boot_ocr_preference(
            platform="linux",
            environ={OCR_BOOT_PREFERENCE_ENV: payload},
        )
        == active
    )


def test_worker_initialization_captures_required_snapshot_before_first_task(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.celery_app import celery_app

    path = tmp_path / "config.json"
    repository = OcrConfigRepository(path)
    repository.write(GlmOcrPreference(provider="glmocr"))
    monkeypatch.setenv("MATH_READER_CONFIG_PATH", str(path))
    monkeypatch.setenv(
        OCR_BOOT_PREFERENCE_ENV,
        serialize_ocr_boot_preference(GlmOcrPreference(provider="glmocr")),
    )
    get_process_boot_ocr_preference.cache_clear()
    try:
        celery_app.Worker(pool="solo")
        repository.write(MineruOcrPreference(provider="mineru", mineru_executable=None))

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
        mineru_executable="/opt/mineru/bin/mineru",
    )
    monkeypatch.setenv(
        OCR_BOOT_PREFERENCE_ENV,
        serialize_ocr_boot_preference(preference),
    )
    get_process_boot_ocr_preference.cache_clear()
    calls: list[object] = []

    async def capture(active_preference):
        calls.append(active_preference)
        return MineruRuntimeStatus(
            available=False,
            executable=active_preference.mineru_executable,
            version=None,
            discovery_source="configured",
            reason="MinerU executable could not be started.",
        )

    monkeypatch.setattr(celery_module, "capture_process_mineru_readiness", capture)
    try:
        celery_module.celery_app.Worker(pool="solo")
    finally:
        get_process_boot_ocr_preference.cache_clear()

    assert calls == [preference]


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        pytest.param(None, "required for process startup", id="missing"),
        pytest.param(" ", "must be nonblank", id="blank"),
        pytest.param(
            '{"provider":"unknown"}',
            "invalid OCR preference",
            id="malformed",
        ),
    ],
)
def test_worker_initialization_rejects_missing_or_invalid_boot_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    payload: str | None,
    message: str,
) -> None:
    from app.celery_app import celery_app

    if payload is None:
        monkeypatch.delenv(OCR_BOOT_PREFERENCE_ENV, raising=False)
    else:
        monkeypatch.setenv(OCR_BOOT_PREFERENCE_ENV, payload)
    get_process_boot_ocr_preference.cache_clear()

    with pytest.raises(OcrConfigurationError, match=message):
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
    with pytest.raises(OcrConfigurationError, match=message):
        resolve_boot_ocr_preference(platform="linux", environ=environ)


def test_boot_preference_missing_environment_never_reads_configured_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = OcrConfigRepository(tmp_path / "config.json")
    repository.write(MineruOcrPreference(provider="mineru", mineru_executable=None))
    monkeypatch.setenv("MATH_READER_CONFIG_PATH", str(repository.path))

    with pytest.raises(OcrConfigurationError, match="required for process startup"):
        resolve_boot_ocr_preference(platform="linux", environ={})


def test_cli_provider_and_status_use_shared_repository(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repository = OcrConfigRepository(tmp_path / "config.json")
    preference = MineruOcrPreference(provider="mineru", mineru_executable=None)
    repository.write(preference)

    assert run_cli(argparse.Namespace(command="provider"), repository=repository) == 0
    assert capsys.readouterr().out == "mineru\n"

    assert run_cli(argparse.Namespace(command="status"), repository=repository) == 0
    status_payload = json.loads(capsys.readouterr().out)
    assert status_payload == {
        "config_path": str(repository.path),
        "configured": {
            "provider": "mineru",
            "mineru_executable": None,
        },
    }


def test_cli_reports_present_invalid_config_and_returns_nonzero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "config.json"
    path.write_text("{invalid", encoding="utf-8")
    monkeypatch.setenv("MATH_READER_CONFIG_PATH", str(path))

    assert main(["status"]) == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert str(path) in output.err
