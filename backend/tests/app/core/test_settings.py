from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from app.core.config import (
    EXTERNAL_SOURCE_LEASE_DURATION_SECONDS,
    EXTERNAL_SOURCE_TASK_SETTLEMENT_GRACE_SECONDS,
    PipelineDiagnosticDetail,
    Settings,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[4]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param("ocr_task_soft_time_limit_seconds", 0, id="zero-soft"),
        pytest.param("ocr_task_soft_time_limit_seconds", -1, id="negative-soft"),
        pytest.param("ocr_task_time_limit_seconds", 0, id="zero-hard"),
        pytest.param("ocr_task_time_limit_seconds", -1, id="negative-hard"),
    ],
)
def test_ocr_task_time_limits_must_be_positive(field: str, value: int) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{field: value})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("soft_limit", "hard_limit"),
    [
        pytest.param(10, 10, id="equal"),
        pytest.param(11, 10, id="hard-below-soft"),
    ],
)
def test_ocr_hard_task_limit_must_exceed_soft_limit(
    soft_limit: int,
    hard_limit: int,
) -> None:
    with pytest.raises(
        ValidationError,
        match="OCR hard task time limit must exceed its soft time limit",
    ):
        Settings(
            _env_file=None,
            ocr_task_soft_time_limit_seconds=soft_limit,
            ocr_task_time_limit_seconds=hard_limit,
        )


def test_valid_ocr_task_time_limits_are_preserved() -> None:
    settings = Settings(
        _env_file=None,
        ocr_task_soft_time_limit_seconds=10,
        ocr_task_time_limit_seconds=11,
    )

    assert settings.ocr_task_soft_time_limit_seconds == 10
    assert settings.ocr_task_time_limit_seconds == 11


def test_external_source_hard_task_limit_must_fit_inside_lease_with_grace() -> None:
    maximum_supported_hard_limit = (
        EXTERNAL_SOURCE_LEASE_DURATION_SECONDS
        - EXTERNAL_SOURCE_TASK_SETTLEMENT_GRACE_SECONDS
    )

    settings = Settings(
        _env_file=None,
        external_source_task_soft_time_limit_seconds=maximum_supported_hard_limit - 1,
        external_source_task_time_limit_seconds=maximum_supported_hard_limit,
    )
    assert (
        settings.external_source_task_time_limit_seconds
        + EXTERNAL_SOURCE_TASK_SETTLEMENT_GRACE_SECONDS
        == EXTERNAL_SOURCE_LEASE_DURATION_SECONDS
    )

    with pytest.raises(
        ValidationError,
        match="hard task time limit plus settlement grace must not exceed",
    ):
        Settings(
            _env_file=None,
            external_source_task_soft_time_limit_seconds=maximum_supported_hard_limit,
            external_source_task_time_limit_seconds=maximum_supported_hard_limit + 1,
        )


def test_ocr_cold_start_budget_defaults_to_ten_minutes() -> None:
    settings = Settings(_env_file=None)

    assert settings.ocr_startup_timeout_seconds == 600


@pytest.mark.parametrize("timeout_seconds", (0, -1))
def test_ocr_cold_start_budget_must_be_positive(timeout_seconds: int) -> None:
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            ocr_startup_timeout_seconds=timeout_seconds,
        )


def test_ocr_artifact_mount_uses_private_runtime_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OCR_ARTIFACTS_MOUNT_DIR", raising=False)

    settings = Settings(_env_file=None)

    assert settings.ocr_artifacts_mount_dir == REPOSITORY_ROOT / ".runtime" / "ocr"


def test_ocr_artifact_mount_can_be_configured_from_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mount_dir = tmp_path / "ocr-mount"
    monkeypatch.setenv("OCR_ARTIFACTS_MOUNT_DIR", str(mount_dir))

    settings = Settings(_env_file=None)

    assert settings.ocr_artifacts_mount_dir == mount_dir


def test_wikipedia_zim_uses_standard_local_artifact_by_default() -> None:
    assert Settings(_env_file=None).external_source_wikipedia_zim_path == (
        REPOSITORY_ROOT / ".runtime" / "external_sources" / "wikipedia-mathematics.zim"
    )


def test_wikipedia_zim_path_can_be_configured_from_environment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    archive = tmp_path / "wikipedia-mathematics.zim"
    monkeypatch.setenv("EXTERNAL_SOURCE_WIKIPEDIA_ZIM_PATH", str(archive))

    settings = Settings(_env_file=None)

    assert settings.external_source_wikipedia_zim_path == archive


def test_removed_external_source_environment_names_do_not_configure_settings(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    legacy_path = tmp_path / "legacy"
    for env_name in (
        "REFERENCE_WIKIPEDIA_ZIM_PATH",
        "REFERENCE_CORPORA_DIR",
        "REFERENCE_NLAB_REPOSITORY_URL",
        "REFERENCE_NLAB_BRANCH",
        "REFERENCE_STACKS_REPOSITORY_URL",
        "REFERENCE_STACKS_BRANCH",
        "REFERENCE_SYNC_GIT_TIMEOUT_SECONDS",
        "REFERENCE_CHUNK_SOFT_MIN_CHARS",
        "REFERENCE_CHUNK_SOFT_MAX_CHARS",
    ):
        monkeypatch.setenv(env_name, str(legacy_path))

    settings = Settings(_env_file=None)

    assert settings.external_source_corpora_dir == (
        REPOSITORY_ROOT / ".runtime" / "external_sources"
    )
    assert settings.external_source_wikipedia_zim_path != legacy_path


def test_app_pipeline_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for env_name in (
        "APP_EXTRACTION_CHUNK_MAX_CHARS",
        "APP_EXTRACTION_CONCURRENCY",
        "APP_EXTRACTION_DELAY_SECONDS",
        "APP_EXTRACTION_DELAY_AFTER_REQUEST",
        "PDF_UPLOAD_MAX_BYTES",
        "APP_EXTRACTION_LLM_API_KEY",
        "APP_EXTRACTION_LLM_MODEL",
        "APP_EXTRACTION_LLM_PROVIDER",
        "APP_EXTRACTION_LLM_BASE_URL",
        "APP_EXTRACTION_LLM_REASONING_EFFORT",
        "APP_RAG_CHUNK_MAX_CHARS",
        "APP_RAG_MIN_CHUNK_CHARS",
        "TEX_AUX_COMPILATION_ENABLED",
        "TEX_AUX_TIMEOUT_SECONDS",
    ):
        monkeypatch.delenv(env_name, raising=False)

    settings = Settings(_env_file=None)

    assert settings.app_extraction_chunk_max_chars == 30_000
    assert settings.app_extraction_concurrency == 1
    assert settings.app_extraction_delay_seconds == 0.0
    assert settings.app_extraction_delay_after_request == 0.0
    assert settings.pdf_upload_max_bytes == 50 * 1024 * 1024
    assert settings.app_extraction_llm_api_key is None
    assert settings.app_extraction_llm_model is None
    assert settings.app_extraction_llm_provider == "openai"
    assert settings.app_extraction_llm_base_url is None
    assert settings.app_extraction_llm_reasoning_effort is None
    assert settings.app_rag_chunk_max_chars == 4_000
    assert settings.app_rag_min_chunk_chars == 1_000
    assert settings.tex_aux_compilation_enabled is True
    assert settings.tex_aux_timeout_seconds == 45.0


def test_diagnostic_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for env_name in (
        "LOG_LEVEL",
        "PIPELINE_DIAGNOSTIC_DETAIL",
        "DIAGNOSTIC_EVENT_PERSISTENCE_ENABLED",
        "LLM_USAGE_LOGGING_ENABLED",
        "SLOW_REQUEST_THRESHOLD_MS",
        "DIAGNOSTIC_EVENT_RETENTION_DAYS",
    ):
        monkeypatch.delenv(env_name, raising=False)

    settings = Settings(_env_file=None)

    assert settings.log_level == "INFO"
    assert settings.pipeline_diagnostic_detail is PipelineDiagnosticDetail.STANDARD
    assert settings.diagnostic_event_persistence_enabled is False
    assert settings.llm_usage_logging_enabled is True
    assert settings.slow_request_threshold_ms == 1000
    assert settings.diagnostic_event_retention_days == 30


def test_diagnostic_settings_use_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("PIPELINE_DIAGNOSTIC_DETAIL", "verbose")
    monkeypatch.setenv("DIAGNOSTIC_EVENT_PERSISTENCE_ENABLED", "true")
    monkeypatch.setenv("LLM_USAGE_LOGGING_ENABLED", "false")
    monkeypatch.setenv("SLOW_REQUEST_THRESHOLD_MS", "250")
    monkeypatch.setenv("DIAGNOSTIC_EVENT_RETENTION_DAYS", "14")

    settings = Settings(_env_file=None)

    assert settings.log_level == "DEBUG"
    assert settings.pipeline_diagnostic_detail is PipelineDiagnosticDetail.VERBOSE
    assert settings.diagnostic_event_persistence_enabled is True
    assert settings.llm_usage_logging_enabled is False
    assert settings.slow_request_threshold_ms == 250
    assert settings.diagnostic_event_retention_days == 14


@pytest.mark.parametrize("env_value", ("off", "standard", "verbose"))
def test_pipeline_diagnostic_detail_accepts_exact_env_values(
    monkeypatch: pytest.MonkeyPatch,
    env_value: str,
) -> None:
    monkeypatch.setenv("PIPELINE_DIAGNOSTIC_DETAIL", env_value)

    settings = Settings(_env_file=None)

    assert settings.pipeline_diagnostic_detail is PipelineDiagnosticDetail(env_value)


@pytest.mark.parametrize(
    "env_value",
    ("", " ", "sometimes", "STANDARD", " verbose "),
)
def test_pipeline_diagnostic_detail_rejects_blank_or_unknown_values(
    monkeypatch: pytest.MonkeyPatch,
    env_value: str,
) -> None:
    monkeypatch.setenv("PIPELINE_DIAGNOSTIC_DETAIL", env_value)

    with pytest.raises(ValidationError, match="pipeline_diagnostic_detail"):
        Settings(_env_file=None)


@pytest.mark.parametrize(
    ("env_value", "expected"),
    [("true", True), ("1", True), ("false", False), ("0", False)],
)
def test_llm_usage_logging_enabled_parses_boolean_env_values(
    monkeypatch: pytest.MonkeyPatch,
    env_value: str,
    expected: bool,
) -> None:
    monkeypatch.setenv("LLM_USAGE_LOGGING_ENABLED", env_value)

    assert Settings(_env_file=None).llm_usage_logging_enabled is expected


def test_removed_observability_fields_and_env_names_do_not_participate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    removed_names = (
        "_".join(("request", "timing", "enabled")),
        "_".join(("db", "logging", "enabled")),
        "_".join(("statement", "matcher", "diagnostics", "enabled")),
        "_".join(("embedding", "verbose", "diagnostics")),
        "_".join(("observability", "level")),
    )
    for field_name in removed_names:
        monkeypatch.setenv(field_name.upper(), "false")

    settings = Settings(_env_file=None, **dict.fromkeys(removed_names, True))

    assert not (set(removed_names) & set(Settings.model_fields))
    assert settings.pipeline_diagnostic_detail is PipelineDiagnosticDetail.STANDARD
    assert settings.llm_usage_logging_enabled is True


def test_embedding_execution_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for env_name in (
        "EMBEDDING_DEVICE",
        "EMBEDDING_BACKEND",
        "EMBEDDING_BATCH_SIZE",
    ):
        monkeypatch.delenv(env_name, raising=False)

    settings = Settings(_env_file=None)

    assert settings.embedding_device == "cpu"
    assert settings.embedding_backend == "torch"
    assert settings.embedding_batch_size == 32


def test_embedding_execution_settings_use_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_DEVICE", "cuda")
    monkeypatch.setenv("EMBEDDING_BACKEND", "onnx")
    monkeypatch.setenv("EMBEDDING_BATCH_SIZE", "16")

    settings = Settings(_env_file=None)

    assert settings.embedding_device == "cuda"
    assert settings.embedding_backend == "onnx"
    assert settings.embedding_batch_size == 16


@pytest.mark.parametrize("batch_size", [0, -1])
def test_embedding_batch_size_must_be_positive(batch_size: int) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, embedding_batch_size=batch_size)


@pytest.mark.parametrize("env_value", ["", "none", "null", "None", "NULL"])
def test_diagnostic_event_retention_can_be_disabled_from_env(
    monkeypatch: pytest.MonkeyPatch,
    env_value: str,
) -> None:
    monkeypatch.setenv("DIAGNOSTIC_EVENT_RETENTION_DAYS", env_value)

    settings = Settings(_env_file=None)

    assert settings.diagnostic_event_retention_days is None


def test_app_pipeline_settings_use_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_EXTRACTION_CHUNK_MAX_CHARS", "12000")
    monkeypatch.setenv("APP_EXTRACTION_CONCURRENCY", "2")
    monkeypatch.setenv("APP_EXTRACTION_DELAY_SECONDS", "1.5")
    monkeypatch.setenv("APP_EXTRACTION_DELAY_AFTER_REQUEST", "0.25")
    monkeypatch.setenv("PDF_UPLOAD_MAX_BYTES", "2048")
    monkeypatch.setenv("APP_EXTRACTION_LLM_API_KEY", "env-key")
    monkeypatch.setenv("APP_EXTRACTION_LLM_MODEL", "env-model")
    monkeypatch.setenv("APP_EXTRACTION_LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("APP_EXTRACTION_LLM_BASE_URL", "https://env.test/v1")
    monkeypatch.setenv("APP_EXTRACTION_LLM_REASONING_EFFORT", "medium")
    monkeypatch.setenv("APP_RAG_CHUNK_MAX_CHARS", "5000")
    monkeypatch.setenv("APP_RAG_MIN_CHUNK_CHARS", "1250")
    monkeypatch.setenv("TEX_AUX_COMPILATION_ENABLED", "false")
    monkeypatch.setenv("TEX_AUX_TIMEOUT_SECONDS", "12.5")

    settings = Settings(_env_file=None)

    assert settings.app_extraction_chunk_max_chars == 12_000
    assert settings.app_extraction_concurrency == 2
    assert settings.app_extraction_delay_seconds == 1.5
    assert settings.app_extraction_delay_after_request == 0.25
    assert settings.pdf_upload_max_bytes == 2048
    assert settings.app_extraction_llm_api_key == "env-key"
    assert settings.app_extraction_llm_model == "env-model"
    assert settings.app_extraction_llm_provider == "openrouter"
    assert settings.app_extraction_llm_base_url == "https://env.test/v1"
    assert settings.app_extraction_llm_reasoning_effort == "medium"
    assert settings.app_rag_chunk_max_chars == 5_000
    assert settings.app_rag_min_chunk_chars == 1_250
    assert settings.tex_aux_compilation_enabled is False
    assert settings.tex_aux_timeout_seconds == 12.5
