"""Environment-backed settings shared by the API, workers, and migrations."""

from functools import lru_cache
from pathlib import Path
from typing import Any, Self

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from project_paths import ARTIFACTS_ROOT, WORKSPACE_ROOT


DOCUMENT_PIPELINE_QUEUE_NAME = "math_reader.ocr"
TEX_AUX_COMPILER_IDENTITY_DEFAULT = "texlive-local-runtime-2026.1"


class Settings(BaseSettings):
    """Process configuration loaded from environment and workspace defaults.

    Field names are the environment contract; computed properties adapt shared
    settings for clients that require different URL schemes or filesystem paths.
    """

    app_name: str = "Math Reader API"
    api_v1_prefix: str = "/api/v1"
    database_url: str = Field(
        default="postgresql+asyncpg://postgres:postgres@localhost:5433/math_reader"
    )
    sync_database_url: str | None = None
    sql_echo: bool = False
    log_level: str = "INFO"
    request_timing_enabled: bool = True
    slow_request_threshold_ms: int = Field(default=1000, ge=0)
    db_logging_enabled: bool = True
    observability_log_retention_days: int | None = Field(default=30, ge=1)
    pgvector_dimensions: int = 1024
    embedding_model_name: str = "microsoft/harrier-oss-v1-0.6b"
    embedding_query_prompt_name: str | None = "web_search_query"
    llm_model: str | None = None
    llm_api_key: str | None = None
    llm_provider: str | None = None
    llm_base_url: str | None = None
    llm_timeout_seconds: float = 1200.0
    llm_reasoning_effort: str | None = None
    llm_thinking_enabled: bool = False
    llm_model_kwargs_json: str | None = None
    app_extraction_chunk_max_chars: int = Field(default=30_000, ge=1)
    app_extraction_concurrency: int = Field(default=1, ge=1)
    app_extraction_delay_seconds: float = Field(default=0.0, ge=0.0)
    app_extraction_delay_after_request: float = Field(default=0.0, ge=0.0)
    pdf_upload_max_bytes: int = Field(default=50 * 1024 * 1024, ge=1)
    arxiv_user_agent: str = "MathReader/0.1 (arXiv document import)"
    arxiv_request_interval_seconds: float = Field(default=3.0, ge=0.0)
    arxiv_connect_timeout_seconds: float = Field(default=10.0, gt=0.0)
    arxiv_read_timeout_seconds: float = Field(default=60.0, gt=0.0)
    arxiv_total_timeout_seconds: float = Field(default=180.0, gt=0.0)
    arxiv_max_redirects: int = Field(default=2, ge=0, le=5)
    arxiv_max_retries: int = Field(default=2, ge=0, le=5)
    arxiv_retry_backoff_seconds: float = Field(default=1.0, ge=0.0)
    arxiv_max_retry_after_seconds: float = Field(default=30.0, ge=0.0)
    arxiv_metadata_max_bytes: int = Field(default=2 * 1024 * 1024, ge=1)
    arxiv_source_max_bytes: int = Field(default=25 * 1024 * 1024, ge=1)
    arxiv_source_expanded_inspection_max_bytes: int = Field(
        default=100 * 1024 * 1024,
        ge=1,
    )
    arxiv_artifact_cache_entries: int = Field(default=32, ge=1, le=256)
    arxiv_artifact_cache_max_bytes: int = Field(default=64 * 1024 * 1024, ge=1)
    arxiv_max_in_flight_acquisitions: int = Field(default=4, ge=1, le=32)
    # Independent emergency kill switch for trusted-local AUX execution.
    tex_aux_compilation_enabled: bool = True
    # Immutable deployment identity; operators must change it with TeX Live.
    tex_aux_compiler_identity: str = Field(
        default=TEX_AUX_COMPILER_IDENTITY_DEFAULT,
        min_length=1,
        max_length=128,
    )
    tex_automatic_recovery_enabled: bool = False
    app_extraction_llm_api_key: str | None = None
    app_extraction_llm_model: str | None = None
    app_extraction_llm_provider: str | None = "openai"
    app_extraction_llm_base_url: str | None = None
    app_extraction_llm_reasoning_effort: str | None = None
    extraction_pipeline_config_retention_hours: int = Field(default=24, ge=1)
    app_rag_chunk_max_chars: int = Field(default=4_000, ge=1)
    app_rag_min_chunk_chars: int = Field(default=1_000, ge=0)
    pdf_chat_test_mode: str | None = None
    stub_assistant_message: str = (
        "Agent execution is not implemented yet. This is a scaffold response."
    )
    redis_url: str = "redis://localhost:6380/0"
    celery_broker_url: str | None = None
    ocr_task_soft_time_limit_seconds: int = Field(default=1800, gt=0)
    ocr_task_time_limit_seconds: int = Field(default=2100, gt=0)
    statement_task_soft_time_limit_seconds: int = 18000
    statement_task_time_limit_seconds: int = 18300
    rag_task_soft_time_limit_seconds: int = 1800
    rag_task_time_limit_seconds: int = 2100
    rag_hnsw_ef_search: int = 200
    rag_hnsw_iterative_scan: str | None = "strict_order"
    ocr_enabled: bool = True
    ocr_manage_container: bool = True
    ocr_auto_process_on_upload: bool = True
    ocr_image_name: str = "math-reader-glmocr"
    ocr_container_name: str = "math-reader-glmocr"
    ocr_api_host: str = "127.0.0.1"
    ocr_api_port: int = 8080
    ocr_startup_timeout_seconds: int = 300
    ocr_startup_poll_interval_seconds: float = 2.0
    ocr_enable_layout: bool = True
    ocr_layout_device: str = "cpu"
    ocr_hf_cache_dir: Path = Field(
        default_factory=lambda: Path.home() / ".cache" / "huggingface"
    )
    ocr_vllm_cache_dir: Path = Field(
        default_factory=lambda: Path.home() / ".cache" / "vllm"
    )
    ocr_hf_token: str | None = None
    ocr_docker_gpus: str | None = "all"

    model_config = SettingsConfigDict(
        env_file=str(WORKSPACE_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def alembic_database_url(self) -> str:
        """Synchronous database URL used by Alembic migrations."""

        if self.sync_database_url:
            return self.sync_database_url
        return self.database_url.replace(
            "postgresql+asyncpg://", "postgresql+psycopg://"
        ).replace("sqlite+aiosqlite://", "sqlite://")

    @property
    def langgraph_checkpointer_url(self) -> str:
        """Database URL normalized for LangGraph's checkpoint store."""

        return self.database_url.replace(
            "postgresql+asyncpg://", "postgresql://"
        ).replace("postgresql+psycopg://", "postgresql://")

    @property
    def resolved_celery_broker_url(self) -> str:
        """Celery broker URL, defaulting to Redis when not configured separately."""

        return self.celery_broker_url or self.redis_url

    @property
    def ocr_artifacts_mount_dir(self) -> Path:
        """Host artifact root mounted into the OCR container."""

        return ARTIFACTS_ROOT

    @property
    def ocr_build_script_path(self) -> Path:
        return WORKSPACE_ROOT / "scripts" / "build_glmocr_image.sh"

    @field_validator("observability_log_retention_days", mode="before")
    @classmethod
    def _parse_optional_retention_days(cls, value: Any) -> Any:
        """Allow env files to disable observability log retention explicitly."""

        if isinstance(value, str) and value.strip().lower() in {"", "none", "null"}:
            return None
        return value

    @field_validator("tex_aux_compiler_identity")
    @classmethod
    def _validate_tex_aux_compiler_identity(cls, value: str) -> str:
        identity = value.strip()
        if not identity or identity == "texlive-unpinned":
            raise ValueError("an immutable TeX Live/runtime identity is required")
        return identity

    @model_validator(mode="after")
    def _validate_ocr_task_time_limits(self) -> Self:
        if self.ocr_task_time_limit_seconds <= self.ocr_task_soft_time_limit_seconds:
            raise ValueError(
                "OCR hard task time limit must exceed its soft time limit."
            )
        return self


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings instance."""

    return Settings()
