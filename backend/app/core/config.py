"""Environment-backed settings shared by the API, workers, and migrations."""

from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DOCUMENT_PIPELINE_QUEUE_NAME = "math_reader.ocr"
EXTERNAL_SOURCE_QUEUE_NAME = "math_reader.external_sources"
EXTERNAL_SOURCE_LEASE_DURATION_SECONDS = 120
EXTERNAL_SOURCE_HEARTBEAT_INTERVAL_SECONDS = 20
EXTERNAL_SOURCE_TASK_SETTLEMENT_GRACE_SECONDS = 10
EmbeddingBackend = Literal["torch", "onnx", "openvino"]
EmbeddingDevice = Literal["cpu", "cuda"]
_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


class PipelineDiagnosticDetail(StrEnum):
    """Optional detail collected for document-pipeline diagnostics."""

    OFF = "off"
    STANDARD = "standard"
    VERBOSE = "verbose"


class CeleryWorkerRole(StrEnum):
    """Explicit lifecycle role for a Celery worker process."""

    DOCUMENT = "document"
    EXTERNAL_SOURCE = "external_source"


class Settings(BaseSettings):
    """Process configuration loaded from environment and workspace defaults.

    Field names are the environment contract; computed properties adapt shared
    settings for clients that require different URL schemes or filesystem paths.
    """

    app_name: str = "Math Reader API"
    api_v1_prefix: str = "/api/v1"
    frontend_port: int = Field(default=3000, ge=1, le=65535)
    database_url: str = Field(
        default="postgresql+asyncpg://postgres:postgres@localhost:5433/math_reader"
    )
    sync_database_url: str | None = None
    sql_echo: bool = False
    log_level: str = "INFO"
    pipeline_diagnostic_detail: PipelineDiagnosticDetail = (
        PipelineDiagnosticDetail.STANDARD
    )
    slow_request_threshold_ms: int = Field(default=1000, ge=0)
    pgvector_dimensions: int = 1024
    embedding_model_name: str = "microsoft/harrier-oss-v1-0.6b"
    embedding_query_prompt_name: str | None = "web_search_query"
    embedding_device: EmbeddingDevice = "cpu"
    embedding_backend: EmbeddingBackend = "torch"
    embedding_batch_size: int = Field(default=32, ge=1)
    llm_model: str | None = None
    llm_api_key: str | None = None
    llm_secret_encryption_key: SecretStr | None = None
    llm_provider: str | None = None
    llm_base_url: str | None = None
    llm_timeout_seconds: float = 1200.0
    llm_retries_after_initial: int = Field(default=2, ge=0, le=10)
    llm_reasoning_effort: str | None = None
    llm_thinking_enabled: bool = False
    app_extraction_chunk_max_chars: int = Field(default=30_000, ge=1)
    app_extraction_concurrency: int = Field(default=1, ge=1)
    app_extraction_delay_seconds: float = Field(default=0.0, ge=0.0)
    app_extraction_success_cooldown_seconds: float = Field(default=0.0, ge=0.0)
    pdf_upload_max_bytes: int = Field(default=50 * 1024 * 1024, ge=1)
    arxiv_user_agent: str = "MathReader/0.1 (arXiv document import)"
    arxiv_connect_timeout_seconds: float = Field(default=10.0, gt=0.0)
    arxiv_read_timeout_seconds: float = Field(default=60.0, gt=0.0)
    arxiv_metadata_max_bytes: int = Field(default=2 * 1024 * 1024, ge=1)
    arxiv_source_max_bytes: int = Field(default=25 * 1024 * 1024, ge=1)
    arxiv_source_expanded_inspection_max_bytes: int = Field(
        default=100 * 1024 * 1024,
        ge=1,
    )
    # A local, bounded snapshot replaces Kiwix acquisition when configured.
    external_source_wikipedia_sample_path: Path | None = None
    external_source_wikipedia_zim_path: Path | None = Field(
        default_factory=lambda: (
            _REPOSITORY_ROOT
            / ".runtime"
            / "external_sources"
            / "wikipedia-mathematics.zim"
        )
    )
    external_source_wikipedia_index_url: str = (
        "https://download.kiwix.org/zim/wikipedia/"
    )
    # Independent emergency kill switch for trusted-local AUX execution.
    tex_aux_compilation_enabled: bool = True
    tex_aux_timeout_seconds: float = Field(default=45.0, gt=0.0)
    # Development executes optional document tools directly. Installed production
    # selects ``agent`` explicitly so an absent bridge never falls back to binaries
    # that happen to exist in the application container.
    host_tool_execution_mode: Literal["direct", "agent"] = "direct"
    host_tool_base_url: str | None = None
    host_tool_token: SecretStr | None = None
    host_tool_spool_root: Path = Field(
        default_factory=lambda: _REPOSITORY_ROOT / ".runtime" / "host-tool-jobs"
    )
    app_extraction_llm_api_key: str | None = None
    app_extraction_llm_model: str | None = None
    app_extraction_llm_provider: str | None = "openai"
    app_extraction_llm_base_url: str | None = None
    app_extraction_llm_reasoning_effort: str | None = None
    processing_checkpoint_retention_hours: int = Field(default=24, ge=1)
    # Live conversations retain their complete checkpoint threads. Only orphan
    # thread deletion is bounded by this startup maintenance batch size.
    langgraph_checkpoint_cleanup_batch_size: int = Field(
        default=100,
        ge=1,
        le=1_000,
    )
    arxiv_read_snapshot_retention_days: int = Field(default=30, ge=1)
    arxiv_read_snapshot_cleanup_batch_size: int = Field(default=100, ge=1, le=1_000)
    app_rag_chunk_max_chars: int = Field(default=4_000, ge=1)
    app_rag_min_chunk_chars: int = Field(default=1_000, ge=0)
    external_source_corpora_dir: Path = Field(
        default_factory=lambda: _REPOSITORY_ROOT / ".runtime" / "external_sources"
    )
    external_source_nlab_repository_url: str = (
        "https://github.com/ncatlab/nlab-content.git"
    )
    external_source_nlab_branch: str = "master"
    external_source_stacks_repository_url: str = (
        "https://github.com/stacks/stacks-project.git"
    )
    external_source_stacks_branch: str = "master"
    external_source_sync_git_timeout_seconds: float = Field(default=300.0, gt=0.0)
    external_source_task_soft_time_limit_seconds: int = Field(default=21_600, gt=0)
    external_source_task_time_limit_seconds: int = Field(default=21_900, gt=0)
    external_source_chunk_soft_min_chars: int = Field(default=1_000, ge=0)
    external_source_chunk_soft_max_chars: int = Field(default=4_000, ge=1)
    external_source_embedding_group_max_documents: int = Field(default=32, ge=1)
    external_source_embedding_group_max_input_chars: int = Field(
        default=1_000_000, ge=1
    )
    external_source_embedding_group_max_missing_chunks: int = Field(default=256, ge=1)
    external_source_embedding_group_max_vector_bytes: int = Field(
        default=128 * 1024 * 1024, ge=1
    )
    redis_url: str = "redis://localhost:6380/0"
    celery_broker_url: str | None = None
    celery_worker_role: CeleryWorkerRole | None = None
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
    ocr_startup_timeout_seconds: int = Field(default=600, gt=0)
    ocr_startup_poll_interval_seconds: float = 2.0
    ocr_enable_layout: bool = True
    ocr_layout_device: str = "cpu"
    ocr_hf_cache_dir: Path = Field(
        default_factory=lambda: Path.home() / ".cache" / "huggingface"
    )
    ocr_vllm_cache_dir: Path = Field(
        default_factory=lambda: Path.home() / ".cache" / "vllm"
    )
    ocr_artifacts_mount_dir: Path = Field(
        default_factory=lambda: _REPOSITORY_ROOT / ".runtime" / "ocr"
    )
    ocr_hf_token: str | None = None
    ocr_docker_gpus: str | None = "all"

    model_config = SettingsConfigDict(
        env_file=str(_REPOSITORY_ROOT / ".env"),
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
        )

    @property
    def frontend_origins(self) -> tuple[str, str]:
        """Exact trusted-local browser origins for the configured frontend."""

        return (
            f"http://localhost:{self.frontend_port}",
            f"http://127.0.0.1:{self.frontend_port}",
        )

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
    def ocr_build_script_path(self) -> Path:
        return _REPOSITORY_ROOT / "scripts" / "build_glmocr_image.sh"

    @model_validator(mode="after")
    def _validate_ocr_task_time_limits(self) -> Self:
        if self.ocr_task_time_limit_seconds <= self.ocr_task_soft_time_limit_seconds:
            raise ValueError(
                "OCR hard task time limit must exceed its soft time limit."
            )
        if (
            self.external_source_chunk_soft_min_chars
            > self.external_source_chunk_soft_max_chars
        ):
            raise ValueError(
                "External-source chunk soft minimum must not exceed its soft maximum."
            )
        if (
            self.external_source_task_time_limit_seconds
            <= self.external_source_task_soft_time_limit_seconds
        ):
            raise ValueError(
                "External-source hard task time limit must exceed its soft time limit."
            )
        if (
            self.external_source_task_time_limit_seconds
            - self.external_source_task_soft_time_limit_seconds
            < EXTERNAL_SOURCE_TASK_SETTLEMENT_GRACE_SECONDS
        ):
            raise ValueError(
                "External-source hard task limit must leave at least ten seconds "
                "after the soft limit for settlement. Execution leases are renewed "
                "independently of the task time limit."
            )
        return self


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings instance."""

    return Settings()
