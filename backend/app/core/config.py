from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from project_paths import WORKSPACE_ROOT


class Settings(BaseSettings):
    app_name: str = "ArXiv PDF Chat API"
    api_v1_prefix: str = "/api/v1"
    langgraph_assistant_id: str = "pdf_chat"
    database_url: str = Field(
        default="postgresql+asyncpg://postgres:postgres@localhost:5432/arxiv_metadata"
    )
    sync_database_url: str | None = None
    sql_echo: bool = False
    pgvector_dimensions: int = 1536
    llm_model: str | None = None
    llm_api_key: str | None = None
    llm_base_url: str = "https://api.z.ai/api/coding/paas/v4"
    llm_timeout_seconds: float = 1200.0
    pdf_chat_test_mode: str | None = None
    stub_assistant_message: str = (
        "Agent execution is not implemented yet. This is a scaffold response."
    )

    model_config = SettingsConfigDict(
        env_file=str(WORKSPACE_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def alembic_database_url(self) -> str:
        if self.sync_database_url:
            return self.sync_database_url
        return (
            self.database_url.replace("postgresql+asyncpg://", "postgresql+psycopg://")
            .replace("sqlite+aiosqlite://", "sqlite://")
        )

    @property
    def langgraph_checkpointer_url(self) -> str:
        return (
            self.database_url.replace("postgresql+asyncpg://", "postgresql://")
            .replace("postgresql+psycopg://", "postgresql://")
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
