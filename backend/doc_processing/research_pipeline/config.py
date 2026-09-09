"""Offline LLM settings, independent of application validation."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from .workspace import DEFAULT_DATA_ROOT


class ResearchLlmSettings(BaseSettings):
    """Explicit arguments override environment, repository .env, then defaults."""

    llm_retries_after_initial: int = Field(default=2, ge=0, le=10)

    model_config = SettingsConfigDict(
        env_file=str(DEFAULT_DATA_ROOT.parent / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )
