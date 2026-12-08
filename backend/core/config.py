"""Application configuration loaded from environment variables and `.env`."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings validated via pydantic-settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Models
    gemini_api_key: str = Field(default="")
    gemini_chat_model: str = Field(default="")
    gemini_embed_model: str = Field(default="")
    embed_dim: int | None = Field(default=None)
    fake_models: bool = Field(default=False)

    # Data stores
    database_url_readonly: str = Field(
        default="postgresql://readonly_agent:change_me@postgres:5432/shop"
    )
    database_url_admin: str = Field(
        default="postgresql://postgres:postgres@postgres:5432/shop"
    )
    redis_url: str = Field(default="redis://redis:6379/0")
    qdrant_url: str = Field(default="http://qdrant:6333")
    qdrant_api_key: str = Field(default="")
    qdrant_collection: str = Field(default="enterprise_docs")

    # Storage
    storage_backend: Literal["local", "s3"] = Field(default="local")
    local_docs_dir: str = Field(default="./data/docs")
    s3_bucket: str = Field(default="")
    aws_region: str = Field(default="")

    # MCP servers
    rag_mcp_url: str = Field(default="http://rag-mcp:8001/mcp")
    sql_mcp_url: str = Field(default="http://sql-mcp:8002/mcp")

    # API
    app_api_key: str = Field(default="")
    allowed_origin: str = Field(default="http://localhost:3000")
    rate_limit_per_min: int = Field(default=20, ge=1)
    max_upload_mb: int = Field(default=10, ge=1)

    # Agent limits
    max_plan_steps: int = Field(default=6, ge=1)
    max_replans: int = Field(default=2, ge=0)
    step_timeout_s: int = Field(default=30, ge=1)
    reflect_with_llm: bool = Field(default=True)
    history_messages: int = Field(default=6, ge=0)
    cache_ttl_s: int = Field(default=600, ge=0)
    enable_planner: bool = Field(default=True)

    # Observability
    langfuse_public_key: str = Field(default="")
    langfuse_secret_key: str = Field(default="")
    langfuse_host: str = Field(default="")

    @field_validator("embed_dim", mode="before")
    @classmethod
    def _empty_str_to_none(cls, value: object) -> object:
        """Treat empty string env vars (e.g. EMBED_DIM=) as unset."""
        if isinstance(value, str) and value.strip() == "":
            return None
        return value

    @model_validator(mode="after")
    def _validate_required_when_live(self) -> Settings:
        """Fail fast when FAKE_MODELS=0 and required live settings are missing."""
        if self.fake_models:
            if self.embed_dim is None:
                self.embed_dim = 768
            return self

        missing: list[str] = []
        if not self.gemini_api_key.strip():
            missing.append("GEMINI_API_KEY")
        if not self.gemini_chat_model.strip():
            missing.append("GEMINI_CHAT_MODEL")
        if not self.gemini_embed_model.strip():
            missing.append("GEMINI_EMBED_MODEL")
        if self.embed_dim is None or self.embed_dim <= 0:
            missing.append("EMBED_DIM (positive integer)")
        if not self.app_api_key.strip():
            missing.append("APP_API_KEY")
        if self.storage_backend == "s3":
            if not self.s3_bucket.strip():
                missing.append("S3_BUCKET")
            if not self.aws_region.strip():
                missing.append("AWS_REGION")

        if missing:
            joined = ", ".join(missing)
            raise ValueError(
                f"Missing required environment variable(s) when FAKE_MODELS=0: {joined}. "
                "Set them in .env or set FAKE_MODELS=1 for offline/test mode."
            )
        return self

    @property
    def resolved_embed_dim(self) -> int:
        """Return the validated embedding dimension as an integer."""
        return self.embed_dim if self.embed_dim is not None else 768


def load_settings() -> Settings:
    """Instantiate and validate a fresh Settings object from the environment."""
    return Settings()


settings = load_settings()
