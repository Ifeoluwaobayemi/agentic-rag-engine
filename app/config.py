from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_env: str = "production"
    openai_api_key: str = "sk-placeholder"
    planner_model: str = "gpt-4o-mini"
    executor_model: str = "gpt-4o-mini"
    verifier_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    database_url: str = "postgresql+asyncpg://postgres:postgres@db:5432/rag_engine"
    redis_url: str = "redis://redis:6379/0"
    cache_ttl_seconds: int = 3600
    max_context_tokens: int = 4000

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
