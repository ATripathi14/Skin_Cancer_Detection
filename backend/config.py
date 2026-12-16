from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application settings, read from environment variables (case-insensitive)
    or a .env file. SECRET_KEY has no default and must be provided.
    List values such as ALLOWED_ORIGINS are given as JSON, e.g.
    ALLOWED_ORIGINS='["http://localhost:3000"]'.
    """
    model_config = SettingsConfigDict(env_file=".env", case_sensitive=False)

    SECRET_KEY: str
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    REDIS_URL: str = "redis://localhost:6379/1"
    DATABASE_URL: str = "sqlite:///./skin_cancer.db"
    ALLOWED_ORIGINS: List[str] = ["http://localhost"]


# Instantiate a global settings object for import elsewhere
settings = Settings()
