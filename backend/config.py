from pathlib import Path
from typing import List, Optional

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    """
    Application settings, read from environment variables (case-insensitive)
    or backend/.env. Paths default to absolute locations so the API and the
    Celery worker behave the same regardless of the working directory.

    List values such as ALLOWED_ORIGINS are given as JSON, e.g.
    ALLOWED_ORIGINS='["http://localhost:3000"]'.
    """
    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env", case_sensitive=False, extra="ignore"
    )

    # "production" disables the interactive API docs
    ENV: str = "development"

    # Auth: SECRET_KEY has no default and must be at least 32 characters
    SECRET_KEY: str
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30

    # Storage
    DATABASE_URL: str = f"sqlite:///{(BACKEND_DIR / 'skin_cancer.db').as_posix()}"
    UPLOAD_DIR: Path = BACKEND_DIR / "uploads"
    MAX_UPLOAD_MB: int = 10

    # Celery broker and rate-limit storage live in separate Redis databases
    CELERY_BROKER_URL: str = "redis://localhost:6379/0"
    RATELIMIT_STORAGE_URL: str = "redis://localhost:6379/1"
    # Run inference inline in the API process (local development without Redis/worker)
    CELERY_TASK_ALWAYS_EAGER: bool = False

    # CORS
    ALLOWED_ORIGINS: List[str] = ["http://localhost:3000"]

    # Model
    MODEL_PATH: Path = PROJECT_ROOT / "vit.pt"
    # Optional JSON file holding the class names in the model's output order
    CLASS_LABELS_PATH: Optional[Path] = None

    @field_validator("SECRET_KEY")
    @classmethod
    def secret_key_strength(cls, value: str) -> str:
        if len(value) < 32:
            raise ValueError(
                "SECRET_KEY must be at least 32 characters; generate one with "
                "python -c \"import secrets; print(secrets.token_hex(32))\""
            )
        return value

    @property
    def is_production(self) -> bool:
        return self.ENV.lower() == "production"

    @property
    def max_upload_bytes(self) -> int:
        return self.MAX_UPLOAD_MB * 1024 * 1024


settings = Settings()
