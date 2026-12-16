from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker
from sqlalchemy.pool import StaticPool

from config import settings

engine_kwargs = {}
if settings.DATABASE_URL.startswith("sqlite"):
    # Allow the SQLite connection to be used from FastAPI's worker threads
    engine_kwargs["connect_args"] = {"check_same_thread": False}
    if settings.DATABASE_URL in ("sqlite://", "sqlite:///:memory:"):
        # Share one in-memory database across sessions (used by the tests)
        engine_kwargs["poolclass"] = StaticPool

engine = create_engine(settings.DATABASE_URL, **engine_kwargs)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


def init_db():
    """Create any missing tables. Called once when the API starts."""
    import db_models  # noqa: F401  (registers the models on Base)
    Base.metadata.create_all(bind=engine)


def get_db():
    """
    FastAPI dependency that provides a database session and closes it after
    the request is finished.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
