from datetime import datetime, timezone

from sqlalchemy import JSON, Column, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import relationship

from database import Base


def utcnow():
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True, nullable=False)
    hashed_password = Column(String, nullable=False)

    prediction_tasks = relationship("PredictionTask", back_populates="owner", cascade="all, delete-orphan")


class TaskStatus:
    PENDING = "PENDING"
    STARTED = "STARTED"
    SUCCESS = "SUCCESS"
    FAILURE = "FAILURE"


class PredictionTask(Base):
    """
    One uploaded image and its inference outcome. The worker writes status,
    result and error here, so results outlive the Celery broker.
    """
    __tablename__ = "prediction_tasks"

    task_id = Column(String, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    status = Column(String, nullable=False, default=TaskStatus.PENDING)
    result = Column(JSON, nullable=True)
    # Internal error detail for debugging; never returned to clients
    error = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    completed_at = Column(DateTime(timezone=True), nullable=True)

    owner = relationship("User", back_populates="prediction_tasks")
