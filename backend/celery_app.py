from celery import Celery

from config import settings

# Task status and results are stored in SQLite by the task itself, so Celery
# needs only a broker, not a result backend.
celery_app = Celery("skin_cancer_detection", broker=settings.CELERY_BROKER_URL)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    task_ignore_result=True,
    # Inference is slow and memory-heavy: take one task at a time and only
    # acknowledge it once it has finished.
    worker_prefetch_multiplier=1,
    task_acks_late=True,
    task_time_limit=300,
    # Fail fast instead of hanging the API request when the broker is down
    broker_connection_timeout=3,
    task_publish_retry_policy={
        "max_retries": 2,
        "interval_start": 0,
        "interval_step": 0.5,
        "interval_max": 1,
    },
    task_always_eager=settings.CELERY_TASK_ALWAYS_EAGER,
    imports=["tasks"],
)
