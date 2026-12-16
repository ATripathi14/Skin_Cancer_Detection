import logging
import os

import database
import db_models
from celery_app import celery_app
from db_models import TaskStatus, utcnow
from model import predict_image

logger = logging.getLogger(__name__)


def _update_task(task_id: str, **fields):
    db = database.SessionLocal()
    try:
        db.query(db_models.PredictionTask).filter(
            db_models.PredictionTask.task_id == task_id
        ).update(fields)
        db.commit()
    finally:
        db.close()


@celery_app.task(name="tasks.predict_image_task")
def predict_image_task(task_id: str, file_path: str):
    """
    Runs inference on an uploaded image, records the outcome on the task's
    database row, and always deletes the image afterwards.
    """
    _update_task(task_id, status=TaskStatus.STARTED)
    try:
        with open(file_path, "rb") as f:
            image_bytes = f.read()
        result = predict_image(image_bytes)
    except Exception as exc:
        logger.exception("Inference failed for task %s", task_id)
        _update_task(
            task_id,
            status=TaskStatus.FAILURE,
            error=f"{type(exc).__name__}: {exc}",
            completed_at=utcnow(),
        )
        raise
    else:
        _update_task(task_id, status=TaskStatus.SUCCESS, result=result, completed_at=utcnow())
        return result
    finally:
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
        except OSError:
            logger.warning("Failed to clean up upload %s", file_path, exc_info=True)
