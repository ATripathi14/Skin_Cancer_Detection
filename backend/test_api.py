"""
API tests. They need neither Redis nor a Celery worker: rate limits are kept
in memory, the database is in-memory SQLite, and tasks run eagerly. Only
test_real_model_prediction needs vit.pt, and it is skipped without it.

Run from the backend directory:
    python -m pytest test_api.py -v
"""
import io
import os
import sys
import tempfile
from pathlib import Path

# Configure the app for testing; must happen before the app modules are imported.
UPLOAD_DIR = tempfile.mkdtemp(prefix="skin-cancer-test-uploads-")
os.environ.update({
    "SECRET_KEY": "test-secret-key-that-is-long-enough-0123456789",
    "DATABASE_URL": "sqlite://",
    "RATELIMIT_STORAGE_URL": "memory://",
    "CELERY_BROKER_URL": "memory://",
    "CELERY_TASK_ALWAYS_EAGER": "true",
    "UPLOAD_DIR": UPLOAD_DIR,
})
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import db_models
import main
import tasks
from config import settings
from database import Base, SessionLocal, engine

client = TestClient(main.app)

FAKE_RESULT = {"class_id": 4, "class_name": "Melanoma (mel)", "confidence": 0.9}


def make_png(size=(32, 32)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (200, 120, 90)).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    Path(UPLOAD_DIR).mkdir(parents=True, exist_ok=True)
    main.limiter.reset()
    # Never load the real model unless a test asks for it
    monkeypatch.setattr(tasks, "predict_image", lambda image_bytes: FAKE_RESULT)
    yield


def register_and_login(username="alice", password="s3cret-pass"):
    r = client.post("/register", json={"username": username, "password": password})
    assert r.status_code == 201, r.text
    r = client.post("/login", data={"username": username, "password": password})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def upload(headers, content=None, filename="lesion.png", content_type="image/png"):
    content = make_png() if content is None else content
    return client.post("/predict", files={"file": (filename, content, content_type)}, headers=headers)


# ---------- Auth ----------

def test_register_and_login():
    register_and_login()

    r = client.post("/login", data={"username": "alice", "password": "wrong-password"})
    assert r.status_code == 401

    r = client.post("/register", json={"username": "alice", "password": "another-pass"})
    assert r.status_code == 400


@pytest.mark.parametrize("payload", [
    {"username": "alice", "password": "short"},
    {"username": "al", "password": "long-enough-pass"},
    {"username": "bad name!", "password": "long-enough-pass"},
])
def test_register_validation(payload):
    assert client.post("/register", json=payload).status_code == 422


# ---------- Rate limits ----------

def test_global_rate_limit():
    for i in range(60):
        r = client.get("/")
        assert r.status_code == 200, f"Expected 200, got {r.status_code} at request {i + 1}"
    assert client.get("/").status_code == 429


def test_login_rate_limit():
    for _ in range(10):
        r = client.post("/login", data={"username": "nobody", "password": "wrong-password"})
        assert r.status_code == 401
    r = client.post("/login", data={"username": "nobody", "password": "wrong-password"})
    assert r.status_code == 429


def test_predict_rate_limit():
    headers = register_and_login()
    for i in range(5):
        r = upload(headers)
        assert r.status_code == 202, f"Expected 202, got {r.status_code} at request {i + 1}: {r.text}"
    assert upload(headers).status_code == 429


# ---------- Prediction flow ----------

def test_predict_requires_auth():
    assert upload(headers={}).status_code == 401


def test_predict_success_flow():
    headers = register_and_login()
    r = upload(headers)
    assert r.status_code == 202, r.text
    task_id = r.json()["task_id"]

    r = client.get(f"/api/v1/tasks/{task_id}", headers=headers)
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "SUCCESS"
    assert body["result"] == FAKE_RESULT
    assert body["completed_at"].endswith("Z")  # UTC
    # The worker deletes the upload after inference
    assert os.listdir(UPLOAD_DIR) == []


def test_predict_failure_is_recorded(monkeypatch):
    def broken_model(image_bytes):
        raise RuntimeError("model exploded")

    monkeypatch.setattr(tasks, "predict_image", broken_model)
    headers = register_and_login()
    task_id = upload(headers).json()["task_id"]

    body = client.get(f"/api/v1/tasks/{task_id}", headers=headers).json()
    assert body["status"] == "FAILURE"
    assert body["result"] is None
    # Internal error detail stays server-side
    assert "exploded" not in body["error"]
    assert os.listdir(UPLOAD_DIR) == []


def test_predict_rejects_non_image():
    headers = register_and_login()
    r = upload(headers, content=b"not an image", filename="notes.txt", content_type="text/plain")
    assert r.status_code == 400


def test_predict_rejects_image_disguised_by_content_type():
    headers = register_and_login()
    r = upload(headers, content=b"<?php echo 1; ?>", filename="x.jpg", content_type="image/jpeg")
    assert r.status_code == 400


def test_predict_rejects_oversized_upload(monkeypatch):
    monkeypatch.setattr(settings, "MAX_UPLOAD_MB", 0)
    headers = register_and_login()
    assert upload(headers).status_code == 413


def test_queue_unavailable_cleans_up(monkeypatch):
    class DownQueue:
        @staticmethod
        def apply_async(args, task_id):
            raise ConnectionError("broker unreachable")

    monkeypatch.setattr(main, "predict_image_task", DownQueue)
    headers = register_and_login()

    assert upload(headers).status_code == 503
    assert os.listdir(UPLOAD_DIR) == []
    db = SessionLocal()
    try:
        assert db.query(db_models.PredictionTask).count() == 0
    finally:
        db.close()


def test_task_visible_only_to_owner():
    alice = register_and_login("alice")
    bob = register_and_login("bob")
    task_id = upload(alice).json()["task_id"]

    assert client.get(f"/api/v1/tasks/{task_id}", headers=bob).status_code == 404
    assert client.get("/api/v1/tasks/does-not-exist", headers=alice).status_code == 404


# ---------- Real model ----------

@pytest.mark.skipif(not settings.MODEL_PATH.exists(), reason="vit.pt not present")
def test_real_model_prediction():
    import model

    result = model.predict_image(make_png((300, 200)))
    assert len(result["top_predictions"]) == 3
    assert abs(sum(result["all_probabilities"].values()) - 1) < 1e-3
    assert result["class_name"] == result["top_predictions"][0]["class_name"]
    assert result["labels_verified"] is False


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
