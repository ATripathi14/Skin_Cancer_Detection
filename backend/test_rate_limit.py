"""
API tests that run without Redis or the model weights.

Run from the backend directory:
    python -m pytest test_rate_limit.py -v
"""
import os
import sys

# Use in-memory rate-limit storage instead of Redis; must be set before importing main.
os.environ["REDIS_URL"] = "memory://"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import main
import db_models
from database import get_db

# Isolated in-memory database so tests never touch skin_cancer.db
test_engine = create_engine(
    "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)


def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


main.app.dependency_overrides[get_db] = override_get_db
client = TestClient(main.app)


@pytest.fixture(autouse=True)
def fresh_state():
    db_models.Base.metadata.drop_all(bind=test_engine)
    db_models.Base.metadata.create_all(bind=test_engine)
    main.limiter.reset()
    yield


def register_and_login(username="alice", password="s3cret-pass"):
    r = client.post("/register", json={"username": username, "password": password})
    assert r.status_code == 201, r.text
    r = client.post("/login", data={"username": username, "password": password})
    assert r.status_code == 200, r.text
    return r.json()["access_token"]


def test_register_and_login():
    token = register_and_login()
    assert token

    # Wrong password is rejected
    r = client.post("/login", data={"username": "alice", "password": "wrong"})
    assert r.status_code == 401

    # Duplicate username is rejected
    r = client.post("/register", json={"username": "alice", "password": "x"})
    assert r.status_code == 400


def test_global_rate_limit():
    # Global limit is 60 requests per minute per client
    for i in range(60):
        r = client.get("/")
        assert r.status_code == 200, f"Expected 200, got {r.status_code} at request {i + 1}"
    r = client.get("/")
    assert r.status_code == 429


def test_predict_requires_auth():
    r = client.post("/predict", files={"file": ("a.jpg", b"\xff\xd8\xff", "image/jpeg")})
    assert r.status_code == 401


def test_predict_rate_limit(monkeypatch):
    # Stand in for the Celery task: no broker needed, and clean up the saved upload.
    class FakeTask:
        @staticmethod
        def delay(task_id, file_path):
            os.remove(file_path)

    monkeypatch.setattr(main, "predict_image_task", FakeTask)
    headers = {"Authorization": f"Bearer {register_and_login()}"}
    files = {"file": ("a.jpg", b"\xff\xd8\xff", "image/jpeg")}

    for i in range(5):
        r = client.post("/predict", files=files, headers=headers)
        assert r.status_code == 202, f"Expected 202, got {r.status_code} at request {i + 1}: {r.text}"
    r = client.post("/predict", files=files, headers=headers)
    assert r.status_code == 429


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
