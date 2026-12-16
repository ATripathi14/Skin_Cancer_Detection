# Skin Cancer Detection API

A FastAPI backend that classifies skin lesion images with a fine-tuned **Vision Transformer** (`vit_base_patch16_224` from `timm`). Inference runs in a **Celery** worker so the API stays responsive. Users authenticate with **JWT** tokens, requests are **rate-limited** through Redis, and tasks and results are stored in **SQLite**.

> **Medical disclaimer:** this is a research prototype, not a medical device. Its output must not be used for diagnosis. See [Model status](#model-status) for known limitations.

---

## Architecture

```text
 client ──► FastAPI (main.py) ──► Redis (broker) ──► Celery worker (tasks.py)
              │   ▲                                        │
              │   └──── polls task status ◄── SQLite ◄─────┘ writes status + result
              └──► Redis (rate-limit counters)
```

1. `POST /register` and `POST /login` create an account and return a JWT access token.
2. `POST /predict` validates the uploaded image, saves it, records the task in SQLite and queues it. It returns `202 Accepted` with a `task_id`.
3. The Celery worker runs the model, writes the status and result to the task's row, and deletes the image.
4. `GET /api/v1/tasks/{task_id}` returns the status and result. Only the user who created the task can see it.

Results are kept in SQLite, so they remain available after the broker restarts.

---

## Project structure

```text
Skin Cancer Detection/
├── backend/
│   ├── main.py            # FastAPI app: routes, validation, CORS, rate limits
│   ├── config.py          # All settings, read from environment variables / backend/.env
│   ├── auth.py            # Password hashing and JWT handling
│   ├── database.py        # SQLAlchemy engine and sessions
│   ├── db_models.py       # User and PredictionTask tables
│   ├── celery_app.py      # Celery configuration
│   ├── tasks.py           # Inference task run by the worker
│   ├── model.py           # Model loading, preprocessing and prediction
│   ├── test_api.py        # Test suite (no Redis or worker needed)
│   ├── pytest.ini
│   ├── requirements.txt
│   └── .env.example       # Template for backend/.env
├── scripts/
│   ├── verify_model.py        # Load the checkpoint strictly and run a dummy forward pass
│   ├── inspect_checkpoint.py  # Print the classification-head shapes in the checkpoint
│   └── inspect_database.py    # Print the database tables and row counts (read-only)
└── vit.pt                 # Model weights (~343 MB, not in git)
```

---

## Setup

### Prerequisites

* **Python 3.10 or 3.11** (tested on 3.10)
* **Model weights:** place `vit.pt` in the project root, or set `MODEL_PATH`.
* **Redis**, for running the full API and worker. Redis has no official Windows build; use WSL (`sudo apt install redis-server`), Docker (`docker run -p 6379:6379 redis`) or [Memurai](https://www.memurai.com/). You can skip Redis during development; see [Development mode without Redis](#development-mode-without-redis).

### Install

From the project root:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
```

(On macOS or Linux: `source venv/bin/activate`.)

### Configure

Copy the template and set a secret key:

```powershell
Copy-Item backend\.env.example backend\.env
python -c "import secrets; print(secrets.token_hex(32))"
```

Paste the generated value after `SECRET_KEY=` in `backend\.env`. The API refuses to start without a key of at least 32 characters.

| Variable | Default | Purpose |
| --- | --- | --- |
| `SECRET_KEY` | *(required)* | Signs JWT tokens |
| `ENV` | `development` | `production` disables `/docs`, `/redoc` and `/openapi.json` |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | `30` | Token lifetime |
| `ALLOWED_ORIGINS` | `["http://localhost:3000"]` | Browser origins allowed by CORS (JSON list) |
| `CELERY_BROKER_URL` | `redis://localhost:6379/0` | Celery broker |
| `RATELIMIT_STORAGE_URL` | `redis://localhost:6379/1` | Rate-limit counters (`memory://` for a single process) |
| `CELERY_TASK_ALWAYS_EAGER` | `false` | Run inference inside the API process (development only) |
| `DATABASE_URL` | `backend/skin_cancer.db` | SQLAlchemy database URL |
| `MODEL_PATH` | `vit.pt` in the project root | Model checkpoint |
| `CLASS_LABELS_PATH` | *(unset)* | JSON list of class names in output order |
| `UPLOAD_DIR` | `backend/uploads` | Where images wait for the worker |
| `MAX_UPLOAD_MB` | `10` | Upload size limit |

Paths default to absolute locations, so the API and worker behave the same from any working directory. Environment variables override `backend/.env`.

---

## Running

Start Redis, then run the API and the worker in two terminals, both from `backend/`.

**API:**

```powershell
cd backend
..\venv\Scripts\python.exe -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

**Worker:**

```powershell
cd backend
..\venv\Scripts\celery.exe -A celery_app worker --loglevel=info --pool=solo
```

`--pool=solo` is required on Windows, where Celery's default process pool is unsupported. On Linux or macOS, drop it (or use `--concurrency=1`, since each worker process loads its own ~350 MB copy of the model).

Interactive docs: http://127.0.0.1:8000/docs

### Development mode without Redis

Add these lines to `backend\.env` to run everything in the API process, with no Redis and no worker:

```ini
CELERY_TASK_ALWAYS_EAGER=true
RATELIMIT_STORAGE_URL=memory://
```

Each `/predict` call then runs the model before responding, so this mode is for local development only.

---

## API

| Method | Path | Auth | Rate limit | Description |
| --- | --- | --- | --- | --- |
| `GET` | `/` | – | 60/min | Status message |
| `POST` | `/register` | – | 5/min | Create an account (JSON body) |
| `POST` | `/login` | – | 10/min | Get an access token (form fields) |
| `POST` | `/predict` | Bearer | 5/min | Queue an image for inference |
| `GET` | `/api/v1/tasks/{task_id}` | Bearer | 60/min | Task status and result |

Limits apply per user when a valid token is sent, otherwise per IP address. Exceeding one returns `429 Too Many Requests`.

### Register and log in

```bash
curl -X POST http://127.0.0.1:8000/register \
  -H "Content-Type: application/json" \
  -d '{"username": "alice", "password": "a-strong-password"}'

curl -X POST http://127.0.0.1:8000/login \
  -d "username=alice&password=a-strong-password"
# {"access_token": "<token>", "token_type": "bearer"}
```

Usernames are 3–50 characters (letters, digits, `_`, `.`, `-`). Passwords are 8–72 characters.

### Submit an image

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Authorization: Bearer <token>" \
  -F "file=@lesion.jpg"
# 202 {"task_id": "9f1c...", "status": "PENDING", "message": "Model inference task has been queued."}
```

Accepted formats are JPEG, PNG, WEBP and BMP, up to `MAX_UPLOAD_MB`. The file's contents are checked, not its name or declared type.

| Status | Meaning |
| --- | --- |
| `400` | Not a readable image in a supported format |
| `401` | Missing, invalid or expired token |
| `413` | File larger than `MAX_UPLOAD_MB` |
| `429` | Rate limit exceeded |
| `503` | The queue (Redis) is unreachable; nothing was stored |

### Poll for the result

```bash
curl http://127.0.0.1:8000/api/v1/tasks/9f1c... -H "Authorization: Bearer <token>"
```

`status` moves through `PENDING` → `STARTED` → `SUCCESS` or `FAILURE`. A finished task looks like this:

```json
{
  "task_id": "9f1c...",
  "status": "SUCCESS",
  "created_at": "2026-12-17T10:00:00Z",
  "completed_at": "2026-12-17T10:00:01Z",
  "result": {
    "class_id": 4,
    "class_name": "Melanoma (mel)",
    "confidence": 0.305284,
    "top_predictions": [
      {"class_id": 4, "class_name": "Melanoma (mel)", "probability": 0.305284},
      {"class_id": 7, "class_name": "Unlabeled class 7", "probability": 0.18112},
      {"class_id": 9, "class_name": "Unlabeled class 9", "probability": 0.130244}
    ],
    "all_probabilities": {"...": 0.0},
    "labels_verified": false,
    "disclaimer": "Research prototype, not a medical device. ..."
  },
  "error": null
}
```

A failed task returns `"status": "FAILURE"` with a generic `error` message; the details are logged on the server. Another user's task, or an unknown ID, returns `404`.

---

## Model status

The checkpoint loads cleanly (`python scripts/verify_model.py`), but two things about how it was trained are **not confirmed**:

* **Class labels.** The classification head has **14 outputs**, and all 14 were trained (their weights look alike). HAM10000 has only 7 classes, so the model was probably trained on a different or extended dataset, and the HAM10000 names used for outputs 0–6 may not match. Outputs 7–13 are reported as `Unlabeled class N`, and every result carries `"labels_verified": false`. Once you know the training label order, save it as a JSON list of 14 names and set `CLASS_LABELS_PATH`; results then report `"labels_verified": true`.
* **Preprocessing.** Images are resized to 224×224 and normalized with ImageNet statistics. If training used different normalization (timm's ViT default is mean/std 0.5), update `TRANSFORM` in `backend/model.py`.

Until both are confirmed, treat predictions as unvalidated.

---

## Tests

From `backend/`:

```powershell
..\venv\Scripts\python.exe -m pytest -v
```

The suite uses an in-memory database and in-memory rate limits, and runs tasks eagerly, so it needs neither Redis nor a worker. It covers registration and login, input validation, every rate limit, the full predict-and-poll flow, failure recording, upload validation, cleanup when the queue is down, and task ownership. One test runs the real model on a synthetic image; it is skipped if `vit.pt` is missing.

---

## Upgrading from version 1.0

* Settings moved to `backend/config.py`. `REDIS_URL` was replaced by `CELERY_BROKER_URL` and `RATELIMIT_STORAGE_URL`, and `SECRET_KEY` is now required.
* The `prediction_tasks` table gained `status`, `result`, `error` and `completed_at` columns. There are no migrations yet, so delete any existing `skin_cancer.db` and let the API recreate it.
* Task results come from SQLite rather than Celery's result backend, which is no longer used.

---

## Production notes

* Set `ENV=production`, a strong `SECRET_KEY` and your real `ALLOWED_ORIGINS`.
* Serve over HTTPS behind a reverse proxy. If the proxy hides client IPs, configure uvicorn's `--proxy-headers` and `--forwarded-allow-ips` so per-IP rate limits see real addresses.
* The API and worker must share `UPLOAD_DIR`, since images are passed between them by file path.
* SQLite suits a single host. For several hosts, point `DATABASE_URL` at PostgreSQL and add migrations (for example with Alembic).
* Keep `vit.pt` out of git; fetch it from object storage or a model hub at deploy time.
