# Skin Cancer Detection API

A backend service that classifies skin lesion images using a fine-tuned **Vision Transformer (ViT-Base/16)**. It is built with **FastAPI**, runs model inference asynchronously with **Celery** and **Redis**, and secures access with **JWT authentication** and per-user **rate limiting**.

## Features

* **ViT classifier**: a `vit_base_patch16_224` model (via `timm`) fine-tuned for dermatological lesion classification.
* **Asynchronous inference**: uploads are queued and processed by Celery workers, keeping the API responsive.
* **Authentication**: user registration and login with bcrypt-hashed passwords and JWT access tokens.
* **Rate limiting**: Redis-backed limits per user or IP address.
* **Persistent results**: task status and predictions are stored in SQLite and visible only to their owner.
* **Rich output**: top predictions with confidence scores and the full probability distribution.

## Tech Stack

FastAPI · PyTorch · timm · Celery · Redis · SQLAlchemy (SQLite) · SlowAPI · python-jose · passlib

## How It Works

```text
Client ──► FastAPI ──► Redis queue ──► Celery worker (ViT model)
             ▲                               │
             └──────── SQLite (results) ◄────┘
```

1. The client registers, logs in and receives a JWT token.
2. The client uploads an image to `/predict` and receives a `task_id`.
3. A Celery worker runs the model and stores the prediction.
4. The client polls `/api/v1/tasks/{task_id}` for the result.

## Project Structure

```text
Skin Cancer Detection/
├── backend/
│   ├── main.py            # API routes and middleware
│   ├── config.py          # Application settings
│   ├── auth.py            # Password hashing and JWT handling
│   ├── database.py        # Database engine and sessions
│   ├── db_models.py       # Database models
│   ├── celery_app.py      # Celery configuration
│   ├── tasks.py           # Inference task
│   ├── model.py           # Model loading and prediction
│   ├── test_api.py        # Test suite
│   ├── requirements.txt
│   └── .env.example       # Environment variable template
├── scripts/               # Model and database utilities
└── vit.pt                 # Model weights (not tracked in git)
```

## Getting Started

### Prerequisites

* Python 3.10 or 3.11
* Redis (on Windows, run it via WSL, Docker or Memurai)
* The model weights file `vit.pt`, placed in the project root

### Installation

```bash
git clone https://github.com/ATripathi14/Skin_Cancer_Detection.git
cd Skin_Cancer_Detection

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

pip install -r backend/requirements.txt
```

### Configuration

Copy the environment template and set a secret key:

```bash
cp backend/.env.example backend/.env
python -c "import secrets; print(secrets.token_hex(32))"
```

Paste the generated value into `SECRET_KEY` in `backend/.env`. Other settings:

| Variable | Default | Description |
| --- | --- | --- |
| `SECRET_KEY` | required | Key used to sign JWT tokens |
| `ENV` | `development` | Set to `production` to disable the interactive docs |
| `ALLOWED_ORIGINS` | `["http://localhost:3000"]` | Allowed frontend origins (CORS) |
| `CELERY_BROKER_URL` | `redis://localhost:6379/0` | Celery broker |
| `RATELIMIT_STORAGE_URL` | `redis://localhost:6379/1` | Rate-limit storage |
| `MAX_UPLOAD_MB` | `10` | Maximum image size |

## Running the Application

Start Redis, then run the API and the worker from the `backend/` directory in separate terminals.

**API server**

```bash
cd backend
uvicorn main:app --reload --port 8000
```

**Celery worker**

```bash
cd backend
celery -A celery_app worker --loglevel=info --pool=solo
```

`--pool=solo` is needed on Windows; on macOS and Linux it can be omitted.

Interactive API documentation is available at http://127.0.0.1:8000/docs.

> **Tip:** for quick local testing without Redis, add `CELERY_TASK_ALWAYS_EAGER=true` and `RATELIMIT_STORAGE_URL=memory://` to `backend/.env`. Inference then runs inside the API process, and no worker is needed.

## API Usage

| Method | Endpoint | Auth | Description |
| --- | --- | --- | --- |
| `POST` | `/register` | – | Create an account |
| `POST` | `/login` | – | Get an access token |
| `POST` | `/predict` | Bearer | Upload an image for classification |
| `GET` | `/api/v1/tasks/{task_id}` | Bearer | Get the prediction result |

**Register and log in**

```bash
curl -X POST http://127.0.0.1:8000/register \
  -H "Content-Type: application/json" \
  -d '{"username": "alice", "password": "a-strong-password"}'

curl -X POST http://127.0.0.1:8000/login \
  -d "username=alice&password=a-strong-password"
```

**Upload an image** (JPEG, PNG, WEBP or BMP)

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Authorization: Bearer <token>" \
  -F "file=@lesion.jpg"
```

```json
{ "task_id": "9f1c2a...", "status": "PENDING", "message": "Model inference task has been queued." }
```

**Get the result**

```bash
curl http://127.0.0.1:8000/api/v1/tasks/9f1c2a... \
  -H "Authorization: Bearer <token>"
```

```json
{
  "task_id": "9f1c2a...",
  "status": "SUCCESS",
  "result": {
    "class_name": "Melanoma (mel)",
    "confidence": 0.89,
    "top_predictions": [
      { "class_name": "Melanoma (mel)", "probability": 0.89 },
      { "class_name": "Melanocytic nevi (nv)", "probability": 0.06 },
      { "class_name": "Benign keratosis-like lesions (bkl)", "probability": 0.03 }
    ],
    "all_probabilities": { "...": "..." }
  }
}
```

## Running Tests

```bash
cd backend
pytest
```

The tests run without Redis or a Celery worker.

## Disclaimer

This project is intended for research and educational purposes only. It is not a medical device and must not be used for diagnosis. Consult a qualified dermatologist about any skin concern.
