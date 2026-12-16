import io
import logging
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordRequestForm
from PIL import Image
from pydantic import BaseModel, Field, field_validator
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address
from sqlalchemy.orm import Session

import db_models
from auth import create_access_token, decode_username, get_current_user, get_password_hash, verify_password
from config import settings
from database import get_db, init_db
from db_models import TaskStatus
from tasks import predict_image_task

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# Image formats accepted by /predict, mapped to the extension used on disk
ALLOWED_IMAGE_FORMATS = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "BMP": ".bmp"}


def get_auth_user_or_ip(request: Request) -> str:
    """
    Rate-limit key: 'user:<username>' for requests with a valid bearer token,
    otherwise the client's IP address.
    """
    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Bearer "):
        username = decode_username(auth_header.split(" ", 1)[1])
        if username:
            return f"user:{username}"
    return get_remote_address(request)


limiter = Limiter(
    key_func=get_auth_user_or_ip,
    storage_uri=settings.RATELIMIT_STORAGE_URL,
    default_limits=["60/minute"],
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(
    title="Skin Cancer Detection API",
    description="Asynchronous, authenticated and rate-limited API for skin lesion classification "
                "with a Vision Transformer. Research use only; not a medical device.",
    version="1.1.0",
    lifespan=lifespan,
    # Interactive docs are disabled in production
    docs_url=None if settings.is_production else "/docs",
    redoc_url=None if settings.is_production else "/redoc",
    openapi_url=None if settings.is_production else "/openapi.json",
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
# Applies default_limits to every route without its own @limiter.limit
app.add_middleware(SlowAPIMiddleware)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    # Auth uses bearer tokens, not cookies
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)


# ---------- Schemas ----------

class UserCreate(BaseModel):
    username: str = Field(min_length=3, max_length=50, pattern=r"^[A-Za-z0-9_.-]+$")
    # bcrypt only uses the first 72 bytes of a password
    password: str = Field(min_length=8, max_length=72)


class UserOut(BaseModel):
    username: str
    message: str


class Token(BaseModel):
    access_token: str
    token_type: str


class TaskQueued(BaseModel):
    task_id: str
    status: str
    message: str


class TaskOut(BaseModel):
    task_id: str
    status: str
    created_at: datetime
    completed_at: Optional[datetime] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

    @field_validator("created_at", "completed_at")
    @classmethod
    def assume_utc(cls, value: Optional[datetime]) -> Optional[datetime]:
        # SQLite drops tzinfo; all stored times are UTC
        if value is not None and value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value


# ---------- Helpers ----------

def detect_image_format(data: bytes) -> Optional[str]:
    """Returns the PIL format name if the bytes are a readable image, else None."""
    try:
        with Image.open(io.BytesIO(data)) as img:
            image_format = img.format
            img.verify()
        return image_format
    except Exception:
        return None


# ---------- Routes ----------

@app.get("/")
def read_root(request: Request):
    """Status endpoint."""
    return {"message": "Welcome to the Skin Cancer Detection API!"}


@app.post("/register", status_code=status.HTTP_201_CREATED, response_model=UserOut)
@limiter.limit("5/minute")
def register(request: Request, user_in: UserCreate, db: Session = Depends(get_db)):
    """Creates a user account with a bcrypt-hashed password."""
    if db.query(db_models.User).filter(db_models.User.username == user_in.username).first():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Username already registered")

    user = db_models.User(username=user_in.username, hashed_password=get_password_hash(user_in.password))
    db.add(user)
    db.commit()
    return {"username": user.username, "message": "User registered successfully"}


@app.post("/login", response_model=Token)
@limiter.limit("10/minute")
def login(request: Request, form_data: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    """Exchanges a username and password (form fields) for a JWT access token."""
    user = db.query(db_models.User).filter(db_models.User.username == form_data.username).first()
    if not user or not verify_password(form_data.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return {"access_token": create_access_token(data={"sub": user.username}), "token_type": "bearer"}


@app.post("/predict", status_code=status.HTTP_202_ACCEPTED, response_model=TaskQueued)
@limiter.limit("5/minute")
async def predict(
    request: Request,
    file: UploadFile = File(...),
    current_user: db_models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Accepts a lesion image (JPEG, PNG, WEBP or BMP, up to MAX_UPLOAD_MB) and
    queues it for inference. Poll /api/v1/tasks/{task_id} for the result.
    """
    contents = await file.read(settings.max_upload_bytes + 1)
    if len(contents) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Image is larger than {settings.MAX_UPLOAD_MB} MB.",
        )

    image_format = detect_image_format(contents)
    if image_format not in ALLOWED_IMAGE_FORMATS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported or invalid image. Upload a JPEG, PNG, WEBP or BMP file.",
        )

    task_id = str(uuid.uuid4())
    file_path = settings.UPLOAD_DIR / f"{task_id}{ALLOWED_IMAGE_FORMATS[image_format]}"
    file_path.write_bytes(contents)

    # Record ownership before dispatching, so the worker always finds the row
    db_task = db_models.PredictionTask(task_id=task_id, user_id=current_user.id, status=TaskStatus.PENDING)
    db.add(db_task)
    db.commit()

    try:
        # Off the event loop: publishing can block, and eager mode runs the model inline
        # Reuse our task_id as Celery's, so worker logs match API task IDs
        await run_in_threadpool(
            predict_image_task.apply_async, args=[task_id, str(file_path)], task_id=task_id
        )
    except Exception:
        logger.exception("Could not queue task %s", task_id)
        db.delete(db_task)
        db.commit()
        file_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The inference queue is unavailable. Please try again later.",
        )

    return {"task_id": task_id, "status": TaskStatus.PENDING, "message": "Model inference task has been queued."}


@app.get("/api/v1/tasks/{task_id}", response_model=TaskOut)
def get_task_status(
    request: Request,
    task_id: str,
    current_user: db_models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Returns a task's status (PENDING, STARTED, SUCCESS or FAILURE) and, once
    finished, its result. Only the user who created the task can see it.
    """
    db_task = db.query(db_models.PredictionTask).filter(db_models.PredictionTask.task_id == task_id).first()
    # Respond 404 for other users' tasks too, so task IDs can't be probed
    if not db_task or db_task.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Task not found.")

    response = {
        "task_id": db_task.task_id,
        "status": db_task.status,
        "created_at": db_task.created_at,
        "completed_at": db_task.completed_at,
    }
    if db_task.status == TaskStatus.SUCCESS:
        response["result"] = db_task.result
    elif db_task.status == TaskStatus.FAILURE:
        response["error"] = "Inference failed. Please try again or upload a different image."
    return response
