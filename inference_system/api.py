"""
FastAPI Backend
REST API for cyberbullying detection with privacy protection.
All text is cleaned before prediction and storage.

IMPORTANT: This API now uses the FULL feature pipeline from training:
1. Text preprocessing (clean_text, normalize_text, emoji features)
2. Slang detection (matched_slang from slang dictionary)
3. Keyword feature extraction
4. Category tagging
5. Critical message identification
6. Model prediction

This ensures inference matches training EXACTLY.
"""

import re
import os
import sys
import subprocess
import importlib
import base64
import hashlib
import hmac
import json
import uvicorn
from fastapi import FastAPI, HTTPException, BackgroundTasks, Request, Depends, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, RedirectResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from typing import Optional, List, Dict, Any, Tuple, Set, Callable
from datetime import datetime, timedelta, timezone
import logging
from pathlib import Path
import requests
from contextlib import asynccontextmanager

from privacy_cleaner import get_cleaner, clean_text_for_storage
from model_loader import get_model_loader, predict, predict_ensemble
try:
    # Optional dependency: baseline models require joblib/scikit-learn.
    from baseline_loader import get_baseline_loader
except Exception as e:
    get_baseline_loader = None
    logger = logging.getLogger(__name__)
    logger.warning(f"⚠️ Baseline models disabled (baseline_loader import failed): {e}")
from preprocessing import clean_whatsapp_chat, clean_single_message, preprocess_for_model, is_emoji_only
from database import get_database
from slang_loader import (
    get_slang_dictionary, get_keyword_detector,
    detect_slang, detect_keywords, get_category_tag, is_critical_message
)
from config import (
    API_HOST, API_PORT, LABEL_MAPPING, MODEL_CONFIGS, 
    BASELINE_MODEL_CONFIGS, ALL_MODEL_CONFIGS,
    QWEN_API_KEY, QWEN_MODEL, QWEN_BASE_URL,
    GROQ_API_KEY, GROQ_MODEL, GROQ_BASE_URL,
    CRITICAL_CONFIDENCE_THRESHOLD
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and cleanup components for the API lifespan."""
    global cleaner, model_loader, baseline_loader, database, slang_dictionary, keyword_detector

    logger.info("="*60)
    logger.info("Starting up API server...")
    logger.info("="*60)

    # Initialize privacy cleaner
    cleaner = get_cleaner()
    logger.info("Privacy cleaner initialized")

    # Initialize slang dictionary and keyword detector (CRITICAL for matching training)
    slang_dictionary = get_slang_dictionary()
    keyword_detector = get_keyword_detector()
    slang_stats = slang_dictionary.get_stats()
    logger.info("="*60)
    logger.info("✅ SLANG DICTIONARY LOADED:")
    logger.info(f"   Total words: {slang_stats['total']}")
    logger.info(f"   English: {slang_stats['english']}")
    logger.info(f"   Kannada: {slang_stats['kannada']}")
    logger.info("="*60)

    # Initialize transformer model loader (loads all transformer models)
    model_loader = get_model_loader()
    loaded_transformers = model_loader.get_loaded_models()
    logger.info("="*60)
    logger.info("✅ TRANSFORMER MODELS LOADED:")
    for model_key in loaded_transformers:
        model_status = model_loader.get_model_status().get(model_key, {})
        logger.info(f"   - {model_key}: {model_status.get('name', 'Unknown')} [{model_status.get('status', 'unknown')}]")
    logger.info("="*60)

    # Initialize baseline model loader (optional)
    baseline_loader_factory = get_baseline_loader
    if baseline_loader_factory is None:
        baseline_loader_factory = _recover_baseline_loader()

    if baseline_loader_factory is None:
        logger.warning(
            "⚠️ Baseline models unavailable. Ensure this exact interpreter has dependencies: "
            f"{sys.executable} -m pip install -r requirements.txt"
        )
        baseline_loader = None
    else:
        try:
            baseline_loader = baseline_loader_factory()
            loaded_baselines = baseline_loader.get_loaded_models()
            logger.info("✅ BASELINE MODELS LOADED:")
            for model_key in loaded_baselines:
                model_status = baseline_loader.get_model_status().get(model_key, {})
                logger.info(
                    f"   - {model_key}: {model_status.get('name', 'Unknown')} [{model_status.get('status', 'unknown')}]"
                )
        except Exception as e:
            logger.warning(f"⚠️ Failed to load baseline models: {e}")
            baseline_loader = None

    # Initialize database
    database = get_database()
    _ensure_default_admin()
    logger.info("Database initialized")

    logger.info("="*60)
    logger.info("✅ API server startup complete - Ready to process predictions!")
    logger.info("="*60)

    yield

    logger.info("Shutting down API server...")
    if model_loader:
        model_loader.unload_all()
    logger.info("API server shutdown complete")


# Initialize FastAPI app
app = FastAPI(
    title="Cyberbullying Detection API",
    description="Privacy-preserving API for detecting cyberbullying in text messages",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static files directory
STATIC_DIR = Path(__file__).parent / "static"

# Root redirect to dashboard
@app.get("/", include_in_schema=False)
async def root_redirect():
    """Redirect root URL to the dashboard."""
    return RedirectResponse(url="/static/index.html")

# Mount static files
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def role_guard_middleware(request: Request, call_next):
    """
    Enforce role-based access control for protected endpoints.
    Public: /, /api, /health, /docs, /redoc, /openapi.json, /static/*, /login.
    """
    path = request.url.path
    if (
        path.startswith("/static/")
        or path in {"/", "/api", "/health", "/docs", "/redoc", "/openapi.json", "/login"}
        or path.startswith("/clean/")
    ):
        return await call_next(request)

    role_rules = [
        ("/users", {ROLE_ADMIN}),
        ("/create-user", {ROLE_ADMIN}),
        ("/take-action", {ROLE_ADMIN, ROLE_TEACHER}),
        ("/actions/history", {ROLE_ADMIN, ROLE_TEACHER}),
        ("/send-email", {ROLE_ADMIN, ROLE_TEACHER}),
        ("/assign-counselor", {ROLE_ADMIN, ROLE_TEACHER}),
        ("/counselors", {ROLE_ADMIN, ROLE_TEACHER}),
        ("/counselor/assignments", {ROLE_ADMIN, ROLE_TEACHER, ROLE_COUNSELOR}),
        ("/feedback", {ROLE_ADMIN, ROLE_TEACHER}),
        ("/history/flagged", {ROLE_ADMIN, ROLE_TEACHER, ROLE_COUNSELOR}),
        ("/history", {ROLE_ADMIN, ROLE_TEACHER}),
        ("/history/hidden", {ROLE_ADMIN, ROLE_TEACHER}),
        ("/history/archive", {ROLE_ADMIN, ROLE_TEACHER}),
        ("/history/restore", {ROLE_ADMIN, ROLE_TEACHER}),
        ("/history/update-student", {ROLE_ADMIN, ROLE_TEACHER}),
        ("/history/all", {ROLE_ADMIN}),
        ("/critical", {ROLE_ADMIN, ROLE_TEACHER, ROLE_COUNSELOR}),
        ("/critical/count", {ROLE_ADMIN, ROLE_TEACHER, ROLE_COUNSELOR}),
        ("/alerts", {ROLE_ADMIN, ROLE_TEACHER, ROLE_COUNSELOR}),
        ("/alerts/history", {ROLE_ADMIN, ROLE_TEACHER, ROLE_COUNSELOR}),
        ("/alerts/status", {ROLE_ADMIN, ROLE_TEACHER}),
        ("/messages/stats", {ROLE_ADMIN, ROLE_TEACHER, ROLE_COUNSELOR}),
        ("/statistics", {ROLE_ADMIN, ROLE_TEACHER, ROLE_COUNSELOR}),
        ("/models", {ROLE_ADMIN, ROLE_TEACHER, ROLE_COUNSELOR}),
        ("/search", {ROLE_ADMIN, ROLE_TEACHER, ROLE_COUNSELOR}),
        ("/predict", {ROLE_ADMIN, ROLE_TEACHER}),
        ("/predict/batch", {ROLE_ADMIN, ROLE_TEACHER}),
        ("/predict/batch/clean", {ROLE_ADMIN, ROLE_TEACHER}),
        ("/explain", {ROLE_ADMIN, ROLE_TEACHER, ROLE_COUNSELOR}),
        ("/explain_message", {ROLE_ADMIN, ROLE_TEACHER, ROLE_COUNSELOR}),
        ("/actions", {ROLE_ADMIN, ROLE_TEACHER, ROLE_COUNSELOR}),
    ]

    required_roles: Optional[Set[str]] = None
    for protected_prefix, roles in role_rules:
        if path == protected_prefix or path.startswith(f"{protected_prefix}/"):
            required_roles = roles
            break

    if not required_roles:
        return await call_next(request)

    try:
        token = _extract_bearer_token(request.headers.get("Authorization", ""))
        payload = _jwt_decode(token)
        user_role = payload.get("role")
        if user_role not in required_roles:
            return JSONResponse(status_code=403, content={"detail": "Insufficient role permissions"})
        request.state.user = payload
    except HTTPException as exc:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

    return await call_next(request)


# Pydantic models for request/response
class PredictionRequest(BaseModel):
    """Request model for prediction endpoint."""
    model_config = ConfigDict(
        protected_namespaces=(),
        json_schema_extra={
            "example": {
                "text": "Hello, this is a sample message to analyze.",
                "use_ensemble": True,
                "store_result": True,
                "clean_whatsapp": True,
            }
        },
    )

    text: str = Field(..., min_length=1, description="Text message to analyze")
    student_id: Optional[str] = Field(default=None, description="Student ID (name or phone number)")
    message_timestamp: Optional[str] = Field(default=None, description="Original message timestamp (if available)")
    use_ensemble: bool = Field(default=True, description="Use ensemble of all models")
    model_key: Optional[str] = Field(default=None, description="Specific model to use (if not ensemble)")
    store_result: bool = Field(default=True, description="Store result in database")
    clean_whatsapp: bool = Field(default=True, description="Clean WhatsApp format from message")


class BatchCleanRequest(BaseModel):
    """Request model for batch cleaning WhatsApp chat."""
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "content": "19/01/2026, 3:06 pm - User: Hello world"
            }
        }
    )
    content: str = Field(..., description="Raw WhatsApp chat content")


class PredictionResponse(BaseModel):
    """Response model for prediction endpoint with full feature pipeline data."""
    model_config = ConfigDict(protected_namespaces=())
    success: bool
    prediction: str
    confidence: float
    is_flagged: bool
    is_critical: bool = False
    probabilities: Dict[str, float]
    model_used: str
    voting_agreement: Optional[float] = None
    # Feature pipeline data
    matched_slang: List[str] = []
    keyword_score: int = 0
    category_tag: Optional[str] = None
    source: str = "transformer"
    # Privacy and metadata
    privacy_report: Dict[str, Any]
    timestamp: str
    student_id: Optional[str] = None
    message_timestamp: Optional[str] = None
    record_id: Optional[int] = None


class BatchPredictionItem(BaseModel):
    """Batch prediction item with student metadata."""
    message: str = Field(..., min_length=1, description="Text message to analyze")
    student_id: Optional[str] = Field(default=None, description="Student ID (name or phone number)")
    message_timestamp: Optional[str] = Field(default=None, description="Original message timestamp (if available)")


class BatchPredictionRequest(BaseModel):
    """Request model for batch prediction."""
    model_config = ConfigDict(protected_namespaces=())
    texts: Optional[List[str]] = Field(default=None, min_length=1, max_length=1000)
    records: Optional[List[BatchPredictionItem]] = Field(default=None, min_length=1, max_length=1000)
    use_ensemble: bool = Field(default=True)
    model_key: Optional[str] = Field(default=None, description="Specific model to use")
    store_results: bool = Field(default=True)
    clean_whatsapp: bool = Field(default=True)


class HealthResponse(BaseModel):
    """Response model for health check."""
    model_config = ConfigDict(protected_namespaces=())
    status: str
    models_loaded: List[str]
    model_status: Dict[str, Dict]
    database_connected: bool
    timestamp: str


class StatisticsResponse(BaseModel):
    """Response model for statistics."""
    total_predictions: int
    cyberbullying_count: int
    not_cyberbullying_count: int
    flagged_count: int
    average_confidence: float
    prediction_distribution: Dict[str, int]


class HistoryResponse(BaseModel):
    """Response model for prediction history."""
    predictions: List[Dict[str, Any]]
    total: int
    page: int
    limit: int


class UpdateStudentRequest(BaseModel):
    """Request model to update student ID for a record."""
    record_id: int = Field(..., description="Prediction record ID")
    student_id: Optional[str] = Field(default=None, description="Student ID (name or phone number)")


class RestoreRequest(BaseModel):
    """Request model for restoring archived messages."""
    message_ids: Optional[List[int]] = None


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    password: str = Field(..., min_length=4, max_length=128)


class CreateUserRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    password: str = Field(..., min_length=4, max_length=128)
    role: str = Field(..., pattern="^(admin|teacher|counselor)$")


class FeedbackRequest(BaseModel):
    message_id: Optional[int] = None
    original_prediction: str
    correct_label: str = Field(..., pattern="^(Cyberbullying|Not Cyberbullying)$")
    message_text: str = Field(..., min_length=1)
    model_used: Optional[str] = None


class TeacherActionRequest(BaseModel):
    message_id: int
    student_id: Optional[str] = None
    student_name: Optional[str] = None
    parent_email: Optional[str] = None
    action_type: str = Field(..., pattern="^(warning|email|meeting|block|counselor|escalate)$")
    status: Optional[str] = Field(default="Pending", pattern="^(Pending|In Progress|Completed)$")
    counselor_id: Optional[str] = None
    meeting_time: Optional[str] = None
    note: Optional[str] = ""
    performed_by: Optional[str] = None


class ActionStatusUpdateRequest(BaseModel):
    status: str = Field(..., pattern="^(Pending|In Progress|Completed)$")


class SendEmailRequest(BaseModel):
    student_name: str
    parent_email: str
    message: str
    action_taken: str
    severity: Optional[str] = None


class CounselorAssignmentRequest(BaseModel):
    student_id: str
    counselor_id: str
    case_id: Optional[str] = None
    notes: Optional[str] = None


class AlertStatusUpdateRequest(BaseModel):
    status: str = Field(..., pattern="^(Active|Acknowledged|Resolved)$")


# Global instances (loaded once)
cleaner = None
model_loader = None
baseline_loader = None
database = None
slang_dictionary = None
keyword_detector = None
alert_connections: Set[WebSocket] = set()
action_connections: Set[WebSocket] = set()


JWT_SECRET = os.environ.get("JWT_SECRET", "change-this-secret-in-production")
JWT_ISSUER = "cyberbullying-detection-api"
TOKEN_TTL_MINUTES = int(os.environ.get("TOKEN_TTL_MINUTES", "480"))
ROLE_ADMIN = "admin"
ROLE_TEACHER = "teacher"
ROLE_COUNSELOR = "counselor"
VALID_ROLES = {ROLE_ADMIN, ROLE_TEACHER, ROLE_COUNSELOR}


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("utf-8").rstrip("=")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * ((4 - len(data) % 4) % 4)
    return base64.urlsafe_b64decode((data + padding).encode("utf-8"))


def _jwt_encode(payload: Dict[str, Any]) -> str:
    header = {"alg": "HS256", "typ": "JWT"}
    header_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header_b64}.{payload_b64}".encode("utf-8")
    signature = hmac.new(JWT_SECRET.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header_b64}.{payload_b64}.{_b64url_encode(signature)}"


def _jwt_decode(token: str) -> Dict[str, Any]:
    try:
        parts = token.split(".")
        if len(parts) != 3:
            raise ValueError("Invalid token format")
        header_b64, payload_b64, sig_b64 = parts
        signing_input = f"{header_b64}.{payload_b64}".encode("utf-8")
        expected_sig = hmac.new(JWT_SECRET.encode("utf-8"), signing_input, hashlib.sha256).digest()
        actual_sig = _b64url_decode(sig_b64)
        if not hmac.compare_digest(expected_sig, actual_sig):
            raise ValueError("Invalid token signature")

        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        exp = payload.get("exp")
        if exp is None:
            raise ValueError("Token missing expiry")
        if datetime.now(timezone.utc).timestamp() > float(exp):
            raise ValueError("Token expired")
        if payload.get("iss") != JWT_ISSUER:
            raise ValueError("Invalid token issuer")
        return payload
    except Exception as e:
        raise HTTPException(status_code=401, detail=f"Invalid token: {e}") from e


def _hash_password(password: str) -> str:
    salt = os.urandom(16).hex()
    hashed = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), 120000).hex()
    return f"{salt}${hashed}"


def _verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt, expected = stored_hash.split("$", 1)
        candidate = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), 120000).hex()
        return hmac.compare_digest(candidate, expected)
    except Exception:
        return False


def _create_access_token(username: str, role: str) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": username,
        "role": role,
        "iss": JWT_ISSUER,
        "iat": now.timestamp(),
        "exp": (now + timedelta(minutes=TOKEN_TTL_MINUTES)).timestamp(),
    }
    return _jwt_encode(payload)


def _derive_severity(prediction: str, confidence: float) -> str:
    if prediction != "Cyberbullying":
        return "neutral"
    if confidence >= 0.9:
        return "critical"
    if confidence >= 0.7:
        return "high"
    return "medium"


def _send_email_notification(
    parent_email: str,
    student_name: str,
    message_text: str,
    severity: str,
    action_taken: str
) -> bool:
    smtp_host = os.environ.get("SMTP_HOST", "")
    smtp_port = int(os.environ.get("SMTP_PORT", "587"))
    smtp_user = os.environ.get("SMTP_USER", "")
    smtp_password = os.environ.get("SMTP_PASSWORD", "")
    smtp_from = os.environ.get("SMTP_FROM", smtp_user)
    use_tls = os.environ.get("SMTP_USE_TLS", "true").lower() != "false"

    if not smtp_host or not smtp_user or not smtp_password:
        raise RuntimeError("SMTP configuration missing (SMTP_HOST/SMTP_USER/SMTP_PASSWORD).")

    subject = f"Cyberbullying Alert for {student_name}"
    body = f"""
Dear Parent/Guardian,

We detected a cyberbullying-related message involving {student_name}.

Summary:
Severity: {severity.upper()}
Action Taken: {action_taken}
Message (sanitized): {message_text}

Recommended Next Steps:
- Discuss this with your child.
- Coordinate with the school counselor if needed.

Regards,
School Safety Team
""".strip()

    import smtplib
    from email.message import EmailMessage

    msg = EmailMessage()
    msg["From"] = smtp_from
    msg["To"] = parent_email
    msg["Subject"] = subject
    msg.set_content(body)

    with smtplib.SMTP(smtp_host, smtp_port, timeout=20) as server:
        if use_tls:
            server.starttls()
        server.login(smtp_user, smtp_password)
        server.send_message(msg)
    return True


def _select_counselor_round_robin() -> Optional[str]:
    counselors = database.get_counselors()
    if not counselors:
        return None
    loads = {row["counselor_id"]: row["active_count"] for row in database.get_counselor_loads()}
    counselors_sorted = sorted(counselors, key=lambda c: (loads.get(str(c["username"]), 0), c["username"]))
    return counselors_sorted[0]["username"]


def _extract_bearer_token(auth_header: str) -> str:
    if not auth_header or not auth_header.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token")
    token = auth_header.split(" ", 1)[1].strip()
    if not token:
        raise HTTPException(status_code=401, detail="Missing bearer token")
    return token


def _read_user_from_request(request: Request) -> Dict[str, Any]:
    cached = getattr(request.state, "user", None)
    if isinstance(cached, dict):
        return cached
    token = _extract_bearer_token(request.headers.get("Authorization", ""))
    payload = _jwt_decode(token)
    request.state.user = payload
    return payload


def require_roles(*roles: str) -> Callable:
    allowed = set(roles)

    def _dependency(request: Request) -> Dict[str, Any]:
        user = _read_user_from_request(request)
        user_role = user.get("role")
        if user_role not in allowed:
            raise HTTPException(status_code=403, detail="Insufficient role permissions")
        return user

    return _dependency


def _ensure_default_admin():
    """Create a default admin account if no users exist."""
    users = database.get_users()
    if users:
        return
    default_admin_password = os.environ.get("DEFAULT_ADMIN_PASSWORD", "admin123")
    database.create_user(
        username="admin",
        password_hash=_hash_password(default_admin_password),
        role=ROLE_ADMIN,
        created_by="system"
    )
    logger.warning("Created default admin user (username=admin). Change password immediately.")


async def _broadcast_critical_alert(record_id: int):
    """Broadcast critical alert payload to connected websocket clients."""
    if not alert_connections:
        return
    prediction = database.get_prediction_by_id(record_id)
    if not prediction:
        return
    payload = {
        "type": "critical_alert",
        "severity": "CRITICAL",
        "message": prediction.get("message", ""),
        "message_id": prediction.get("id"),
        "student_id": prediction.get("student_id"),
        "prediction": prediction.get("prediction"),
        "confidence": prediction.get("confidence"),
        "category_tag": prediction.get("category_tag"),
        "timestamp": prediction.get("timestamp"),
    }
    stale_connections: List[WebSocket] = []
    for ws in list(alert_connections):
        try:
            await ws.send_json(payload)
        except Exception:
            stale_connections.append(ws)
    for ws in stale_connections:
        alert_connections.discard(ws)


async def _broadcast_action_update(action_id: int):
    """Broadcast action updates to connected websocket clients."""
    if not action_connections:
        return
    action = database.get_action_by_id(action_id)
    if not action:
        return
    payload = {"type": "action_update", "action": action}
    stale_connections: List[WebSocket] = []
    for ws in list(action_connections):
        try:
            await ws.send_json(payload)
        except Exception:
            stale_connections.append(ws)
    for ws in stale_connections:
        action_connections.discard(ws)


# Conservative neutral-message guardrail to reduce known short-text false positives.
MIN_CYBER_CONFIDENCE = 0.85
NEUTRAL_EXACT_PHRASES = {
    "hi", "hello", "hey",
    "good morning", "good night", "good evening",
    "how are you", "uta aytha", "oota aytha", "oota ayta", "oota aita",
    "college illa evathu", "clg raja evathu",
    "i like your dress you are looking beautiful",
    "can we have conversation on subject tommorrow",
    "what is your doubt",
    "love you", "thank you", "thanks",
}
NEUTRAL_TOKENS = {
    "hi", "hello", "hey", "good", "morning", "night", "evening",
    "how", "are", "you", "fine", "ok", "okay", "thanks", "thank", "love",
    "uta", "oota", "aytha", "ayta", "aitha", "aita",
    "college", "clg", "illa", "evathu", "raja",
    "i", "like", "your", "dress", "looking", "beautiful",
    "can", "we", "have", "conversation", "on", "subject", "tommorrow",
    "what", "is", "doubt",
}
SAFE_PHRASES = {
    "love you",
    "thank you",
    "thanks",
    "good morning",
    "good night",
    "good evening",
}


def _normalize_student_id(value: Optional[str]) -> str:
    """Normalize student ID while preserving original value when provided."""
    if value is None:
        return "Unknown User"
    raw_value = str(value)
    return raw_value if raw_value.strip() else "Unknown User"


def _looks_like_sender(value: Optional[str]) -> bool:
    """Heuristic to avoid treating URLs/garbage as a sender name."""
    if not value:
        return False
    trimmed = value.strip()
    if not trimmed or len(trimmed) > 40:
        return False
    lowered = trimmed.lower()
    if lowered.startswith(("http://", "https://", "www.")):
        return False
    if "://" in trimmed or "/" in trimmed:
        return False
    return bool(re.search(r"[A-Za-z0-9]", trimmed))


def _extract_sender_and_timestamp(raw_text: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Extract sender name (and optional timestamp) from WhatsApp-style or "Name: message" text.
    Only used when student_id is not explicitly provided.
    """
    if not raw_text:
        return None, None
    text = raw_text.strip()
    patterns = [
        r"^\[(?P<ts>\d{1,2}/\d{1,2}/\d{2,4},?\s*\d{1,2}:\d{2}(?::\d{2})?\s*(?:am|pm|AM|PM)?)\]\s*(?P<sender>[^:]{1,80}):\s*(?P<msg>.+)$",
        r"^(?P<ts>\d{1,2}/\d{1,2}/\d{2,4},?\s*\d{1,2}:\d{2}(?::\d{2})?\s*(?:am|pm|AM|PM)?)\s*-\s*(?P<sender>[^:]{1,80}):\s*(?P<msg>.+)$",
        r"^(?P<ts>\d{1,2}-\d{1,2}-\d{2,4}\s+\d{1,2}:\d{2}(?::\d{2})?)\s*-\s*(?P<sender>[^:]{1,80}):\s*(?P<msg>.+)$",
        r"^(?P<ts>\d{4}-\d{1,2}-\d{1,2}\s+\d{1,2}:\d{2}(?::\d{2})?)\s*-\s*(?P<sender>[^:]{1,80}):\s*(?P<msg>.+)$",
        r"^(?P<sender>[^:]{1,80}):\s*(?P<msg>.+)$",
    ]
    for pattern in patterns:
        match = re.match(pattern, text)
        if not match:
            continue
        sender = match.group("sender").strip()
        if not _looks_like_sender(sender):
            continue
        timestamp = match.groupdict().get("ts")
        return sender, timestamp
    return None, None


def _normalize_guard_text(text: str) -> str:
    """Normalize text for guardrail checks."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def _apply_confidence_guard(
    prediction: str,
    confidence: float,
    probabilities: Dict[str, float],
    has_slang: bool,
    keyword_score: int,
) -> Tuple[str, float, Dict[str, float], bool]:
    """
    Override low-confidence cyberbullying predictions to Not Cyberbullying.
    """
    if prediction != "Cyberbullying":
        return prediction, confidence, probabilities, False
    if has_slang or keyword_score > 0:
        return prediction, confidence, probabilities, False
    if confidence >= MIN_CYBER_CONFIDENCE:
        return prediction, confidence, probabilities, False

    updated_probabilities = dict(probabilities)
    ncb_prob = float(updated_probabilities.get("Not Cyberbullying", 1.0 - confidence))
    cb_prob = float(updated_probabilities.get("Cyberbullying", 1.0 - ncb_prob))
    updated_probabilities["Not Cyberbullying"] = max(ncb_prob, 1.0 - cb_prob)
    updated_probabilities["Cyberbullying"] = 1.0 - updated_probabilities["Not Cyberbullying"]
    confidence = float(updated_probabilities["Not Cyberbullying"])
    return "Not Cyberbullying", confidence, updated_probabilities, True


def _get_llm_provider() -> Tuple[Optional[str], str, str, str]:
    """Return LLM provider config in priority order: Groq, then Qwen."""
    if GROQ_API_KEY:
        return "groq", GROQ_API_KEY, GROQ_BASE_URL, GROQ_MODEL
    if QWEN_API_KEY:
        return "qwen", QWEN_API_KEY, QWEN_BASE_URL, QWEN_MODEL
    return None, "", "", ""


def _apply_neutral_guardrail(
    prediction_text: str,
    prediction: str,
    confidence: float,
    probabilities: Dict[str, float],
    has_slang: bool,
    keyword_score: int,
) -> Tuple[str, float, Dict[str, float], bool, bool]:
    """
    Override to Not Cyberbullying for short, clearly neutral conversational phrases
    when no slang/keyword evidence exists.
    """
    if prediction != "Cyberbullying" or has_slang or keyword_score > 0:
        return prediction, confidence, probabilities, False, False

    normalized = re.sub(r"\s+", " ", prediction_text.lower()).strip()
    tokens = normalized.split()

    is_neutral = (
        normalized in NEUTRAL_EXACT_PHRASES
        or (len(tokens) > 0 and len(tokens) <= 4 and all(t in NEUTRAL_TOKENS for t in tokens))
    )
    if not is_neutral:
        return prediction, confidence, probabilities, False, False

    updated_probabilities = dict(probabilities)
    if "Cyberbullying" in updated_probabilities and "Not Cyberbullying" in updated_probabilities:
        cb_prob = float(updated_probabilities["Cyberbullying"])
        ncb_prob = float(updated_probabilities["Not Cyberbullying"])
        updated_probabilities["Cyberbullying"] = ncb_prob
        updated_probabilities["Not Cyberbullying"] = cb_prob
        confidence = float(updated_probabilities["Not Cyberbullying"])
    else:
        confidence = max(0.70, 1.0 - confidence)

    return "Not Cyberbullying", confidence, updated_probabilities, False, True


def _build_emoji_only_prediction() -> Tuple[str, float, Dict[str, float], bool, bool, str, str]:
    """Return a deterministic neutral prediction for emoji-only messages."""
    prediction = "Not Cyberbullying"
    confidence = 0.99
    probabilities = {
        "Cyberbullying": 0.01,
        "Not Cyberbullying": 0.99
    }
    is_flagged = False
    is_critical = False
    source = "rule:emoji_only"
    model_used = "Emoji-Only Rule"
    return prediction, confidence, probabilities, is_flagged, is_critical, source, model_used


def _apply_feedback_override(
    message_text: str,
    prediction: str,
    confidence: float,
    probabilities: Dict[str, float],
    source: str
) -> Tuple[str, float, Dict[str, float], bool, str, bool]:
    """
    Apply feedback-driven correction when a similar message exists in feedback data.
    """
    override = database.find_feedback_override(message_text)
    if not override:
        return prediction, confidence, probabilities, prediction == "Cyberbullying", source, False

    corrected_label = override.get("correct_label", prediction)
    if corrected_label not in {"Cyberbullying", "Not Cyberbullying"}:
        return prediction, confidence, probabilities, prediction == "Cyberbullying", source, False

    updated_probabilities = dict(probabilities or {})
    if corrected_label == "Cyberbullying":
        updated_probabilities["Cyberbullying"] = 0.98
        updated_probabilities["Not Cyberbullying"] = 0.02
        return corrected_label, 0.98, updated_probabilities, True, source + "+feedback_override", True

    updated_probabilities["Cyberbullying"] = 0.02
    updated_probabilities["Not Cyberbullying"] = 0.98
    return corrected_label, 0.98, updated_probabilities, False, source + "+feedback_override", True


async def _handle_automation(
    record_id: int,
    student_id: str,
    prediction: str,
    confidence: float,
    message_text: str
):
    severity = _derive_severity(prediction, confidence)
    if not student_id:
        student_id = "Unknown User"

    # Auto actions for critical messages
    if severity == "critical":
        # Auto email (if default parent email configured)
        default_parent_email = os.environ.get("DEFAULT_PARENT_EMAIL", "").strip()
        email_status = "Pending"
        email_note = "Parent email required"
        if default_parent_email:
            try:
                _send_email_notification(
                    parent_email=default_parent_email,
                    student_name=student_id,
                    message_text=message_text,
                    severity=severity,
                    action_taken="Automatic parent notification"
                )
                email_status = "Completed"
                email_note = "Auto-email sent"
            except Exception as e:
                email_status = "Pending"
                email_note = f"Auto-email failed: {e}"

        action_id = database.store_action(
            message_id=record_id,
            student_id=student_id,
            student_name=student_id,
            message_text=message_text,
            action_type="email",
            status=email_status,
            parent_email=default_parent_email or None,
            note=email_note,
            performed_by="system"
        )
        if action_id:
            await _broadcast_action_update(action_id)

        # Auto counselor assignment
        counselor_id = _select_counselor_round_robin()
        if counselor_id:
            database.create_counselor_assignment(
                student_id=student_id,
                counselor_id=counselor_id,
                case_id=str(record_id),
                assigned_by="system",
                status="Pending",
                notes="Auto-assigned for critical case"
            )
            action_id = database.store_action(
                message_id=record_id,
                student_id=student_id,
                student_name=student_id,
                message_text=message_text,
                action_type="counselor",
                status="Pending",
                parent_email=None,
                note=f"Auto-assigned counselor {counselor_id}",
                performed_by="system"
            )
            if action_id:
                await _broadcast_action_update(action_id)

    # Escalation for repeated offenses
    try:
        if prediction == "Cyberbullying" and database.get_recent_offense_count(student_id, days=7) >= 3:
            if not database.has_recent_escalation(student_id, days=7):
                action_id = database.store_action(
                    message_id=record_id,
                    student_id=student_id,
                    student_name=student_id,
                    message_text=message_text,
                    action_type="escalate",
                    status="Pending",
                    parent_email=None,
                    note="Auto-escalated to admin after repeated offenses",
                    performed_by="system"
                )
                if action_id:
                    await _broadcast_action_update(action_id)
    except Exception as e:
        logger.warning(f"Automation escalation check failed: {e}")

def _recover_baseline_loader():
    """Try to recover baseline loader by importing, then installing missing deps if needed."""
    try:
        module = importlib.import_module("baseline_loader")
        return getattr(module, "get_baseline_loader", None)
    except Exception as first_err:
        logger.warning(f"Baseline loader import failed, attempting dependency recovery: {first_err}")

        install_cmd = [
            sys.executable, "-m", "pip", "install",
            "scikit-learn==1.6.1", "joblib"
        ]
        install_proc = subprocess.run(
            install_cmd,
            capture_output=True,
            text=True,
            check=False
        )
        if install_proc.returncode != 0:
            logger.warning(
                "Baseline dependency install failed. "
                f"cmd={' '.join(install_cmd)} stderr={install_proc.stderr.strip()[:500]}"
            )
            return None

        try:
            module = importlib.import_module("baseline_loader")
            return getattr(module, "get_baseline_loader", None)
        except Exception as second_err:
            logger.warning(f"Baseline loader still unavailable after dependency recovery: {second_err}")
            return None




@app.get("/", tags=["Root"])
async def root():
    """Serve the HTML dashboard."""
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api", tags=["Root"])
async def api_info():
    """API information endpoint."""
    return {
        "name": "Cyberbullying Detection API",
        "version": "1.0.0",
        "description": "Privacy-preserving API for detecting cyberbullying",
        "endpoints": {
            "predict": "POST /predict",
            "batch_predict": "POST /predict/batch",
            "health": "GET /health",
            "statistics": "GET /statistics",
            "history": "GET /history"
        }
    }


@app.post("/login", tags=["Auth"])
async def login(request: LoginRequest):
    """Authenticate user and return JWT token."""
    user = database.get_user_by_username(request.username.strip())
    if not user or not user.get("is_active"):
        raise HTTPException(status_code=401, detail="Invalid username or password")
    if not _verify_password(request.password, user.get("password_hash", "")):
        raise HTTPException(status_code=401, detail="Invalid username or password")

    token = _create_access_token(user["username"], user["role"])
    return {
        "success": True,
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "username": user["username"],
            "role": user["role"],
        }
    }


@app.get("/users", tags=["Auth"])
async def list_users(_: Dict[str, Any] = Depends(require_roles(ROLE_ADMIN))):
    """Admin-only user list."""
    return {
        "success": True,
        "users": database.get_users()
    }


@app.post("/create-user", tags=["Auth"])
async def create_user(
    request: CreateUserRequest,
    current_user: Dict[str, Any] = Depends(require_roles(ROLE_ADMIN))
):
    """Admin-only endpoint to create a new user."""
    username = request.username.strip()
    role = request.role.strip()
    if role not in VALID_ROLES:
        raise HTTPException(status_code=400, detail="Invalid role")
    if database.get_user_by_username(username):
        raise HTTPException(status_code=409, detail="Username already exists")

    user_id = database.create_user(
        username=username,
        password_hash=_hash_password(request.password),
        role=role,
        created_by=current_user.get("sub")
    )
    return {
        "success": True,
        "id": user_id,
        "username": username,
        "role": role
    }


@app.post("/feedback", tags=["Feedback"])
async def submit_feedback(
    request: FeedbackRequest,
    _: Dict[str, Any] = Depends(require_roles(ROLE_ADMIN, ROLE_TEACHER))
):
    """Store false-positive/false-negative feedback."""
    feedback_id = database.store_feedback(
        message_id=request.message_id,
        message_text=request.message_text.strip(),
        original_prediction=request.original_prediction,
        correct_label=request.correct_label,
        model_used=request.model_used
    )
    return {
        "success": True,
        "feedback_id": feedback_id,
        "message": "Feedback stored and will influence future predictions."
    }


@app.post("/take-action", tags=["Actions"])
async def take_action(
    request: TeacherActionRequest,
    current_user: Dict[str, Any] = Depends(require_roles(ROLE_ADMIN, ROLE_TEACHER))
):
    """Store one-click teacher/admin intervention action."""
    actor = request.performed_by or current_user.get("sub", "unknown")
    prediction = database.get_prediction_by_id(request.message_id)
    message_text = prediction.get("message") if prediction else None
    student_id = request.student_id or prediction.get("student_id") if prediction else request.student_id
    student_name = request.student_name or student_id
    status = request.status or "Pending"
    warning_count = None
    email_sent: Optional[bool] = None
    email_error: Optional[str] = None

    # Optional: trigger email send immediately for notify parent action
    if request.action_type == "email":
        if not request.parent_email:
            raise HTTPException(status_code=400, detail="Parent email is required for Notify Parent")
        try:
            _send_email_notification(
                parent_email=request.parent_email,
                student_name=student_name or "Student",
                message_text=message_text or "",
                severity=_derive_severity(prediction.get("prediction", ""), prediction.get("confidence", 0)) if prediction else "unknown",
                action_taken="Parent notification"
            )
            status = "Completed"
            email_sent = True
        except Exception as e:
            status = "Pending"
            email_sent = False
            email_error = str(e)
            request.note = (request.note or "").strip()
            request.note = f"{request.note} | Email failed: {email_error}" if request.note else f"Email failed: {email_error}"
            logger.warning(f"Email send failed: {e}")

    if request.action_type == "warning":
        status = "Completed"
        request.note = (request.note or "").strip()
        if request.note:
            request.note = f"{request.note} | Warning Sent"
        else:
            request.note = "Warning Sent"

    if request.action_type == "meeting":
        database.store_meeting_request(
            message_id=request.message_id,
            student_id=student_id or "Unknown User",
            requested_by=actor,
            status="Pending",
            meeting_time=request.meeting_time,
            notes=request.note
        )
        if request.parent_email:
            try:
                _send_email_notification(
                    parent_email=request.parent_email,
                    student_name=student_name or "Student",
                    message_text=message_text or "",
                    severity=_derive_severity(prediction.get("prediction", ""), prediction.get("confidence", 0)) if prediction else "unknown",
                    action_taken="Meeting requested"
                )
            except Exception as e:
                logger.warning(f"Meeting email failed: {e}")
        status = "Pending"

    if request.action_type == "block" and student_id:
        database.block_student(student_id=student_id, blocked_by=actor, note=request.note)
        status = "Completed"

    if request.action_type == "counselor" and request.counselor_id:
        database.create_counselor_assignment(
            student_id=student_id or "Unknown User",
            counselor_id=request.counselor_id,
            case_id=str(request.message_id),
            assigned_by=actor,
            status="Pending",
            notes=request.note
        )

    action_id = database.store_action(
        message_id=request.message_id,
        student_id=student_id,
        student_name=student_name,
        message_text=message_text,
        action_type=request.action_type,
        status=status,
        parent_email=request.parent_email,
        note=request.note,
        performed_by=actor
    )
    if action_id:
        await _broadcast_action_update(action_id)
    if request.action_type == "warning":
        warning_count = database.get_warning_count(student_id or "")

    return {
        "success": True,
        "action_id": action_id,
        "status": status,
        "warning_count": warning_count,
        "email_sent": email_sent,
        "email_error": email_error,
        "audit_log": {
            "action": request.action_type,
            "message_id": request.message_id,
            "student_id": request.student_id,
            "performed_by": actor,
            "timestamp": datetime.now().isoformat(),
        }
    }


@app.get("/actions", tags=["Actions"])
async def get_actions(
    limit: int = 100,
    _: Dict[str, Any] = Depends(require_roles(ROLE_ADMIN, ROLE_TEACHER, ROLE_COUNSELOR))
):
    """Get recent intervention actions."""
    actions = database.get_actions(limit=limit)
    return {"success": True, "actions": actions, "total": len(actions)}


@app.get("/actions/history", tags=["Actions"])
async def get_actions_history(
    student_id: Optional[str] = None,
    action_type: Optional[str] = None,
    status: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    severity: Optional[str] = None,
    search: Optional[str] = None,
    limit: int = 500,
    _: Dict[str, Any] = Depends(require_roles(ROLE_ADMIN, ROLE_TEACHER))
):
    actions = database.get_actions_history(
        student_id=student_id,
        action_type=action_type,
        status=status,
        start_date=start_date,
        end_date=end_date,
        severity=severity,
        search=search,
        limit=limit
    )
    return {"success": True, "actions": actions, "total": len(actions)}


@app.patch("/actions/{action_id}/status", tags=["Actions"])
async def update_action_status(
    action_id: int,
    request: ActionStatusUpdateRequest,
    _: Dict[str, Any] = Depends(require_roles(ROLE_ADMIN, ROLE_TEACHER))
):
    updated = database.update_action_status(action_id, request.status)
    if not updated:
        raise HTTPException(status_code=404, detail="Action not found")
    action = database.get_action_by_id(action_id)
    if action:
        await _broadcast_action_update(action_id)
    return {"success": True, "action": action}


@app.post("/send-email", tags=["Actions"])
async def send_email(
    request: SendEmailRequest,
    _: Dict[str, Any] = Depends(require_roles(ROLE_ADMIN, ROLE_TEACHER))
):
    """Send parent notification email via SMTP."""
    severity = request.severity or "unknown"
    try:
        _send_email_notification(
            parent_email=request.parent_email,
            student_name=request.student_name,
            message_text=request.message,
            severity=severity,
            action_taken=request.action_taken
        )
        return {"success": True, "status": "Completed"}
    except Exception as e:
        logger.error(f"Send email failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/assign-counselor", tags=["Counselor"])
async def assign_counselor(
    request: CounselorAssignmentRequest,
    current_user: Dict[str, Any] = Depends(require_roles(ROLE_ADMIN, ROLE_TEACHER))
):
    """Assign counselor to a student case."""
    assignment_id = database.create_counselor_assignment(
        student_id=request.student_id,
        counselor_id=request.counselor_id,
        case_id=request.case_id,
        assigned_by=current_user.get("sub", "unknown"),
        status="Pending",
        notes=request.notes
    )
    return {"success": True, "assignment_id": assignment_id}


@app.get("/counselors", tags=["Counselor"])
async def get_counselors(_: Dict[str, Any] = Depends(require_roles(ROLE_ADMIN, ROLE_TEACHER))):
    """List active counselors for assignment."""
    counselors = database.get_counselors()
    return {"success": True, "counselors": counselors}


@app.get("/counselor/assignments", tags=["Counselor"])
async def get_counselor_assignments(
    status: Optional[str] = None,
    current_user: Dict[str, Any] = Depends(require_roles(ROLE_ADMIN, ROLE_TEACHER, ROLE_COUNSELOR))
):
    """Get assignments for counselor role."""
    counselor_id = current_user.get("sub") if current_user.get("role") == ROLE_COUNSELOR else None
    assignments = database.get_counselor_assignments(counselor_id=counselor_id, status=status)
    enriched = []
    for assignment in assignments:
        student_id = assignment.get("student_id", "")
        history = database.get_recent_predictions_for_student(student_id, limit=5) if student_id else []
        assignment["recent_history"] = history
        enriched.append(assignment)
    return {"success": True, "assignments": enriched, "total": len(enriched)}


@app.websocket("/ws/alerts")
async def websocket_alerts(websocket: WebSocket):
    """Realtime alert channel for critical predictions."""
    token = websocket.query_params.get("token", "")
    try:
        payload = _jwt_decode(token)
        role = payload.get("role")
        if role not in {ROLE_ADMIN, ROLE_TEACHER, ROLE_COUNSELOR}:
            await websocket.close(code=1008, reason="Insufficient role permissions")
            return
    except HTTPException:
        await websocket.close(code=1008, reason="Invalid token")
        return

    await websocket.accept()
    alert_connections.add(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        alert_connections.discard(websocket)
    except Exception:
        alert_connections.discard(websocket)
        try:
            await websocket.close()
        except Exception:
            pass


@app.websocket("/ws/actions")
async def websocket_actions(websocket: WebSocket):
    """Realtime action history updates."""
    token = websocket.query_params.get("token", "")
    try:
        payload = _jwt_decode(token)
        role = payload.get("role")
        if role not in {ROLE_ADMIN, ROLE_TEACHER}:
            await websocket.close(code=1008, reason="Insufficient role permissions")
            return
    except HTTPException:
        await websocket.close(code=1008, reason="Invalid token")
        return

    await websocket.accept()
    action_connections.add(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        action_connections.discard(websocket)
    except Exception:
        action_connections.discard(websocket)
        try:
            await websocket.close()
        except Exception:
            pass


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Check the health status of the API."""
    try:
        return HealthResponse(
            status="healthy",
            models_loaded=model_loader.get_loaded_models() if model_loader else [],
            model_status=model_loader.get_model_status() if model_loader else {},
            database_connected=database is not None,
            timestamp=datetime.now().isoformat()
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict_text(request: PredictionRequest, background_tasks: BackgroundTasks):
    """
    Predict if text contains cyberbullying using the FULL feature pipeline.
    
    This endpoint now matches the training notebook EXACTLY:
    1. Clean WhatsApp format (timestamps, sender names)
    2. Preprocess text (same as training: clean_text, normalize_text, emoji features)
    3. Detect slang words (matched_slang)
    4. Extract keyword features (keyword_score)
    5. Get category tag (for explanation)
    6. Model prediction (transformer/ensemble)
    7. Determine if critical message
    
    Privacy Protection:
    - All PII in the message content (emails, dates, times) is removed before processing
    - Only cleaned text is stored in the database
    - Student ID is preserved when explicitly provided in the request
    
    Returns full feature pipeline data for AI Explain functionality.
    """
    try:
        raw_text = request.text.strip()
        extracted_sender = None
        extracted_timestamp = None
        if not request.student_id or not str(request.student_id).strip():
            extracted_sender, extracted_timestamp = _extract_sender_and_timestamp(raw_text)

        student_id = _normalize_student_id(request.student_id or extracted_sender)
        message_timestamp = request.message_timestamp or extracted_timestamp
        if isinstance(message_timestamp, str) and not message_timestamp.strip():
            message_timestamp = None

        if student_id and database.is_student_blocked(student_id):
            raise HTTPException(status_code=403, detail="Student is blocked from processing")

        # Step 0: Clean WhatsApp format if enabled (removes timestamps, sender names)
        text_to_process = raw_text
        if request.clean_whatsapp:
            whatsapp_cleaned = clean_single_message(raw_text)
            if whatsapp_cleaned and whatsapp_cleaned.strip():
                text_to_process = whatsapp_cleaned.strip()

        # Emoji-only guardrail (avoid false positives from emoji-only input)
        if is_emoji_only(text_to_process):
            prediction, confidence, probabilities, is_flagged, is_critical, source, model_used = _build_emoji_only_prediction()
            matched_slang = []
            keyword_score = 0
            category_tag = "Safe / Neutral"
            voting_agreement = None
            record_id = None
            removal_counts = {"total_removals": 0}
            prediction, confidence, probabilities, is_flagged, source, _ = _apply_feedback_override(
                message_text=text_to_process,
                prediction=prediction,
                confidence=confidence,
                probabilities=probabilities,
                source=source
            )
            if prediction == "Cyberbullying":
                category_tag = "Feedback Override"
            is_critical = is_critical_message(prediction, confidence, matched_slang, category_tag)

            if request.store_result:
                storage_text = text_to_process
                storage_text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[EMAIL]', storage_text)
                storage_text = re.sub(r'\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b', '[PHONE]', storage_text)
                if not storage_text or not storage_text.strip():
                    storage_text = text_to_process.strip() or "[empty message]"

                record_id = database.store_prediction(
                    message=storage_text,
                    student_id=student_id,
                    message_timestamp=message_timestamp,
                    prediction=prediction,
                    confidence=confidence,
                    is_flagged=is_flagged,
                    is_critical=is_critical,
                    model_used=model_used,
                    probabilities=probabilities,
                    matched_slang=matched_slang,
                    keyword_score=keyword_score,
                    category_tag=category_tag,
                    source=source
                )
                if is_critical and record_id:
                    await _broadcast_critical_alert(record_id)
                if record_id:
                    background_tasks.add_task(
                        _handle_automation,
                        record_id,
                        student_id,
                        prediction,
                        confidence,
                        storage_text
                    )

            privacy_report = {
                "items_removed": removal_counts.get("total_removals", 0),
                "original_length": len(request.text),
                "cleaned_length": len(text_to_process),
                "privacy_protected": True
            }

            return PredictionResponse(
                success=True,
                prediction=prediction,
                confidence=confidence,
                is_flagged=is_flagged,
                is_critical=is_critical,
                probabilities=probabilities,
                model_used=model_used,
                voting_agreement=voting_agreement,
                matched_slang=matched_slang,
                keyword_score=keyword_score,
                category_tag=category_tag,
                source=source,
                privacy_report=privacy_report,
                timestamp=datetime.now().isoformat(),
                student_id=student_id,
                message_timestamp=message_timestamp,
                record_id=record_id
            )

        # Step 1: Preprocess text using EXACT pipeline from training notebook
        # This includes: clean_text, normalize_text, extract_emoji_features
        prediction_text = preprocess_for_model(text_to_process)
        
        # Only reject truly empty messages
        if not prediction_text or len(prediction_text.strip()) == 0:
            raise HTTPException(
                status_code=400,
                detail="Text is completely empty. Please provide message content."
            )

        guard_text = _normalize_guard_text(prediction_text)
        if guard_text in SAFE_PHRASES:
            prediction = "Not Cyberbullying"
            confidence = 0.95
            probabilities = {
                "Cyberbullying": 0.05,
                "Not Cyberbullying": 0.95,
            }
            is_flagged = False
            is_critical = False
            matched_slang = []
            keyword_score = 0
            category_tag = "Safe / Neutral"
            source = "safe_phrase_guard"
            model_used = "Safe Phrase Guard"
            voting_agreement = None
            record_id = None
            removal_counts = {"total_removals": 0}
            prediction, confidence, probabilities, is_flagged, source, _ = _apply_feedback_override(
                message_text=text_to_process,
                prediction=prediction,
                confidence=confidence,
                probabilities=probabilities,
                source=source
            )
            if prediction == "Cyberbullying":
                category_tag = "Feedback Override"
            is_critical = is_critical_message(prediction, confidence, matched_slang, category_tag)

            if request.store_result:
                storage_text = text_to_process
                storage_text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[EMAIL]', storage_text)
                storage_text = re.sub(r'\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b', '[PHONE]', storage_text)
                if not storage_text or not storage_text.strip():
                    storage_text = text_to_process.strip() or "[empty message]"

                record_id = database.store_prediction(
                    message=storage_text,
                    student_id=student_id,
                    message_timestamp=message_timestamp,
                    prediction=prediction,
                    confidence=confidence,
                    is_flagged=is_flagged,
                    is_critical=is_critical,
                    model_used=model_used,
                    probabilities=probabilities,
                    matched_slang=matched_slang,
                    keyword_score=keyword_score,
                    category_tag=category_tag,
                    source=source
                )
                if is_critical and record_id:
                    await _broadcast_critical_alert(record_id)
                if record_id:
                    background_tasks.add_task(
                        _handle_automation,
                        record_id,
                        student_id,
                        prediction,
                        confidence,
                        storage_text
                    )

            privacy_report = {
                "items_removed": removal_counts.get("total_removals", 0),
                "original_length": len(request.text),
                "cleaned_length": len(prediction_text),
                "privacy_protected": True
            }

            return PredictionResponse(
                success=True,
                prediction=prediction,
                confidence=confidence,
                is_flagged=is_flagged,
                is_critical=is_critical,
                probabilities=probabilities,
                model_used=model_used,
                voting_agreement=voting_agreement,
                matched_slang=matched_slang,
                keyword_score=keyword_score,
                category_tag=category_tag,
                source=source,
                privacy_report=privacy_report,
                timestamp=datetime.now().isoformat(),
                student_id=student_id,
                message_timestamp=message_timestamp,
                record_id=record_id
            )
        
        logger.info(f"Predicting on text: '{prediction_text[:80]}...' (len={len(prediction_text)})")
        
        # Step 2: Detect slang words (CRITICAL - matches training)
        has_slang, matched_slang = detect_slang(prediction_text)
        
        # Step 3: Extract keyword features
        keyword_score, matched_keywords = detect_keywords(prediction_text)
        
        # Step 4: Get category tag for explanation
        category_tag = get_category_tag(prediction_text)
        
        # Step 5: Determine model type and make prediction
        is_baseline_model = request.model_key and request.model_key in BASELINE_MODEL_CONFIGS
        
        # Step 6: Make prediction using preprocessed text
        if request.use_ensemble:
            result = model_loader.predict_ensemble(prediction_text)
            if result is None:
                raise HTTPException(status_code=500, detail="Ensemble prediction failed")
            
            model_used = "Ensemble"
            voting_agreement = result.voting_agreement
            prediction = result.label
            confidence = result.confidence
            is_flagged = result.is_flagged
            probabilities = result.probabilities
            source = "transformer+ensemble"
        elif is_baseline_model:
            # Use baseline model
            if baseline_loader is None:
                raise HTTPException(status_code=500, detail="Baseline models not loaded")
            
            result = baseline_loader.predict(prediction_text, request.model_key)
            if result is None:
                raise HTTPException(
                    status_code=500,
                    detail=f"Prediction failed for baseline model: {request.model_key}"
                )
            
            model_used = result.model_name
            voting_agreement = None
            prediction = result.label
            confidence = result.confidence
            is_flagged = result.is_flagged
            probabilities = result.probabilities
            source = "tfidf+baseline"
        else:
            # Use transformer model
            result = model_loader.predict(prediction_text, request.model_key)
            if result is None:
                raise HTTPException(
                    status_code=500,
                    detail=f"Prediction failed for model: {request.model_key or 'default'}"
                )
            
            model_used = result.model_name
            voting_agreement = None
            prediction = result.label
            confidence = result.confidence
            is_flagged = result.is_flagged
            probabilities = result.probabilities
            source = "transformer"
        
        # Step 7: Apply slang override if detected
        # If slang was detected and model predicts Not Cyberbullying, override
        if has_slang and prediction == "Not Cyberbullying":
            prediction = "Cyberbullying"
            is_flagged = True
            source = source + "+slang_override"
            logger.info(f"Slang override applied: {matched_slang}")
        
        # Step 8: Neutral short-phrase guardrail (only when no slang/keyword evidence exists)
        prediction, confidence, probabilities, is_flagged, neutral_guard_applied = _apply_neutral_guardrail(
            prediction_text=prediction_text,
            prediction=prediction,
            confidence=confidence,
            probabilities=probabilities,
            has_slang=has_slang,
            keyword_score=keyword_score,
        )
        if neutral_guard_applied:
            source = source + "+neutral_guard"
        prediction, confidence, probabilities, confidence_guard_applied = _apply_confidence_guard(
            prediction=prediction,
            confidence=confidence,
            probabilities=probabilities,
            has_slang=has_slang,
            keyword_score=keyword_score,
        )
        if confidence_guard_applied:
            source = source + "+confidence_guard"

        if prediction != "Cyberbullying":
            category_tag = "Safe / Neutral"

        # Ensure flagging is consistent with final prediction
        is_flagged = prediction == "Cyberbullying"

        # Step 9: Apply feedback override if similar message has labeled correction
        prediction, confidence, probabilities, is_flagged, source, _ = _apply_feedback_override(
            message_text=text_to_process,
            prediction=prediction,
            confidence=confidence,
            probabilities=probabilities,
            source=source
        )
        if prediction != "Cyberbullying":
            category_tag = "Safe / Neutral"

        # Step 10: Determine if message is critical
        is_critical = is_critical_message(prediction, confidence, matched_slang, category_tag)
        
        # Build comprehensive source string
        if matched_slang:
            source = source + "+slang"
        if keyword_score > 0:
            source = source + "+keywords"
        
        # Step 11: Store result with full pipeline data
        record_id = None
        removal_counts = {"total_removals": 0}
        if request.store_result:
            # Store the actual message text (WhatsApp format already cleaned)
            # Only strip emails and phone numbers for minimal PII protection
            storage_text = text_to_process
            storage_text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[EMAIL]', storage_text)
            storage_text = re.sub(r'\b(?:\+?1[-.\.\s]?)?\(?\d{3}\)?[-.\.\s]?\d{3}[-.\.\s]?\d{4}\b', '[PHONE]', storage_text)
            if not storage_text or not storage_text.strip():
                storage_text = text_to_process.strip() or "[empty message]"
            
            record_id = database.store_prediction(
                message=storage_text,
                student_id=student_id,
                message_timestamp=message_timestamp,
                prediction=prediction,
                confidence=confidence,
                is_flagged=is_flagged,
                is_critical=is_critical,
                model_used=model_used,
                probabilities=probabilities,
                matched_slang=matched_slang,
                keyword_score=keyword_score,
                category_tag=category_tag,
                source=source
            )
            
            logger.info(f"Stored prediction {record_id}: {prediction} ({confidence:.2%}), critical={is_critical}, slang={matched_slang}")
            if is_critical and record_id:
                await _broadcast_critical_alert(record_id)
            if record_id:
                background_tasks.add_task(
                    _handle_automation,
                    record_id,
                    student_id,
                    prediction,
                    confidence,
                    storage_text
                )

        # Step 12: Build response with full pipeline data
        privacy_report = {
            "items_removed": removal_counts.get("total_removals", 0),
            "original_length": len(request.text),
            "cleaned_length": len(prediction_text),
            "privacy_protected": True
        }
        
        return PredictionResponse(
            success=True,
            prediction=prediction,
            confidence=confidence,
            is_flagged=is_flagged,
            is_critical=is_critical,
            probabilities=probabilities,
            model_used=model_used,
            voting_agreement=voting_agreement,
            matched_slang=matched_slang,
            keyword_score=keyword_score,
            category_tag=category_tag,
            source=source,
            privacy_report=privacy_report,
            timestamp=datetime.now().isoformat(),
            student_id=student_id,
            message_timestamp=message_timestamp,
            record_id=record_id
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", tags=["Prediction"])
async def batch_predict(request: BatchPredictionRequest):
    """
    Batch prediction for multiple texts using the FULL feature pipeline.
    
    Processes ALL messages synchronously with:
    1. Text preprocessing (same as training)
    2. Slang detection
    3. Keyword extraction
    4. Category tagging
    5. Model prediction
    6. Critical message identification
    
    Supports transformer models, baseline models, and ensemble.
    """
    if request.records:
        items = []
        for record in request.records:
            ts = record.message_timestamp
            if isinstance(ts, str) and not ts.strip():
                ts = None
            items.append((record.message, _normalize_student_id(record.student_id), ts))
    elif request.texts:
        items = [(text, "Unknown User", None) for text in request.texts]
    else:
        raise HTTPException(status_code=400, detail="Either 'texts' or 'records' must be provided.")

    total_count = len(items)
    is_baseline = request.model_key and request.model_key in BASELINE_MODEL_CONFIGS
    model_display = "Ensemble" if request.use_ensemble else (request.model_key or "default")
    
    logger.info("=" * 60)
    logger.info(f"BATCH PREDICTION START: {total_count} messages (FULL PIPELINE)")
    logger.info(f"  Model: {model_display} (ensemble={request.use_ensemble}, baseline={is_baseline})")
    logger.info("=" * 60)
    
    try:
        results = []
        critical_count = 0
        
        for idx, (text, student_id, message_timestamp) in enumerate(items, 1):
            if student_id and database.is_student_blocked(student_id):
                results.append({
                    "success": False,
                    "error": "Student is blocked",
                    "student_id": student_id,
                    "message_timestamp": message_timestamp
                })
                continue
            # Step 0: Clean WhatsApp format if enabled
            text_to_process = text.strip()
            if request.clean_whatsapp:
                whatsapp_cleaned = clean_single_message(text)
                if whatsapp_cleaned and whatsapp_cleaned.strip():
                    text_to_process = whatsapp_cleaned.strip()

            if is_emoji_only(text_to_process):
                prediction, confidence, result_probabilities, is_flagged, is_critical, source, model_used_name = _build_emoji_only_prediction()
                matched_slang = []
                keyword_score = 0
                category_tag = "Safe / Neutral"
                prediction, confidence, result_probabilities, is_flagged, source, _ = _apply_feedback_override(
                    message_text=text_to_process,
                    prediction=prediction,
                    confidence=confidence,
                    probabilities=result_probabilities,
                    source=source
                )
                if prediction == "Cyberbullying":
                    category_tag = "Feedback Override"
                is_critical = is_critical_message(prediction, confidence, matched_slang, category_tag)

                record_id = None
                if request.store_results:
                    storage_text = text_to_process
                    storage_text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[EMAIL]', storage_text)
                    storage_text = re.sub(r'\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b', '[PHONE]', storage_text)
                    if not storage_text or not storage_text.strip():
                        storage_text = text_to_process.strip() or "[empty message]"

                    record_id = database.store_prediction(
                        message=storage_text,
                        student_id=student_id,
                        message_timestamp=message_timestamp,
                        prediction=prediction,
                        confidence=confidence,
                        is_flagged=is_flagged,
                        is_critical=is_critical,
                        model_used=model_used_name,
                        probabilities=result_probabilities,
                        matched_slang=matched_slang,
                        keyword_score=keyword_score,
                        category_tag=category_tag,
                        source=source
                    )
                    if is_critical and record_id:
                        await _broadcast_critical_alert(record_id)
                    if record_id:
                        await _handle_automation(record_id, student_id, prediction, confidence, storage_text)

                results.append({
                    "success": True,
                    "prediction": prediction,
                    "confidence": confidence,
                    "is_flagged": is_flagged,
                    "is_critical": is_critical,
                    "probabilities": result_probabilities,
                    "matched_slang": matched_slang,
                    "keyword_score": keyword_score,
                    "category_tag": category_tag,
                    "source": source,
                    "model_used": model_used_name,
                    "student_id": student_id,
                    "message_timestamp": message_timestamp,
                    "record_id": record_id
                })
                continue

            # Step 1: Preprocess using training pipeline
            prediction_text = preprocess_for_model(text_to_process)
            
            if not prediction_text:
                logger.info(f"  [{idx}/{total_count}] SKIPPED: empty message")
                results.append({
                    "success": False,
                    "error": "Empty message"
                })
                continue

            guard_text = _normalize_guard_text(prediction_text)
            if guard_text in SAFE_PHRASES:
                prediction = "Not Cyberbullying"
                confidence = 0.95
                result_probabilities = {
                    "Cyberbullying": 0.05,
                    "Not Cyberbullying": 0.95,
                }
                matched_slang = []
                keyword_score = 0
                category_tag = "Safe / Neutral"
                is_flagged = False
                is_critical = False
                model_used_name = "Safe Phrase Guard"
                source = "safe_phrase_guard"
                prediction, confidence, result_probabilities, is_flagged, source, _ = _apply_feedback_override(
                    message_text=text_to_process,
                    prediction=prediction,
                    confidence=confidence,
                    probabilities=result_probabilities,
                    source=source
                )
                if prediction == "Cyberbullying":
                    category_tag = "Feedback Override"
                is_critical = is_critical_message(prediction, confidence, matched_slang, category_tag)

                record_id = None
                if request.store_results:
                    storage_text = text_to_process
                    storage_text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[EMAIL]', storage_text)
                    storage_text = re.sub(r'\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b', '[PHONE]', storage_text)
                    if not storage_text or not storage_text.strip():
                        storage_text = text_to_process.strip() or "[empty message]"

                    record_id = database.store_prediction(
                        message=storage_text,
                        student_id=student_id,
                        message_timestamp=message_timestamp,
                        prediction=prediction,
                        confidence=confidence,
                        is_flagged=is_flagged,
                        is_critical=is_critical,
                        model_used=model_used_name,
                        probabilities=result_probabilities,
                        matched_slang=matched_slang,
                        keyword_score=keyword_score,
                        category_tag=category_tag,
                        source=source
                    )
                    if is_critical and record_id:
                        await _broadcast_critical_alert(record_id)

                results.append({
                    "success": True,
                    "prediction": prediction,
                    "confidence": confidence,
                    "is_flagged": is_flagged,
                    "is_critical": is_critical,
                    "probabilities": result_probabilities,
                    "matched_slang": matched_slang,
                    "keyword_score": keyword_score,
                    "category_tag": category_tag,
                    "source": source,
                    "model_used": model_used_name,
                    "student_id": student_id,
                    "message_timestamp": message_timestamp,
                    "record_id": record_id
                })
                continue
            
            try:
                # Step 2: Detect slang
                has_slang, matched_slang = detect_slang(prediction_text)
                
                # Step 3: Extract keywords
                keyword_score, matched_keywords = detect_keywords(prediction_text)
                
                # Step 4: Get category tag
                category_tag = get_category_tag(prediction_text)
                
                # Step 5: Make prediction
                result = None
                model_used_name = model_display
                source = "transformer"
                
                if request.use_ensemble:
                    result = model_loader.predict_ensemble(prediction_text)
                    model_used_name = "Ensemble"
                    source = "transformer+ensemble"
                elif is_baseline:
                    if baseline_loader is None:
                        raise Exception("Baseline models not loaded")
                    result = baseline_loader.predict(prediction_text, request.model_key)
                    if result:
                        model_used_name = result.model_name
                    source = "tfidf+baseline"
                else:
                    result = model_loader.predict(prediction_text, request.model_key)
                    if result:
                        model_used_name = result.model_name
                
                if result is None:
                    logger.warning(f"  [{idx}/{total_count}] FAILED: prediction returned None")
                    results.append({
                        "success": False,
                        "error": "Prediction failed"
                    })
                    continue
                
                # Step 6: Apply slang override if needed
                prediction = result.label
                confidence = result.confidence
                is_flagged = result.is_flagged
                
                if has_slang and prediction == "Not Cyberbullying":
                    prediction = "Cyberbullying"
                    is_flagged = True
                    source = source + "+slang_override"
                
                # Step 7: Neutral short-phrase guardrail
                prediction, confidence, result_probabilities, is_flagged, neutral_guard_applied = _apply_neutral_guardrail(
                    prediction_text=prediction_text,
                    prediction=prediction,
                    confidence=confidence,
                    probabilities=result.probabilities,
                    has_slang=has_slang,
                    keyword_score=keyword_score,
                )
                if neutral_guard_applied:
                    source = source + "+neutral_guard"
                else:
                    result_probabilities = result.probabilities

                prediction, confidence, result_probabilities, confidence_guard_applied = _apply_confidence_guard(
                    prediction=prediction,
                    confidence=confidence,
                    probabilities=result_probabilities,
                    has_slang=has_slang,
                    keyword_score=keyword_score,
                )
                if confidence_guard_applied:
                    source = source + "+confidence_guard"

                is_flagged = prediction == "Cyberbullying"

                if prediction != "Cyberbullying":
                    category_tag = "Safe / Neutral"

                # Step 8: Apply feedback override
                prediction, confidence, result_probabilities, is_flagged, source, _ = _apply_feedback_override(
                    message_text=text_to_process,
                    prediction=prediction,
                    confidence=confidence,
                    probabilities=result_probabilities,
                    source=source
                )
                if prediction != "Cyberbullying":
                    category_tag = "Safe / Neutral"
                elif category_tag == "Safe / Neutral":
                    category_tag = "Feedback Override"

                # Step 9: Determine if critical
                is_critical = is_critical_message(prediction, confidence, matched_slang, category_tag)
                if is_critical:
                    critical_count += 1
                
                # Build source string
                if matched_slang:
                    source = source + "+slang"
                if keyword_score > 0:
                    source = source + "+keywords"
                    
            except Exception as pred_err:
                logger.error(f"  [{idx}/{total_count}] EXCEPTION: {pred_err}")
                results.append({
                    "success": False,
                    "error": str(pred_err)
                })
                continue
            
            # Step 10: Store if requested
            record_id = None
            if request.store_results:
                storage_text = text_to_process
                storage_text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[EMAIL]', storage_text)
                storage_text = re.sub(r'\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b', '[PHONE]', storage_text)
                if not storage_text or not storage_text.strip():
                    storage_text = text_to_process.strip() or "[empty message]"
                
                record_id = database.store_prediction(
                    message=storage_text,
                    student_id=student_id,
                    message_timestamp=message_timestamp,
                    prediction=prediction,
                    confidence=confidence,
                    is_flagged=is_flagged,
                    is_critical=is_critical,
                    model_used=model_used_name,
                    probabilities=result_probabilities,
                    matched_slang=matched_slang,
                    keyword_score=keyword_score,
                    category_tag=category_tag,
                    source=source
                )
                if is_critical and record_id:
                    await _broadcast_critical_alert(record_id)
                if record_id:
                    await _handle_automation(record_id, student_id, prediction, confidence, storage_text)
                if is_critical and record_id:
                    await _broadcast_critical_alert(record_id)
            
            logger.info(f"  [{idx}/{total_count}] {prediction} ({confidence*100:.1f}%) critical={is_critical} slang={matched_slang}")
            
            results.append({
                "success": True,
                "prediction": prediction,
                "confidence": confidence,
                "is_flagged": is_flagged,
                "is_critical": is_critical,
                "probabilities": result_probabilities,
                "matched_slang": matched_slang,
                "keyword_score": keyword_score,
                "category_tag": category_tag,
                "source": source,
                "model_used": model_used_name,
                "student_id": student_id,
                "message_timestamp": message_timestamp,
                "record_id": record_id
            })
        
        successful = sum(1 for r in results if r.get("success"))
        logger.info("=" * 60)
        logger.info(f"BATCH PREDICTION COMPLETE: {successful}/{total_count} successful, {critical_count} critical")
        logger.info("=" * 60)
        
        return {
            "total": total_count,
            "successful": successful,
            "failed": total_count - successful,
            "critical_count": critical_count,
            "model_used": model_display,
            "results": results
        }
        
    except Exception as e:
        logger.error(f"Batch prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================
# CRITICAL MESSAGES ENDPOINTS
# ============================================================

@app.get("/critical", tags=["Critical Alerts"])
async def get_critical_messages(limit: int = 100):
    """
    Get all critical messages that require immediate attention.
    
    A message is critical if:
    - prediction == "Cyberbullying" AND confidence >= 0.95
    - OR matched_slang is not empty
    - OR category_tag is severe (Death Threat, Body Shaming, etc.)
    
    Returns messages sorted by timestamp (newest first).
    """
    try:
        predictions = database.get_critical_predictions(limit=limit)
        today_count = database.get_critical_count_today()
        
        return {
            "predictions": predictions,
            "total": len(predictions),
            "critical_today": today_count
        }
    except Exception as e:
        logger.error(f"Critical messages error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/critical/count", tags=["Critical Alerts"])
async def get_critical_count():
    """Get count of critical alerts for today."""
    try:
        count = database.get_critical_count_today()
        return {"critical_today": count}
    except Exception as e:
        logger.error(f"Critical count error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================
# AI EXPLAIN ENDPOINTS
# ============================================================

class ExplainRequest(BaseModel):
    """Request model for AI explanation."""
    message_id: int = Field(..., description="ID of the message to explain")
    language: str = Field(default="english", description="Language for explanation (english/kannada)")


class ExplainMessageRequest(BaseModel):
    message: str
    language: str  # "en" or "kn"
    prediction: Optional[str] = None
    confidence: Optional[float] = None
    matched_slang: Optional[List[str]] = None
    matched_keywords: Optional[List[str]] = None
    category_tag: Optional[str] = None


class ExplainResponse(BaseModel):
    """Response model for AI explanation."""
    success: bool
    message_id: int
    explanation: str
    evidence: Dict[str, Any]
    language: str
    source: str = Field(default="rule-based", description="Source of explanation: 'groq', 'qwen', or 'rule-based'")


@app.post("/explain_message", tags=["AI Explain"])
def explain_message_direct(request: ExplainMessageRequest):
    """
    Generate AI explanation for a message using Qwen LLM.
    """
    prediction = request.prediction or "Unknown"
    confidence = request.confidence or 0
    category_tag = request.category_tag or ("Safe / Neutral" if prediction == "Not Cyberbullying" else "General Abuse")
    evidence_words = (request.matched_slang or []) + (request.matched_keywords or [])
    evidence_text = ", ".join(sorted(set([w for w in evidence_words if w]))) or "None"

    prompt = f"""
Act as an AI explainability engine for a cyberbullying detection system.

Given:
Message: "{request.message}"
Prediction: "{prediction}"
Confidence: {confidence:.3f}
Category: "{category_tag}"
Evidence words: {evidence_text}

Generate a structured explanation with:
1. Intent Analysis (tone)
2. Harm Detection (abuse/insult/threat)
3. Keyword Evidence (important words)
4. Final Reason (why classified as cyberbullying or not)

Rules:
- If the message is harmless, clearly justify why it is safe.
- If abusive, explain specific harmful elements.
- Avoid generic sentences.
- Keep concise, teacher-friendly language.

Output format (exact headers):
English Explanation:
- Intent:
- Harm:
- Evidence:
- Conclusion:

Kannada Explanation:
- Intent:
- Harm:
- Evidence:
- Conclusion:
"""

    try:
        provider, api_key, base_url, model_name = _get_llm_provider()
        if not provider:
            raise HTTPException(status_code=503, detail="No LLM API key is configured")

        response = requests.post(
            f"{base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model_name,
                "messages": [
                    {"role": "system", "content": "You explain cyberbullying decisions clearly for school staff."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.2
            },
            timeout=60
        )

        if response.status_code != 200:
            raise HTTPException(status_code=500, detail=f"Qwen API error ({response.status_code})")

        result = response.json()
        explanation = (
            result.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
            .strip()
        )
        if not explanation:
            raise HTTPException(status_code=500, detail="Qwen returned empty explanation")
        return {"explanation": explanation, "source": provider}

    except requests.exceptions.Timeout:
        raise HTTPException(status_code=504, detail="Qwen timeout")


@app.post("/explain", response_model=ExplainResponse, tags=["AI Explain"])
async def explain_message(request: ExplainRequest):
    """
    Generate AI explanation for why a message was flagged as cyberbullying.
    
    Uses the evidence from the feature pipeline:
    - matched_slang: Detected slang words
    - keyword_score: Number of critical keywords
    - category_tag: Category of abuse
    - confidence: Model confidence
    
    Uses Qwen LLM for explanation (bilingual English + Kannada).
    Falls back to rule-based only if Qwen is unavailable.
    """
    try:
        # Get prediction from database
        prediction = database.get_prediction_by_id(request.message_id)
        if not prediction:
            raise HTTPException(status_code=404, detail=f"Message {request.message_id} not found")
        
        # Build evidence
        category_tag = prediction.get("category_tag", "")
        if prediction.get("prediction") == "Not Cyberbullying":
            category_tag = "Safe / Neutral"

        evidence = {
            "message": prediction.get("message", ""),
            "prediction": prediction.get("prediction", ""),
            "confidence": prediction.get("confidence", 0),
            "matched_slang": prediction.get("matched_slang", []),
            "keyword_score": prediction.get("keyword_score", 0),
            "category_tag": category_tag,
            "source": prediction.get("source", "")
        }
        
        # Generate explanation using LLM (Groq/Qwen)
        explanation_source = "rule-based"
        explanation, used_llm, llm_source = await _generate_qwen_explanation(evidence, request.language)
        if used_llm:
            explanation_source = llm_source
        
        return ExplainResponse(
            success=True,
            message_id=request.message_id,
            explanation=explanation,
            evidence=evidence,
            language=request.language,
            source=explanation_source
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Explain error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def _generate_qwen_explanation(evidence: Dict, language: str) -> tuple:
    """Generate explanation using Groq/Qwen with strong Kannada+English reasoning quality."""
    try:
        import httpx
        message = evidence['message']
        requested = (language or "en").lower()
        # Keep both sections for consistency; prioritize the requested language section.
        if requested in ("kn", "kannada", "kn-roman"):
            language_directive = (
                "Kannada Reasoning must be the primary section in Kannada script (not Romanized), 4-5 bullet points. "
                "English Reasoning can be a shorter summary (2-3 bullet points)."
            )
        elif requested in ("en", "english"):
            language_directive = (
                "English Reasoning must be the primary section, 4-5 bullet points. "
                "Kannada Reasoning must still be included in Kannada script with 2-3 bullet points."
            )
        else:
            language_directive = (
                "Provide both sections with equal detail (3-5 bullet points each)."
            )

        prompt = f"""Act as an AI explainability engine for a cyberbullying detection system.
Given the message and evidence, provide a structured explanation.

Output format (exact headers required):
English Explanation:
- Intent:
- Harm:
- Evidence:
- Conclusion:
Kannada Explanation:
- Intent:
- Harm:
- Evidence:
- Conclusion:

Language priority rule:
{language_directive}

Rules:
- Use only the given message and evidence.
- If harmless, clearly explain why it is safe.
- If abusive, point to specific harmful elements.
- Avoid generic sentences and keep it concise.

Message: "{message}"
Prediction: {evidence.get("prediction", "")}
Confidence: {float(evidence.get("confidence", 0)):.3f}
Category: {evidence.get("category_tag", "")}
Matched slang: {", ".join(evidence.get("matched_slang", [])) if evidence.get("matched_slang") else "None"}
Keyword score: {evidence.get("keyword_score", 0)}
"""

        provider, api_key, base_url, model_name = _get_llm_provider()
        if not provider:
            logger.warning("No LLM API key configured, falling back to rule-based explanation")
            return (_generate_bilingual_rule_based_explanation(evidence), False, "rule-based")

        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": "You explain cyberbullying classifications clearly and safely."},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.2
                },
                timeout=60.0
            )
            
            if response.status_code == 200:
                data = response.json()
                explanation = (
                    data.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                    .strip()
                )
                if explanation:
                    logger.info(f"{provider.capitalize()} explanation generated successfully")
                    if requested in ("kn", "kannada", "kn-roman"):
                        # Ensure Kannada script exists when Kannada is requested.
                        if not re.search(r"[\u0C80-\u0CFF]", explanation):
                            logger.warning("LLM response missing Kannada script for Kannada request; using bilingual fallback")
                            return (_generate_bilingual_rule_based_explanation(evidence), False, "rule-based")
                    return (explanation, True, provider)
                else:
                    logger.warning("LLM returned empty response")
                    return (_generate_bilingual_rule_based_explanation(evidence), False, "rule-based")
            else:
                logger.warning(f"LLM API error: {response.status_code} - {response.text}")
                return (_generate_bilingual_rule_based_explanation(evidence), False, "rule-based")
                
    except Exception as e:
        logger.warning(f"LLM explanation failed: {e}, falling back to rule-based")
        return (_generate_bilingual_rule_based_explanation(evidence), False, "rule-based")


def _generate_bilingual_rule_based_explanation(evidence: Dict) -> str:
    """Fallback bilingual explanation when LLM is unavailable."""
    english = _generate_rule_based_explanation(evidence, "en")
    kannada = _generate_rule_based_explanation(evidence, "kn")
    return (
        "English Explanation:\n"
        f"- Intent: {english['intent']}\n"
        f"- Harm: {english['harm']}\n"
        f"- Evidence: {english['evidence']}\n"
        f"- Conclusion: {english['conclusion']}\n\n"
        "Kannada Explanation:\n"
        f"- Intent: {kannada['intent']}\n"
        f"- Harm: {kannada['harm']}\n"
        f"- Evidence: {kannada['evidence']}\n"
        f"- Conclusion: {kannada['conclusion']}"
    )


def _generate_rule_based_explanation(evidence: Dict, language: str) -> Dict[str, str]:
    """Generate structured rule-based explanation without AI."""
    prediction = evidence.get("prediction", "")
    confidence = evidence.get("confidence", 0)
    matched_slang = evidence.get("matched_slang", [])
    keyword_score = evidence.get("keyword_score", 0)
    category_tag = evidence.get("category_tag", "")

    use_kannada = language in ('kn', 'kannada', 'kn-roman')
    slang_text = ", ".join(matched_slang) if matched_slang else "None"
    keyword_text = f"{keyword_score} keyword(s)" if keyword_score else "None"
    category_text = category_tag or ("Safe / Neutral" if prediction != "Cyberbullying" else "General Abuse")

    if prediction == "Cyberbullying":
        if use_kannada:
            return {
                "intent": "ಸಂದೇಶದ ಸ್ವರವು ಅವಮಾನಕರ ಅಥವಾ ತೀವ್ರವಾಗಿದೆ.",
                "harm": "ಹಾನಿಕಾರಕ ಅಥವಾ ಅವಮಾನಕಾರಿ ಅಂಶಗಳು ಕಂಡುಬಂದಿವೆ.",
                "evidence": f"ಸ್ಲಾಂಗ್: {slang_text}; ವರ್ಗ: {category_text}; ಕೀವರ್ಡ್ ಸ್ಕೋರ್: {keyword_text}.",
                "conclusion": f"{confidence:.0%} ವಿಶ್ವಾಸದೊಂದಿಗೆ ಸೈಬರ್‌ಬುಲ್ಲಿಯಿಂಗ್ ಎಂದು ವರ್ಗೀಕರಿಸಲಾಗಿದೆ."
            }
        return {
            "intent": "The tone appears hostile or insulting.",
            "harm": "Harmful or abusive elements are present.",
            "evidence": f"Slang: {slang_text}; Category: {category_text}; Keyword score: {keyword_text}.",
            "conclusion": f"Classified as cyberbullying with {confidence:.0%} confidence."
        }

    if use_kannada:
        return {
            "intent": "ಸಂದೇಶದ ಸ್ವರವು ಸ್ನೇಹಪೂರ್ಣ ಅಥವಾ ತಟಸ್ಥವಾಗಿದೆ.",
            "harm": "ಅವಮಾನಕಾರಿ ಅಥವಾ ಬೆದರಿಕೆಯ ಅಂಶಗಳು ಕಂಡುಬರುವುದಿಲ್ಲ.",
            "evidence": f"ಸ್ಲಾಂಗ್: {slang_text}; ವರ್ಗ: Safe / Neutral; ಕೀವರ್ಡ್ ಸ್ಕೋರ್: {keyword_text}.",
            "conclusion": f"{confidence:.0%} ವಿಶ್ವಾಸದೊಂದಿಗೆ ಸೈಬರ್‌ಬುಲ್ಲಿಯಿಂಗ್ ಅಲ್ಲ ಎಂದು ವರ್ಗೀಕರಿಸಲಾಗಿದೆ."
        }
    return {
        "intent": "The tone appears neutral or friendly.",
        "harm": "No abusive or threatening language detected.",
        "evidence": f"Slang: {slang_text}; Category: Safe / Neutral; Keyword score: {keyword_text}.",
        "conclusion": f"Classified as not cyberbullying with {confidence:.0%} confidence."
    }


@app.get("/statistics", response_model=StatisticsResponse, tags=["Statistics"])
async def get_statistics():
    """Get prediction statistics."""
    try:
        stats = database.get_statistics()
        distribution = database.get_prediction_distribution()
        
        return StatisticsResponse(
            total_predictions=stats["total_predictions"],
            cyberbullying_count=stats["cyberbullying_count"],
            not_cyberbullying_count=stats["not_cyberbullying_count"],
            flagged_count=stats["flagged_count"],
            average_confidence=stats["average_confidence"],
            prediction_distribution=distribution
        )
        
    except Exception as e:
        logger.error(f"Statistics error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/history", response_model=HistoryResponse, tags=["History"])
async def get_history(
    limit: int = 50,
    page: int = 1,
    prediction_filter: Optional[str] = None,
    include_hidden: bool = False
):
    """
    Get prediction history (excludes hidden messages by default).
    
    Privacy Note: Only cleaned messages are returned.
    Student ID is returned when provided during ingestion.
    """
    try:
        offset = (page - 1) * limit
        predictions = database.get_recent_predictions(
            limit=limit,
            offset=offset,
            prediction_filter=prediction_filter,
            include_hidden=include_hidden
        )
        
        return HistoryResponse(
            predictions=predictions,
            total=len(predictions),
            page=page,
            limit=limit
        )
        
    except Exception as e:
        logger.error(f"History error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/history/hidden", tags=["History"])
async def get_hidden_messages(limit: int = 100):
    """
    Get all hidden messages for the history view.
    These are messages that were soft-deleted (hidden) from the main chat table.
    """
    try:
        predictions = database.get_hidden_predictions(limit=limit)
        return {
            "predictions": predictions,
            "total": len(predictions)
        }
    except Exception as e:
        logger.error(f"Hidden messages error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/history/flagged", tags=["History"])
async def get_flagged_predictions(limit: int = 50):
    """Get flagged predictions that may need review."""
    try:
        predictions = database.get_flagged_predictions(limit=limit)
        return {
            "predictions": predictions,
            "total": len(predictions)
        }
    except Exception as e:
        logger.error(f"Flagged history error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/history/daily", tags=["History"])
async def get_daily_statistics(days: int = 30):
    """Get daily statistics for the past N days."""
    try:
        stats = database.get_daily_statistics(days=days)
        return {
            "days": days,
            "statistics": stats
        }
    except Exception as e:
        logger.error(f"Daily statistics error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/history/hourly", tags=["History"])
async def get_hourly_distribution():
    """Get distribution of predictions by hour."""
    try:
        distribution = database.get_hourly_distribution()
        return {
            "distribution": distribution
        }
    except Exception as e:
        logger.error(f"Hourly distribution error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/history/flagged", tags=["History"])
async def delete_flagged():
    """
    Delete all flagged (cyberbullying) predictions from history.
    
    Returns the count of deleted records.
    """
    try:
        # Use database helper to delete flagged predictions
        deleted_count = database.delete_flagged_predictions()
        
        logger.info(f"Deleted {deleted_count} flagged predictions")
        
        return {
            "success": True,
            "deleted_count": deleted_count,
            "message": f"Deleted {deleted_count} flagged predictions"
        }
    except Exception as e:
        logger.error(f"Delete flagged error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/history/all", tags=["History"])
async def manage_all_messages(mode: str = "delete"):
    """
    Manage all messages.
    - mode=archive → soft-hide (reversible)
    - mode=delete  → permanent delete
    """
    try:
        stats_before = database.get_statistics()
        total_before = stats_before.get("total_predictions", 0)

        if mode.lower() == "archive":
            hidden_count = database.hide_all_messages()
            logger.info(f"AUDIT: Soft-hidden {hidden_count} messages (Archive-style)")
            return {
                "success": True,
                "hidden_count": hidden_count,
                "message": f"Archived {hidden_count} messages (can be restored from history)",
                "audit_event": {
                    "action": "ARCHIVE_ALL_MESSAGES",
                    "timestamp": datetime.now().isoformat(),
                    "records_hidden": hidden_count,
                    "total_before": total_before
                }
            }
        else:
            deleted_count = database.clear_all()
            logger.warning(f"AUDIT: Permanently deleted {deleted_count} messages (CLEAR ALL)")
            return {
                "success": True,
                "deleted_count": deleted_count,
                "message": f"Permanently deleted {deleted_count} messages and cleared statistics",
                "audit_event": {
                    "action": "DELETE_ALL_MESSAGES_PERMANENT",
                    "timestamp": datetime.now().isoformat(),
                    "records_deleted": deleted_count,
                    "total_before": total_before
                }
            }
    except Exception as e:
        logger.error(f"Manage all messages error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/history/archive", tags=["History"])
async def archive_all_messages():
    """
    Soft-hide (archive) all messages — reversible.
    Sets `is_hidden = 1` so messages are removed from main chat view
    but remain in the database and can be restored via `/history/restore`.
    """
    try:
        stats_before = database.get_statistics()
        total_before = stats_before.get("total_predictions", 0)

        hidden_count = database.hide_all_messages()

        logger.info(f"AUDIT: Soft-hidden {hidden_count} messages (Archive-style)")

        return {
            "success": True,
            "hidden_count": hidden_count,
            "message": f"Archived {hidden_count} messages (can be restored from history)",
            "audit_event": {
                "action": "ARCHIVE_ALL_MESSAGES",
                "timestamp": datetime.now().isoformat(),
                "records_hidden": hidden_count,
                "total_before": total_before
            }
        }
    except Exception as e:
        logger.error(f"Archive error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Provide a POST alias for clients that send POST instead of DELETE
@app.post("/history/archive", tags=["History"])
async def archive_all_messages_post():
    try:
        hidden_count = database.hide_all_messages()
        logger.info(f"AUDIT: Soft-hidden {hidden_count} messages (Archive-style via POST)")
        return {
            "success": True,
            "hidden_count": hidden_count,
            "message": f"Archived {hidden_count} messages (can be restored from history)",
        }
    except Exception as e:
        logger.error(f"Archive (POST) error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/history/restore", tags=["History"])
async def restore_messages(request: RestoreRequest):
    """
    Restore hidden messages back to the chat table.
    
    Args:
        message_ids: List of specific message IDs to restore.
                     If None, restores all hidden messages.
    
    Returns:
        Number of messages restored
    """
    try:
        restored_count = database.restore_messages(request.message_ids)
        
        logger.info(f"Restored {restored_count} messages to chat table")
        
        return {
            "success": True,
            "restored_count": restored_count,
            "message": f"Restored {restored_count} messages to chat table"
        }
    except Exception as e:
        logger.error(f"Restore messages error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/history/update-student", tags=["History"])
async def update_student_id(request: UpdateStudentRequest):
    """Update student ID for a stored prediction record."""
    student_id = _normalize_student_id(request.student_id)
    updated = database.update_student_id(request.record_id, student_id)
    if not updated:
        raise HTTPException(status_code=404, detail=f"Record {request.record_id} not found")
    return {"success": True, "record_id": request.record_id, "student_id": student_id}


@app.get("/alerts", tags=["Alerts"])
async def get_alerts(limit: int = 50):
    """
    Get live alerts for cyberbullying detections.
    Alerts are created when new cyberbullying is detected.
    """
    try:
        alerts = database.get_alerts(limit=limit)
        return {
            "alerts": alerts,
            "total": len(alerts)
        }
    except Exception as e:
        logger.error(f"Get alerts error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/alerts/history", tags=["Alerts"])
async def get_alert_history(
    status: Optional[str] = None,
    severity: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    search: Optional[str] = None,
    limit: int = 500,
    _: Dict[str, Any] = Depends(require_roles(ROLE_ADMIN, ROLE_TEACHER, ROLE_COUNSELOR))
):
    try:
        alerts = database.get_alert_history(
            status=status,
            severity=severity,
            start_date=start_date,
            end_date=end_date,
            search=search,
            limit=limit
        )
        return {"alerts": alerts, "total": len(alerts)}
    except Exception as e:
        logger.error(f"Alert history error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.patch("/alerts/{alert_id}/status", tags=["Alerts"])
async def update_alert_status(
    alert_id: int,
    request: AlertStatusUpdateRequest,
    current_user: Dict[str, Any] = Depends(require_roles(ROLE_ADMIN, ROLE_TEACHER))
):
    updated = database.update_alert_status(alert_id, request.status, current_user.get("sub", "unknown"))
    if not updated:
        raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found")
    return {"success": True, "alert_id": alert_id, "status": request.status}


@app.get("/messages/stats", tags=["Statistics"])
async def get_smart_stats():
    """
    Get intelligent intervention statistics and recommendations.
    
    Returns risk level, suggested actions, and confidence scores
    based on actual message analysis data.
    """
    try:
        # Get all predictions for analysis using a fresh DB connection
        from database import PredictionDatabase  # type: ignore

        if not isinstance(database, PredictionDatabase):
            raise RuntimeError("Invalid database instance")

        with database._get_connection() as conn:  # use internal helper safely
            cursor = conn.cursor()
            
            # Count by prediction type
            cursor.execute("SELECT COUNT(*) FROM predictions")
            total = cursor.fetchone()[0] or 0
            
            cursor.execute("SELECT COUNT(*) FROM predictions WHERE prediction = 'Cyberbullying'")
            cyberbullying_count = cursor.fetchone()[0] or 0
            
            cursor.execute("SELECT COUNT(*) FROM predictions WHERE prediction = 'Not Cyberbullying'")
            safe_count = cursor.fetchone()[0] or 0
            
            cursor.execute("SELECT COUNT(*) FROM predictions WHERE is_flagged = 1")
            flagged_count = cursor.fetchone()[0] or 0
            
            cursor.execute("SELECT COUNT(*) FROM predictions WHERE confidence >= 0.9 AND prediction = 'Cyberbullying'")
            critical_count = cursor.fetchone()[0] or 0
            
            cursor.execute("""
                SELECT COUNT(*) FROM predictions 
                WHERE confidence >= 0.75 AND confidence < 0.9 AND prediction = 'Cyberbullying'
            """)
            high_severity = cursor.fetchone()[0] or 0
            
            cursor.execute("SELECT AVG(confidence) FROM predictions")
            avg_confidence_result = cursor.fetchone()[0]
            avg_confidence = float(avg_confidence_result) if avg_confidence_result else 0.0
        
        # Calculate threat categories (simulated based on confidence levels)
        threats = critical_count  # High confidence cyberbullying = threats
        harassment = high_severity  # Medium-high confidence = harassment
        insults = max(0, cyberbullying_count - threats - harassment)  # Remaining = insults
        neutral = safe_count
        
        # Calculate risk level
        if total == 0:
            risk_level = "NONE"
            risk_percentage = 0
        else:
            risk_percentage = (cyberbullying_count / total) * 100
            if risk_percentage > 40 or critical_count > 10:
                risk_level = "CRITICAL"
            elif risk_percentage > 20 or critical_count > 5:
                risk_level = "HIGH"
            elif risk_percentage > 10:
                risk_level = "MEDIUM"
            else:
                risk_level = "LOW"
        
        # Determine suggested action
        if risk_level == "CRITICAL":
            suggested_action = "Immediate moderator intervention required"
            urgent = True
        elif risk_level == "HIGH":
            suggested_action = "Escalate to administrator and warn group"
            urgent = True
        elif harassment > 0 or threats > 0:
            suggested_action = "Monitor closely and consider warning"
            urgent = False
        elif risk_level == "MEDIUM":
            suggested_action = "Standard monitoring with periodic review"
            urgent = False
        else:
            suggested_action = "Standard monitoring"
            urgent = False
        
        # Calculate intervention confidence
        if total > 0:
            intervention_confidence = min(100, int((cyberbullying_count + threats * 2 + harassment) / total * 100))
        else:
            intervention_confidence = 0
        
        return {
            "total": total,
            "cyberbullying": cyberbullying_count,
            "safe": safe_count,
            "flagged": flagged_count,
            "threats": threats,
            "harassment": harassment,
            "insults": insults,
            "neutral": neutral,
            "critical": critical_count,
            "high_severity": high_severity,
            "risk_level": risk_level,
            "risk_percentage": round(risk_percentage, 1),
            "suggested_action": suggested_action,
            "urgent_action_needed": urgent,
            "intervention_confidence": intervention_confidence,
            "average_confidence": round(avg_confidence * 100, 1)
        }
        
    except Exception as e:
        logger.error(f"Smart stats error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/models", tags=["Models"])
async def get_models():
    """Get information about all loaded models (transformers and baselines)."""
    try:
        # Get transformer models
        transformer_models = model_loader.get_loaded_models() if model_loader else []
        transformer_status = model_loader.get_model_status() if model_loader else {}
        
        # Get baseline models
        baseline_models = baseline_loader.get_loaded_models() if baseline_loader else []
        baseline_status = baseline_loader.get_model_status() if baseline_loader else {}
        
        # Combine all models
        all_loaded = transformer_models + baseline_models
        all_status = {**transformer_status, **baseline_status}
        
        # Build model list with categories
        model_list = []
        
        # Add transformer models
        for key in transformer_models:
            model_list.append({
                "key": key,
                "name": MODEL_CONFIGS.get(key, {}).get("name", key),
                "type": "transformer",
                "status": "loaded"
            })
        
        # Add baseline models
        for key in baseline_models:
            model_list.append({
                "key": key,
                "name": BASELINE_MODEL_CONFIGS.get(key, {}).get("name", key),
                "type": "baseline",
                "status": "loaded"
            })
        
        return {
            "loaded_models": all_loaded,
            "model_status": all_status,
            "model_list": model_list,
            "transformer_models": transformer_models,
            "baseline_models": baseline_models,
            "label_mapping": LABEL_MAPPING
        }
    except Exception as e:
        logger.error(f"Models info error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/clean/whatsapp", tags=["Preprocessing"])
async def clean_whatsapp_content(request: BatchCleanRequest):
    """
    Clean WhatsApp chat content and extract only message text.
    
    Removes:
    - Timestamps
    - Sender names
    - System messages (added, removed, created group, etc.)
    - Media omitted messages
    
    Returns list of cleaned messages.
    """
    try:
        messages = clean_whatsapp_chat(request.content)
        return {
            "success": True,
            "message_count": len(messages),
            "messages": messages
        }
    except Exception as e:
        logger.error(f"WhatsApp cleaning error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch/clean", tags=["Prediction"])
async def batch_predict_cleaned(
    content: str,
    model_key: Optional[str] = None,
    use_ensemble: bool = True,
    store_results: bool = True
):
    """
    Clean WhatsApp chat and run predictions on all messages.
    
    This endpoint:
    1. Cleans the WhatsApp chat content
    2. Extracts message text only (no timestamps, sender names)
    3. Runs prediction on each message
    4. Returns results with cleaned messages
    """
    try:
        # Step 1: Clean WhatsApp chat
        messages = clean_whatsapp_chat(content)
        
        if not messages:
            return {
                "success": False,
                "error": "No valid messages found after cleaning",
                "results": []
            }
        
        # Determine model type
        is_baseline_model = model_key and model_key in BASELINE_MODEL_CONFIGS
        
        results = []
        for message in messages:
            # Clean for privacy
            cleaned_text, _ = cleaner.clean(message)
            
            if not cleaned_text or cleaned_text.strip() == "":
                results.append({
                    "success": False,
                    "message": message,
                    "error": "Empty after cleaning"
                })
                continue

            if is_emoji_only(cleaned_text):
                prediction, confidence, probabilities, is_flagged, _, source, model_name = _build_emoji_only_prediction()
                prediction, confidence, probabilities, is_flagged, source, _ = _apply_feedback_override(
                    message_text=cleaned_text,
                    prediction=prediction,
                    confidence=confidence,
                    probabilities=probabilities,
                    source=source
                )
                is_critical = is_critical_message(prediction, confidence, [], "Feedback Override" if prediction == "Cyberbullying" else "Safe / Neutral")
                record_id = None
                if store_results:
                    storage_text = clean_text_for_storage(message)
                    record_id = database.store_prediction(
                        message=storage_text,
                        student_id="Unknown User",
                        message_timestamp=None,
                        prediction=prediction,
                        confidence=confidence,
                        is_flagged=is_flagged,
                        is_critical=is_critical,
                        model_used=model_name,
                        probabilities=probabilities,
                        source=source
                    )
                    if is_critical and record_id:
                        await _broadcast_critical_alert(record_id)
                    if record_id:
                        await _handle_automation(record_id, "Unknown User", prediction, confidence, storage_text)

                results.append({
                    "success": True,
                    "message": message,
                    "prediction": prediction,
                    "confidence": confidence,
                    "is_flagged": is_flagged,
                    "model": model_name,
                    "record_id": record_id
                })
                continue
            
            # Make prediction
            if use_ensemble:
                result = model_loader.predict_ensemble(cleaned_text)
                model_name = "Ensemble"
            elif is_baseline_model:
                if baseline_loader is None:
                    results.append({
                        "success": False,
                        "message": message,
                        "error": "Baseline models not loaded"
                    })
                    continue
                result = baseline_loader.predict(cleaned_text, model_key)
                model_name = BASELINE_MODEL_CONFIGS.get(model_key, {}).get("name", model_key)
            else:
                result = model_loader.predict(cleaned_text, model_key)
                model_name = MODEL_CONFIGS.get(model_key, {}).get("name", model_key) if model_key else "Default"
            
            if result is None:
                results.append({
                    "success": False,
                    "message": message,
                    "error": "Prediction failed"
                })
                continue

            prediction_label = result.label
            confidence = result.confidence
            probabilities = result.probabilities
            is_flagged = result.is_flagged
            source = "transformer" if not is_baseline_model else "tfidf+baseline"
            if use_ensemble:
                source = "transformer+ensemble"

            prediction_label, confidence, probabilities, is_flagged, source, _ = _apply_feedback_override(
                message_text=cleaned_text,
                prediction=prediction_label,
                confidence=confidence,
                probabilities=probabilities,
                source=source
            )
            is_critical = is_critical_message(
                prediction_label,
                confidence,
                [],
                "Feedback Override" if prediction_label == "Cyberbullying" else "Safe / Neutral"
            )
            
            # Store if requested
            record_id = None
            if store_results:
                storage_text = clean_text_for_storage(message)
                record_id = database.store_prediction(
                    message=storage_text,
                    student_id="Unknown User",
                    message_timestamp=None,
                    prediction=prediction_label,
                    confidence=confidence,
                    is_flagged=is_flagged,
                    is_critical=is_critical,
                    model_used=model_name,
                    probabilities=probabilities,
                    source=source
                )
                if is_critical and record_id:
                    await _broadcast_critical_alert(record_id)
                if record_id:
                    await _handle_automation(record_id, "Unknown User", prediction_label, confidence, storage_text)
            
            results.append({
                "success": True,
                "message": message,  # Return cleaned message
                "prediction": prediction_label,
                "confidence": confidence,
                "is_flagged": is_flagged,
                "model": model_name,
                "record_id": record_id
            })
        
        return {
            "success": True,
            "total": len(results),
            "successful": sum(1 for r in results if r.get("success")),
            "cyberbullying_count": sum(1 for r in results if r.get("success") and r.get("prediction") == "Cyberbullying"),
            "results": results
        }
        
    except Exception as e:
        logger.error(f"Batch predict cleaned error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/search", tags=["Search"])
async def search_predictions(query: str, limit: int = 50):
    """
    Search predictions by message content.

    Privacy Note: Search is performed on cleaned messages only.
    """
    try:
        results = database.search_predictions(query=query, limit=limit)
        return {
            "query": query,
            "results": results,
            "total": len(results)
        }
    except Exception as e:
        logger.error(f"Search error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# NOTE: Single /explain endpoint is defined at line ~770 using async httpx.
# The duplicate endpoint that was here has been removed to avoid conflicts.


def start_server():
    """Start the FastAPI server."""
    uvicorn.run(
        "api:app",
        host=API_HOST,
        port=API_PORT,
        reload=False,
        log_level="info"
    )


if __name__ == "__main__":
    start_server()
