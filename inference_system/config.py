"""
Configuration settings for the inference system.
Privacy by design - centralized configuration.

This configuration ensures inference uses the SAME feature pipeline as training:
- Slang detection (matched_slang)
- Keyword features
- TF-IDF vectorization
- Transformer embeddings
"""

import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent.parent
MODELS_DIR = BASE_DIR / "trained_models"
MODEL_ARTIFACTS_DIR = MODELS_DIR / "saved-models-kaggle-singlemodel-updated-unzipped"

def _first_existing_path(*candidates: Path) -> Path:
    """Return the first existing path, or the first candidate if none exist yet."""
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


# Slang dictionary and review database paths
SLANG_DICT_PATH = _first_existing_path(
    MODELS_DIR / "slang_dict.json",
    MODEL_ARTIFACTS_DIR / "slang_dict.json",
)
REVIEW_DB_PATH = _first_existing_path(
    MODELS_DIR / "REVIEW_DB.csv",
    MODEL_ARTIFACTS_DIR / "REVIEW_DB.csv",
)

# Critical keywords for severity detection
CRITICAL_KEYWORDS = [
    # Death/Violence related
    "kill", "die", "death", "murder", "suicide", "end life", "k1ll", "d1e",
    # Body shaming
    "fat", "ugly", "face", "body", "vomit", "disgusting", "hideous", "obese",
    # Mental health abuse
    "psycho", "mad", "crazy", "mental", "retard", "insane", "lunatic",
    # General abuse
    "idiot", "stupid", "fool", "trash", "worthless", "loser", "pathetic",
]

# Qwen API configuration for AI Explain feature (OpenAI-compatible endpoint)
# Example (PowerShell):
#   $env:QWEN_API_KEY = "your-key"
#   $env:QWEN_MODEL = "qwen-plus"
#   $env:QWEN_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
QWEN_API_KEY = os.environ.get("QWEN_API_KEY", "")
QWEN_MODEL = os.environ.get("QWEN_MODEL", "qwen-plus")
QWEN_BASE_URL = os.environ.get("QWEN_BASE_URL", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1")

# Groq API configuration (OpenAI-compatible endpoint)
# Example (PowerShell):
#   $env:GROQ_API_KEY = "your-key"
#   $env:GROQ_MODEL = "llama3-70b-8192"
#   $env:GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama3-70b-8192")
GROQ_BASE_URL = os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1")

# Confidence thresholds
CONFIDENCE_THRESHOLD = 0.7
CRITICAL_CONFIDENCE_THRESHOLD = 0.95

# Transformer Model configurations
MODEL_CONFIGS = {
    "deberta_v3_base": {
        "path": MODEL_ARTIFACTS_DIR / "deberta_v3" / "deberta_v3_base_model",
        "name": "DeBERTa V3 Base",
        "max_length": 48,
    },
    "roberta_base": {
        "path": MODEL_ARTIFACTS_DIR / "roberta_base" / "roberta_base_model",
        "name": "RoBERTa Base (Best Accuracy)",
        "max_length": 48,
    },
    "xlm_roberta": {
        "path": MODEL_ARTIFACTS_DIR / "xml_roberta" / "xlm_roberta_model",
        "name": "XLM-RoBERTa (Multilingual)",
        "max_length": 48,
    },
}

# Baseline Model configurations
BASELINE_MODEL_CONFIGS = {
    "logistic_regression": {
        "path": MODEL_ARTIFACTS_DIR / "logistic" / "logistic_regression_model" / "logistic_regression.pkl",
        "vectorizer_path": MODEL_ARTIFACTS_DIR / "logistic" / "logistic_regression_model" / "tfidf_vectorizer.pkl",
        "name": "Logistic Regression (Baseline)",
    },
    "svm": {
        "path": MODEL_ARTIFACTS_DIR / "svm" / "svm_model" / "svm_calibrated.pkl",
        "vectorizer_path": MODEL_ARTIFACTS_DIR / "svm" / "svm_model" / "tfidf_vectorizer.pkl",
        "name": "SVM (Baseline)",
    },
    "random_forest": {
        "path": MODEL_ARTIFACTS_DIR / "random" / "random_forest_model" / "random_forest.pkl",
        "vectorizer_path": MODEL_ARTIFACTS_DIR / "random" / "random_forest_model" / "tfidf_vectorizer.pkl",
        "name": "Random Forest (Baseline)",
    },
}

# Default TF-IDF Vectorizer path fallback (used if model-specific path is not set)
TFIDF_VECTORIZER_PATH = (
    MODEL_ARTIFACTS_DIR / "logistic" / "logistic_regression_model" / "tfidf_vectorizer.pkl"
)

# All available models (for API endpoints)
ALL_MODEL_CONFIGS = {
    **MODEL_CONFIGS,
    **BASELINE_MODEL_CONFIGS,
}

# Database configuration
DATABASE_PATH = BASE_DIR / "inference_system" / "predictions.db"

# API configuration
API_HOST = "127.0.0.1"
API_PORT = int(os.environ.get("API_PORT", "8001"))

# Streamlit configuration
STREAMLIT_PORT = 8501

# Privacy settings - fields that should NEVER be stored or displayed
PRIVACY_SENSITIVE_FIELDS = [
    "sender_name",
    "sender_email",
    "recipient_name",
    "recipient_email",
    "date",
    "time",
    "ip_address",
    "phone_number",
]

# Label mapping (based on training config)
# Classes: ["cyberbullying", "not_cyberbullying"]
LABEL_MAPPING = {
    0: "Cyberbullying",
    1: "Not Cyberbullying"
}
