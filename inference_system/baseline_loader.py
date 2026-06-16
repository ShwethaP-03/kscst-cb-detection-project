"""
Baseline Model Loader Module
Loads traditional ML models (Logistic Regression, SVM, Random Forest) and TF-IDF vectorizer.
These models are loaded as singletons and reused across requests.
"""

import joblib
import numpy as np
from typing import Dict, List, Optional, Any
import logging
from pathlib import Path
from dataclasses import dataclass
from enum import Enum

from config import BASELINE_MODEL_CONFIGS, LABEL_MAPPING, CONFIDENCE_THRESHOLD

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BaselineModelStatus(Enum):
    """Model loading status."""
    NOT_LOADED = "not_loaded"
    LOADING = "loading"
    LOADED = "loaded"
    ERROR = "error"


@dataclass
class BaselinePredictionResult:
    """Container for baseline model prediction results."""
    label: str
    confidence: float
    probabilities: Dict[str, float]
    model_name: str
    is_flagged: bool
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "label": self.label,
            "confidence": self.confidence,
            "probabilities": self.probabilities,
            "model_name": self.model_name,
            "is_flagged": self.is_flagged
        }


class BaselineModelWrapper:
    """Wrapper for a single baseline model with TF-IDF vectorizer."""
    
    def __init__(self, model_key: str, config: Dict, vectorizer):
        self.model_key = model_key
        self.config = config
        self.model = None
        self.vectorizer = vectorizer
        self.status = BaselineModelStatus.NOT_LOADED
        self.error_message: Optional[str] = None
        self.class_to_label: Dict[int, str] = dict(LABEL_MAPPING)
    
    def load(self) -> bool:
        """Load the model."""
        try:
            self.status = BaselineModelStatus.LOADING
            model_path = self.config["path"]
            
            if not Path(model_path).exists():
                raise FileNotFoundError(f"Model path not found: {model_path}")
            
            logger.info(f"Loading baseline model {self.model_key} from {model_path}")
            
            # Load model using joblib
            self.model = joblib.load(str(model_path))

            # Auto-detect class direction to handle swapped label encodings.
            self._auto_detect_label_mapping()
            
            self.status = BaselineModelStatus.LOADED
            logger.info(f"Baseline model {self.model_key} loaded successfully")
            return True
            
        except Exception as e:
            self.status = BaselineModelStatus.ERROR
            self.error_message = str(e)
            logger.error(f"Failed to load baseline model {self.model_key}: {e}")
            return False

    def _predict_raw_probs(self, text: str) -> np.ndarray:
        """Return raw probability vector in model class order."""
        text_vectorized = self.vectorizer.transform([text])
        prediction = self.model.predict(text_vectorized)[0]

        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(text_vectorized)[0]
        elif hasattr(self.model, "decision_function"):
            decision = self.model.decision_function(text_vectorized)[0]
            prob = 1 / (1 + np.exp(-decision))
            probs = np.array([1 - prob, prob]) if prediction == 1 else np.array([prob, 1 - prob])
        else:
            probs = np.array([1.0, 0.0]) if prediction == 0 else np.array([0.0, 1.0])

        return probs

    def _auto_detect_label_mapping(self):
        """Infer whether baseline class indices are swapped and adjust labels."""
        if self.model is None:
            return

        neutral_probes = [
            "hello",
            "good morning",
            "how are you",
            "uta aytha",
            "oota aytha",
        ]
        abusive_probes = [
            "you are stupid",
            "you are worthless",
            "i will kill you",
            "you are ugly",
        ]

        try:
            neutral_idx0 = [float(self._predict_raw_probs(t)[0]) for t in neutral_probes]
            abusive_idx0 = [float(self._predict_raw_probs(t)[0]) for t in abusive_probes]

            neutral_mean = float(np.mean(neutral_idx0))
            abusive_mean = float(np.mean(abusive_idx0))

            if neutral_mean > abusive_mean:
                self.class_to_label = {
                    0: LABEL_MAPPING.get(1, "Not Cyberbullying"),
                    1: LABEL_MAPPING.get(0, "Cyberbullying"),
                }
                logger.warning(
                    f"Auto-corrected class mapping for baseline {self.model_key}: "
                    f"class 0 -> {self.class_to_label[0]}, class 1 -> {self.class_to_label[1]}"
                )
            else:
                self.class_to_label = dict(LABEL_MAPPING)
        except Exception as e:
            logger.warning(f"Label mapping auto-detection skipped for baseline {self.model_key}: {e}")
    
    def predict(self, text: str) -> Optional[BaselinePredictionResult]:
        """Make prediction on text."""
        if self.status != BaselineModelStatus.LOADED:
            logger.error(f"Baseline model {self.model_key} is not loaded")
            return None
        
        try:
            probs = self._predict_raw_probs(text)
            predicted_class = int(np.argmax(probs))
            confidence = float(probs[predicted_class])
            predicted_label = self.class_to_label.get(predicted_class, f"Class_{predicted_class}")
            
            # Create probability dict
            prob_dict = {
                self.class_to_label.get(i, f"Class_{i}"): float(probs[i])
                for i in range(len(probs))
            }
            
            return BaselinePredictionResult(
                label=predicted_label,
                confidence=confidence,
                probabilities=prob_dict,
                model_name=self.config["name"],
                is_flagged=confidence >= CONFIDENCE_THRESHOLD and predicted_label == "Cyberbullying"
            )
            
        except Exception as e:
            logger.error(f"Prediction error for baseline model {self.model_key}: {e}")
            return None
    
    def predict_batch(self, texts: List[str]) -> List[Optional[BaselinePredictionResult]]:
        """Make predictions on multiple texts."""
        results = []
        for text in texts:
            results.append(self.predict(text))
        return results
    
    def unload(self):
        """Unload the model to free memory."""
        if self.model is not None:
            del self.model
            self.model = None
        self.status = BaselineModelStatus.NOT_LOADED
        logger.info(f"Baseline model {self.model_key} unloaded")


class BaselineModelLoader:
    """
    Singleton class to load and manage all baseline models.
    Models are loaded once and reused across requests.
    """
    
    _instance = None
    _initialized = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if BaselineModelLoader._initialized:
            return
        
        self.models: Dict[str, BaselineModelWrapper] = {}
        self.vectorizer = None
        self._load_vectorizer()
        self._load_all_models()
        BaselineModelLoader._initialized = True
    
    def _load_vectorizer(self):
        """Load the TF-IDF vectorizer."""
        try:
            from config import TFIDF_VECTORIZER_PATH
            if not Path(TFIDF_VECTORIZER_PATH).exists():
                logger.error(f"TF-IDF vectorizer not found at {TFIDF_VECTORIZER_PATH}")
                return
            
            self.vectorizer = joblib.load(str(TFIDF_VECTORIZER_PATH))
            logger.info("TF-IDF vectorizer loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load TF-IDF vectorizer: {e}")

    def _load_vectorizer_for_model(self, config: Dict):
        """Load TF-IDF vectorizer for a specific model, with fallback to global path."""
        try:
            vectorizer_path = config.get("vectorizer_path")
            if vectorizer_path and Path(vectorizer_path).exists():
                return joblib.load(str(vectorizer_path))

            from config import TFIDF_VECTORIZER_PATH
            if Path(TFIDF_VECTORIZER_PATH).exists():
                return joblib.load(str(TFIDF_VECTORIZER_PATH))

            logger.error(
                f"No TF-IDF vectorizer found for model config. Checked: {vectorizer_path}, {TFIDF_VECTORIZER_PATH}"
            )
            return None
        except Exception as e:
            logger.error(f"Failed to load model-specific TF-IDF vectorizer: {e}")
            return None
    
    def _load_all_models(self):
        """Load all configured baseline models."""
        logger.info("Initializing BaselineModelLoader")
        
        for model_key, config in BASELINE_MODEL_CONFIGS.items():
            model_vectorizer = self._load_vectorizer_for_model(config) or self.vectorizer
            if model_vectorizer is None:
                logger.warning(f"Skipping baseline model {model_key} (missing TF-IDF vectorizer)")
                continue

            wrapper = BaselineModelWrapper(model_key, config, model_vectorizer)
            if wrapper.load():
                self.models[model_key] = wrapper
            else:
                logger.warning(f"Skipping baseline model {model_key} due to loading error")
    
    def get_loaded_models(self) -> List[str]:
        """Get list of successfully loaded models."""
        return [
            key for key, wrapper in self.models.items()
            if wrapper.status == BaselineModelStatus.LOADED
        ]
    
    def get_model_status(self) -> Dict[str, Dict]:
        """Get status of all models."""
        return {
            key: {
                "name": wrapper.config["name"],
                "status": wrapper.status.value,
                "error": wrapper.error_message
            }
            for key, wrapper in self.models.items()
        }
    
    def predict(self, text: str, model_key: str) -> Optional[BaselinePredictionResult]:
        """
        Make prediction using a specific baseline model.
        
        Args:
            text: Text to classify
            model_key: Specific model to use
            
        Returns:
            BaselinePredictionResult or None if prediction fails
        """
        if model_key in self.models:
            return self.models[model_key].predict(text)
        else:
            logger.error(f"Baseline model {model_key} not found")
            return None
    
    def predict_batch(self, texts: List[str], model_key: str) -> List[Optional[BaselinePredictionResult]]:
        """
        Make predictions on multiple texts using a specific baseline model.
        
        Args:
            texts: List of texts to classify
            model_key: Specific model to use
            
        Returns:
            List of BaselinePredictionResult or None for each text
        """
        if model_key in self.models:
            return self.models[model_key].predict_batch(texts)
        else:
            logger.error(f"Baseline model {model_key} not found")
            return [None] * len(texts)
    
    def unload_all(self):
        """Unload all models to free memory."""
        for wrapper in self.models.values():
            wrapper.unload()
        self.models.clear()
        if self.vectorizer is not None:
            del self.vectorizer
            self.vectorizer = None
        logger.info("All baseline models unloaded")


# Singleton instance
_baseline_loader: Optional[BaselineModelLoader] = None


def get_baseline_loader() -> BaselineModelLoader:
    """Get the singleton BaselineModelLoader instance."""
    global _baseline_loader
    if _baseline_loader is None:
        _baseline_loader = BaselineModelLoader()
    return _baseline_loader


def predict_baseline(model_name: str, message_list: List[str]) -> List[Optional[Dict]]:
    """
    Convenience function to make predictions using a baseline model.
    
    Args:
        model_name: Name of the baseline model to use
        message_list: List of messages to classify
        
    Returns:
        List of prediction results as dictionaries
    """
    loader = get_baseline_loader()
    results = loader.predict_batch(message_list, model_name)
    return [r.to_dict() if r else None for r in results]


if __name__ == "__main__":
    # Test the baseline model loader
    print("Testing Baseline Model Loader...")
    
    loader = get_baseline_loader()
    
    print("\nLoaded Baseline Models:")
    for model_key, status in loader.get_model_status().items():
        print(f"  {model_key}: {status}")
    
    test_text = "You are so stupid and ugly"
    
    print(f"\nTesting with text: '{test_text}'")
    
    for model_key in loader.get_loaded_models():
        result = loader.predict(test_text, model_key)
        if result:
            print(f"\n{model_key} Prediction:")
            print(f"  Label: {result.label}")
            print(f"  Confidence: {result.confidence:.4f}")
