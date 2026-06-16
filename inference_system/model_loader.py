"""
Model Loader Module
Loads all model checkpoints once and provides prediction functionality.
Models are loaded as singletons and reused across requests.
"""

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from typing import Dict, List, Optional, Tuple, Any
import logging
from pathlib import Path
import json
import numpy as np
from dataclasses import dataclass
from enum import Enum
import re

from config import MODEL_CONFIGS, LABEL_MAPPING, CONFIDENCE_THRESHOLD

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelStatus(Enum):
    """Model loading status."""
    NOT_LOADED = "not_loaded"
    LOADING = "loading"
    LOADED = "loaded"
    ERROR = "error"


@dataclass
class PredictionResult:
    """Container for prediction results."""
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


@dataclass
class EnsemblePredictionResult:
    """Container for ensemble prediction results."""
    label: str
    confidence: float
    probabilities: Dict[str, float]
    individual_predictions: List[PredictionResult]
    is_flagged: bool
    voting_agreement: float
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "label": self.label,
            "confidence": self.confidence,
            "probabilities": self.probabilities,
            "individual_predictions": [p.to_dict() for p in self.individual_predictions],
            "is_flagged": self.is_flagged,
            "voting_agreement": self.voting_agreement
        }


class ModelWrapper:
    """Wrapper for a single model with tokenizer."""
    
    def __init__(self, model_key: str, config: Dict):
        self.model_key = model_key
        self.config = config
        self.model: Optional[AutoModelForSequenceClassification] = None
        self.tokenizer: Optional[AutoTokenizer] = None
        self.status = ModelStatus.NOT_LOADED
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.error_message: Optional[str] = None
        self.class_to_label: Dict[int, str] = dict(LABEL_MAPPING)
    
    def load(self) -> bool:
        """Load the model and tokenizer."""
        try:
            self.status = ModelStatus.LOADING
            model_path = self.config["path"]
            
            if not Path(model_path).exists():
                raise FileNotFoundError(f"Model path not found: {model_path}")
            
            logger.info(f"Loading model {self.model_key} from {model_path}")
            
            # Load tokenizer
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(str(model_path))
            except AttributeError as tokenizer_error:
                # Some exported tokenizer configs may include `extra_special_tokens`
                # as a list instead of dict; retry with a safe override.
                if "list' object has no attribute 'keys" in str(tokenizer_error):
                    self.tokenizer = AutoTokenizer.from_pretrained(
                        str(model_path),
                        extra_special_tokens={}
                    )
                else:
                    raise
            
            # Load model
            self.model = AutoModelForSequenceClassification.from_pretrained(
                str(model_path),
                dtype=torch.float32
            )
            
            # Move to device and set to eval mode
            self.model.to(self.device)
            self.model.eval()

            # Auto-detect class direction to handle swapped label encodings in artifacts.
            self._auto_detect_label_mapping()
            
            self.status = ModelStatus.LOADED
            logger.info(f"Model {self.model_key} loaded successfully on {self.device}")
            return True
            
        except Exception as e:
            self.status = ModelStatus.ERROR
            self.error_message = str(e)
            logger.error(f"Failed to load model {self.model_key}: {e}")
            return False

    def _predict_raw_probs(self, text: str) -> np.ndarray:
        """Get raw class probabilities from the underlying model."""
        cleaned_text = clean_message(text)
        inputs = self.tokenizer(
            cleaned_text,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.get("max_length", 512),
            padding=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probabilities = F.softmax(logits, dim=-1)

        return probabilities.cpu().numpy()[0]

    def _auto_detect_label_mapping(self):
        """Infer whether class indices are swapped and adjust label mapping safely."""
        if self.model is None or self.tokenizer is None:
            return

        num_labels = getattr(self.model.config, "num_labels", 2)
        if num_labels != 2:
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

            # If class-0 activates more on neutral than abusive text, labels are likely swapped.
            if neutral_mean > abusive_mean:
                self.class_to_label = {
                    0: LABEL_MAPPING.get(1, "Not Cyberbullying"),
                    1: LABEL_MAPPING.get(0, "Cyberbullying"),
                }
                logger.warning(
                    f"Auto-corrected class mapping for {self.model_key}: "
                    f"class 0 -> {self.class_to_label[0]}, class 1 -> {self.class_to_label[1]}"
                )
            else:
                self.class_to_label = dict(LABEL_MAPPING)
        except Exception as e:
            logger.warning(f"Label mapping auto-detection skipped for {self.model_key}: {e}")
    
    def predict(self, text: str) -> Optional[PredictionResult]:
        """Make prediction on text."""
        if self.status != ModelStatus.LOADED:
            logger.error(f"Model {self.model_key} is not loaded")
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
            
            return PredictionResult(
                label=predicted_label,
                confidence=confidence,
                probabilities=prob_dict,
                model_name=self.config["name"],
                is_flagged=confidence >= CONFIDENCE_THRESHOLD and predicted_label == "Cyberbullying"
            )
            
        except Exception as e:
            logger.error(f"Prediction error for model {self.model_key}: {e}")
            return None
    
    def unload(self):
        """Unload the model to free memory."""
        if self.model is not None:
            del self.model
            self.model = None
        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None
        self.status = ModelStatus.NOT_LOADED
        torch.cuda.empty_cache()
        logger.info(f"Model {self.model_key} unloaded")


class ModelLoader:
    """
    Singleton class to load and manage all models.
    Models are loaded once and reused across requests.
    """
    
    _instance = None
    _initialized = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if ModelLoader._initialized:
            return
        
        self.models: Dict[str, ModelWrapper] = {}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._load_all_models()
        ModelLoader._initialized = True
    
    def _load_all_models(self):
        """Load all configured models."""
        logger.info(f"Initializing ModelLoader on device: {self.device}")
        
        for model_key, config in MODEL_CONFIGS.items():
            wrapper = ModelWrapper(model_key, config)
            if wrapper.load():
                self.models[model_key] = wrapper
            else:
                logger.warning(f"Skipping model {model_key} due to loading error")
    
    def get_loaded_models(self) -> List[str]:
        """Get list of successfully loaded models."""
        return [
            key for key, wrapper in self.models.items()
            if wrapper.status == ModelStatus.LOADED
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
    
    def predict(self, text: str, model_key: Optional[str] = None) -> Optional[PredictionResult]:
        """
        Make prediction using a specific model or the first available one.
        
        Args:
            text: Text to classify
            model_key: Optional specific model to use
            
        Returns:
            PredictionResult or None if prediction fails
        """
        if model_key:
            if model_key in self.models:
                return self.models[model_key].predict(text)
            else:
                logger.error(f"Model {model_key} not found")
                return None
        
        # Use first available model
        for wrapper in self.models.values():
            if wrapper.status == ModelStatus.LOADED:
                return wrapper.predict(text)
        
        logger.error("No models available for prediction")
        return None
    
    def predict_ensemble(self, text: str) -> Optional[EnsemblePredictionResult]:
        """
        Make prediction using all available models and combine results.
        
        Args:
            text: Text to classify
            
        Returns:
            EnsemblePredictionResult combining all model predictions
        """
        predictions = []
        
        for model_key, wrapper in self.models.items():
            if wrapper.status == ModelStatus.LOADED:
                result = wrapper.predict(text)
                if result:
                    predictions.append(result)
        
        if not predictions:
            logger.error("No predictions available")
            return None
        
        # Combine predictions (average probabilities)
        all_probs = {}
        for pred in predictions:
            for label, prob in pred.probabilities.items():
                if label not in all_probs:
                    all_probs[label] = []
                all_probs[label].append(prob)
        
        # Average probabilities
        avg_probs = {label: np.mean(probs) for label, probs in all_probs.items()}
        
        # Get final prediction
        final_label = max(avg_probs, key=avg_probs.get)
        final_confidence = avg_probs[final_label]
        
        # Calculate voting agreement
        votes = [p.label for p in predictions]
        most_common_vote = max(set(votes), key=votes.count)
        voting_agreement = votes.count(most_common_vote) / len(votes)
        
        # Determine if flagged (majority vote for cyberbullying with high confidence)
        cyberbullying_votes = sum(1 for p in predictions if "Cyberbullying" in p.label and p.label != "Not Cyberbullying")
        is_flagged = (cyberbullying_votes > len(predictions) / 2) and (final_confidence >= CONFIDENCE_THRESHOLD)
        
        return EnsemblePredictionResult(
            label=final_label,
            confidence=float(final_confidence),
            probabilities={k: float(v) for k, v in avg_probs.items()},
            individual_predictions=predictions,
            is_flagged=is_flagged,
            voting_agreement=float(voting_agreement)
        )
    
    def predict_all(self, text: str) -> Dict[str, Optional[PredictionResult]]:
        """
        Make predictions using all models and return individual results.
        
        Args:
            text: Text to classify
            
        Returns:
            Dictionary mapping model keys to their predictions
        """
        results = {}
        for model_key, wrapper in self.models.items():
            if wrapper.status == ModelStatus.LOADED:
                results[model_key] = wrapper.predict(text)
            else:
                results[model_key] = None
        return results
    
    def unload_all(self):
        """Unload all models to free memory."""
        for wrapper in self.models.values():
            wrapper.unload()
        self.models.clear()
        torch.cuda.empty_cache()
        logger.info("All models unloaded")


# Singleton instance
_model_loader: Optional[ModelLoader] = None


def get_model_loader() -> ModelLoader:
    """Get the singleton ModelLoader instance."""
    global _model_loader
    if _model_loader is None:
        _model_loader = ModelLoader()
    return _model_loader


def predict(text: str, model_key: Optional[str] = None) -> Optional[Dict]:
    """
    Convenience function to make a prediction.

    Args:
        text: Text to classify
        model_key: Optional specific model to use

    Returns:
        Prediction result as dictionary
    """
    # Clean the input text
    cleaned_text = clean_message(text)

    loader = get_model_loader()
    result = loader.predict(cleaned_text, model_key)
    return result.to_dict() if result else None


def predict_ensemble(text: str) -> Optional[Dict]:
    """
    Convenience function to make ensemble prediction.

    Args:
        text: Text to classify

    Returns:
        Ensemble prediction result as dictionary
    """
    # Clean the input text
    cleaned_text = clean_message(text)

    loader = get_model_loader()
    result = loader.predict_ensemble(cleaned_text)
    return result.to_dict() if result else None


def clean_message(text: str) -> str:
    """Remove sender names and extra information from the message."""
    # Remove sender names (e.g., 'User_1:')
    text = re.sub(r'^\s*\w+:', '', text)
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text


if __name__ == "__main__":
    # Test the model loader
    print("Testing Model Loader...")
    print(f"Device: {torch.device('cuda' if torch.cuda.is_available() else 'cpu')}")
    
    loader = get_model_loader()
    
    print("\nLoaded Models:")
    for model_key, status in loader.get_model_status().items():
        print(f"  {model_key}: {status}")
    
    test_text = "This is a test message for classification."
    
    print(f"\nTesting with text: '{test_text}'")
    
    # Single model prediction
    result = loader.predict(test_text)
    if result:
        print(f"\nSingle Model Prediction:")
        print(f"  Model: {result.model_name}")
        print(f"  Label: {result.label}")
        print(f"  Confidence: {result.confidence:.4f}")
    
    # Ensemble prediction
    ensemble_result = loader.predict_ensemble(test_text)
    if ensemble_result:
        print(f"\nEnsemble Prediction:")
        print(f"  Label: {ensemble_result.label}")
        print(f"  Confidence: {ensemble_result.confidence:.4f}")
        print(f"  Voting Agreement: {ensemble_result.voting_agreement:.2%}")
