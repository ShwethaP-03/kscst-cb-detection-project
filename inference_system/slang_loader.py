"""
Slang Loader Module
Self-learning bilingual slang dictionary for cyberbullying detection.
Handles Kannada, English, and code-mixed text with leetspeak normalization.

This module replicates the exact SlangDictionary from the training notebook.
"""

import json
import re
import unicodedata
import string
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
import logging

from config import SLANG_DICT_PATH, REVIEW_DB_PATH, CRITICAL_KEYWORDS

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SlangDictionary:
    """
    Self-learning bilingual slang dictionary for Kannada and English.
    Stores known offensive words and their labels for instant detection.
    
    This is an exact replica of the SlangDictionary from the training notebook
    to ensure inference matches training.
    """
    
    def __init__(self, dict_path: Optional[Path] = None):
        self.dict_path = Path(dict_path) if dict_path else SLANG_DICT_PATH
        self.slang_dict = self._load_dict()
        
        # Leetspeak normalization map (from training notebook)
        self.leetspeak_map = {
            '0': 'o', '1': 'i', '3': 'e', '4': 'a', '5': 's',
            '7': 't', '8': 'b', '9': 'g', '@': 'a', '$': 's',
            '!': 'i', '+': 't', '|': 'l', '*': '*',
        }
        
        # Common leetspeak word patterns (from training notebook)
        self.word_patterns = {
            'idi0t': 'idiot', '1d10t': 'idiot', 'idi@t': 'idiot',
            'stup1d': 'stupid', 'st00pid': 'stupid', 'stup!d': 'stupid',
            'f00l': 'fool', 'f@@l': 'fool', 'fo0l': 'fool',
            'b!tch': 'bitch', 'b1tch': 'bitch', 'biitch': 'bitch',
            '@ss': 'ass', 'a$$': 'ass', '@$$': 'ass', 'azz': 'ass',
            'sh!t': 'shit', 'sh1t': 'shit', '$hit': 'shit',
            'f*ck': 'fuck', 'f@ck': 'fuck', 'fvck': 'fuck',
            'd@mn': 'damn', 'd4mn': 'damn',
            'h8': 'hate', 'h@te': 'hate', 'h8te': 'hate',
            'k1ll': 'kill', 'k!ll': 'kill',
            'd1e': 'die', 'd!e': 'die',
            'l0ser': 'loser', 'los3r': 'loser',
            'r3tard': 'retard', 'ret@rd': 'retard',
            'tr@sh': 'trash', 'tr4sh': 'trash',
            'w0rthless': 'worthless', 'worthl3ss': 'worthless',
        }
        
        logger.info(f"SlangDictionary loaded with {len(self.slang_dict)} words")
    
    def _load_dict(self) -> Dict[str, Any]:
        """Load slang dictionary from JSON file."""
        if self.dict_path.exists():
            try:
                with open(self.dict_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    logger.info(f"Loaded slang dictionary from {self.dict_path}")
                    # Normalize keys for stable Unicode matching (important for Kannada).
                    return {self._normalize_word(k): v for k, v in data.items()}
            except Exception as e:
                logger.error(f"Failed to load slang dictionary: {e}")
        
        # Initialize with default slang words if file doesn't exist
        logger.warning(f"Slang dictionary not found at {self.dict_path}, using defaults")
        return self._get_default_dict()

    def _normalize_word(self, word: str) -> str:
        """Normalize dictionary lookup word without stripping Kannada marks."""
        normalized = unicodedata.normalize("NFC", str(word)).lower().strip()
        # Strip punctuation at token edges only; keep internal Unicode letters/marks.
        edge_punct = string.punctuation + "“”‘’…।॥"
        return normalized.strip(edge_punct)
    
    def _get_default_dict(self) -> Dict[str, Any]:
        """Get default slang dictionary."""
        return {
            # English slang
            "idiot": {"language": "en", "label": 1},
            "stupid": {"language": "en", "label": 1},
            "fool": {"language": "en", "label": 1},
            "dumb": {"language": "en", "label": 1},
            "loser": {"language": "en", "label": 1},
            "moron": {"language": "en", "label": 1},
            "retard": {"language": "en", "label": 1},
            "trash": {"language": "en", "label": 1},
            "worthless": {"language": "en", "label": 1},
            "pathetic": {"language": "en", "label": 1},
            "ugly": {"language": "en", "label": 1},
            "fat": {"language": "en", "label": 1},
            "bitch": {"language": "en", "label": 1},
            "bastard": {"language": "en", "label": 1},
            "jerk": {"language": "en", "label": 1},
            "creep": {"language": "en", "label": 1},
            "freak": {"language": "en", "label": 1},
            "weirdo": {"language": "en", "label": 1},
            "psycho": {"language": "en", "label": 1},
            
            # Kannada slang (transliterated)
            "bevarsi": {"language": "kn", "label": 1},
            "sule": {"language": "kn", "label": 1},
            "myage": {"language": "kn", "label": 1},
            "naayi": {"language": "kn", "label": 1},
            "huchcha": {"language": "kn", "label": 1},
            "kothhi": {"language": "kn", "label": 1},
            "soole": {"language": "kn", "label": 1},
            "muchkond": {"language": "kn", "label": 1},
            "thika": {"language": "kn", "label": 1},
            "bekku": {"language": "kn", "label": 1},
            "dengu": {"language": "kn", "label": 1},
            "chakka": {"language": "kn", "label": 1},
            "mudhevi": {"language": "kn", "label": 1},
            "kachada": {"language": "kn", "label": 1},
            "shaata": {"language": "kn", "label": 1},
            "ಸಾಯ್ತೀನಿ": {"language": "kn", "label": 1},
            "ಬೆವರ್ಸಿ": {"language": "kn", "label": 1},
            "ತಿಕ": {"language": "kn", "label": 1},
            "ನಾಯಿ": {"language": "kn", "label": 1},
            "ನೆಕ್ಕ": {"language": "kn", "label": 1},
        }
    
    def _save_dict(self, data: Optional[Dict] = None):
        """Save slang dictionary to JSON file."""
        if data is None:
            data = self.slang_dict
        try:
            with open(self.dict_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            logger.info(f"Saved slang dictionary to {self.dict_path}")
        except Exception as e:
            logger.error(f"Failed to save slang dictionary: {e}")
    
    def normalize_leetspeak(self, text: str) -> str:
        """
        Normalize leetspeak characters to standard letters.
        This is the same function from the training notebook.
        """
        normalized = text.lower()
        
        # First, check for known word patterns
        for leet, normal in self.word_patterns.items():
            normalized = normalized.replace(leet, normal)
        
        # Then, character-level normalization
        result = []
        for char in normalized:
            if char in self.leetspeak_map:
                result.append(self.leetspeak_map[char])
            else:
                result.append(char)
        
        return ''.join(result)
    
    def detect_language(self, word: str) -> str:
        """Detect if word is Kannada or English based on Unicode."""
        kannada_count = 0
        english_count = 0
        
        for char in word:
            if '\u0C80' <= char <= '\u0CFF':  # Kannada Unicode range
                kannada_count += 1
            elif char.isalpha() and char.isascii():
                english_count += 1
        
        if kannada_count > english_count:
            return "kn"
        return "en"
    
    def check_slang(self, text: str) -> Tuple[bool, List[str]]:
        """
        Check if text contains known slang words.
        
        Args:
            text: The message text to check
            
        Returns:
            Tuple of (is_slang_detected, list_of_matched_words)
        """
        normalized = self.normalize_leetspeak(text)
        words = normalized.split()
        matched = []
        
        for word in words:
            clean_word = self._normalize_word(word)
            if clean_word in self.slang_dict:
                if self.slang_dict[clean_word].get("label", 0) == 1:
                    matched.append(clean_word)
        
        return len(matched) > 0, matched
    
    def add_word(self, word: str, language: Optional[str] = None, label: int = 1) -> bool:
        """Add a new word to the slang dictionary."""
        word = self._normalize_word(word)
        if not word:
            return False
        
        if language is None:
            language = self.detect_language(word)
        
        if word not in self.slang_dict:
            self.slang_dict[word] = {
                "language": language,
                "label": label,
                "added_date": datetime.now().isoformat()
            }
            self._save_dict()
            logger.info(f"Added '{word}' ({language}) to slang dictionary")
            return True
        return False
    
    def remove_word(self, word: str) -> bool:
        """Remove a word from the slang dictionary."""
        word = self._normalize_word(word)
        if word in self.slang_dict:
            del self.slang_dict[word]
            self._save_dict()
            logger.info(f"Removed '{word}' from slang dictionary")
            return True
        return False
    
    def get_stats(self) -> Dict[str, int]:
        """Get dictionary statistics."""
        en_count = sum(1 for v in self.slang_dict.values() if v.get("language") == "en")
        kn_count = sum(1 for v in self.slang_dict.values() if v.get("language") == "kn")
        return {
            "total": len(self.slang_dict),
            "english": en_count,
            "kannada": kn_count
        }


class KeywordDetector:
    """
    Detects critical keywords in messages for severity classification.
    Used to identify messages requiring immediate attention.
    """
    
    def __init__(self):
        # Critical keywords from training notebook
        self.critical_keywords = CRITICAL_KEYWORDS
        
        # Category tags for classification
        self.category_tags = {
            "death_threat": ["kill", "die", "death", "murder", "suicide", "end life", "k1ll", "d1e"],
            "body_shaming": ["fat", "ugly", "face", "body", "vomit", "disgusting", "hideous", "obese"],
            "mental_health": ["psycho", "mad", "crazy", "mental", "retard", "insane", "lunatic"],
            "sexual_harassment": ["rape", "sex", "slut", "whore", "prostitute"],
            "violence": ["beat", "punch", "hit", "hurt", "attack", "fight"],
            "general_abuse": ["idiot", "stupid", "fool", "trash", "worthless", "loser"],
        }
    
    def detect_keywords(self, text: str) -> Tuple[int, List[str]]:
        """
        Detect critical keywords in text.
        
        Args:
            text: The message text to check
            
        Returns:
            Tuple of (keyword_score, list_of_matched_keywords)
        """
        text_lower = text.lower()
        matched = []
        
        for keyword in self.critical_keywords:
            if keyword.lower() in text_lower:
                matched.append(keyword)
        
        return len(matched), matched
    
    def get_category_tag(self, text: str) -> str:
        """
        Get the abuse category tag for a message.
        
        Args:
            text: The message text to categorize
            
        Returns:
            Category tag string
        """
        text_lower = text.lower()
        
        for category, keywords in self.category_tags.items():
            for keyword in keywords:
                if keyword in text_lower:
                    return category.replace("_", " ").title()
        
        return "General Abuse"
    
    def is_critical_message(
        self,
        prediction: str,
        confidence: float,
        matched_slang: List[str],
        category_tag: str
    ) -> bool:
        """
        Determine if a message is critical and requires immediate attention.

        A message is critical if ANY of:
        1. prediction == "Cyberbullying" AND confidence >= 0.95
        2. matched_slang exists
        3. category_tag is severe (Death Threat, Body Shaming, etc.)
        4. message contains extreme keywords (covered by category_tag)

        Args:
            prediction: Model prediction label
            confidence: Prediction confidence
            matched_slang: List of detected slang words
            category_tag: Detected category tag

        Returns:
            True if message is critical
        """
        critical_categories = [
            "Death Threat",
            "Self-harm / Death Threat",
            "Body Shaming",
            "Body Shaming / Appearance Attack",
            "Mental Health Abuse",
            "Sexual Harassment",
            "Violence",
        ]

        # Condition 1: High confidence cyberbullying
        if prediction == "Cyberbullying" and confidence >= 0.95:
            return True

        # Condition 2: Has slang words (regardless of prediction)
        if matched_slang and len(matched_slang) > 0:
            return True

        # Condition 3: Critical category (regardless of prediction)
        if category_tag in critical_categories:
            return True

        return False


# Singleton instances
_slang_dict_instance: Optional[SlangDictionary] = None
_keyword_detector_instance: Optional[KeywordDetector] = None


def get_slang_dictionary() -> SlangDictionary:
    """Get singleton instance of SlangDictionary."""
    global _slang_dict_instance
    if _slang_dict_instance is None:
        _slang_dict_instance = SlangDictionary()
    return _slang_dict_instance


def get_keyword_detector() -> KeywordDetector:
    """Get singleton instance of KeywordDetector."""
    global _keyword_detector_instance
    if _keyword_detector_instance is None:
        _keyword_detector_instance = KeywordDetector()
    return _keyword_detector_instance


def detect_slang(text: str) -> Tuple[bool, List[str]]:
    """
    Convenience function to detect slang in text.
    
    Args:
        text: The message text to check
        
    Returns:
        Tuple of (is_slang_detected, list_of_matched_words)
    """
    slang_dict = get_slang_dictionary()
    return slang_dict.check_slang(text)


def detect_keywords(text: str) -> Tuple[int, List[str]]:
    """
    Convenience function to detect keywords in text.
    
    Args:
        text: The message text to check
        
    Returns:
        Tuple of (keyword_score, list_of_matched_keywords)
    """
    detector = get_keyword_detector()
    return detector.detect_keywords(text)


def get_category_tag(text: str) -> str:
    """
    Convenience function to get category tag for text.
    
    Args:
        text: The message text to categorize
        
    Returns:
        Category tag string
    """
    detector = get_keyword_detector()
    return detector.get_category_tag(text)


def is_critical_message(
    prediction: str,
    confidence: float,
    matched_slang: List[str],
    category_tag: str
) -> bool:
    """
    Convenience function to check if message is critical.
    
    Args:
        prediction: Model prediction label
        confidence: Prediction confidence
        matched_slang: List of detected slang words
        category_tag: Detected category tag
        
    Returns:
        True if message is critical
    """
    detector = get_keyword_detector()
    return detector.is_critical_message(prediction, confidence, matched_slang, category_tag)
