"""
Preprocessing Module
Contains functions for cleaning and preprocessing chat messages.
Specifically designed to handle WhatsApp chat exports.

This module replicates the EXACT preprocessing pipeline from the training notebook:
- clean_text()
- normalize_text()
- extract_emoji_features()
- full preprocess() pipeline

This ensures inference matches training EXACTLY.
"""

import re
from typing import List, Tuple, Optional
import logging

try:
    import emoji
except ImportError:
    emoji = None
    logging.warning("emoji package not installed. Emoji features will be limited.")

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TextPreprocessor:
    """
    Comprehensive text preprocessing for multilingual cyberbullying detection.
    Handles English, Kannada, and code-mixed text.
    
    This is the EXACT TextPreprocessor from the training notebook.
    Using this ensures inference matches training.
    """
    
    def __init__(self):
        # Keep minimal stopwords to preserve cyberbullying indicators
        self.stop_words = set(['the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been'])
    
    def clean_text(self, text: str) -> str:
        """Basic text cleaning while preserving meaningful content."""
        if text is None or (hasattr(text, '__len__') and len(str(text)) == 0):
            return ""
        
        text = str(text)
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove hashtags (keep the word, remove #)
        text = re.sub(r'#(\w+)', r'\1', text)
        
        # Remove mentions (keep the name for context)
        text = re.sub(r'@(\w+)', r'\1', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def normalize_text(self, text: str) -> str:
        """Normalize text: handle repeated characters, etc."""
        # Reduce repeated characters (e.g., 'hahahaha' -> 'haha')
        text = re.sub(r'(.)\1{3,}', r'\1\1', text)
        
        # Normalize common variations
        text = re.sub(r'\bu\b', 'you', text)
        text = re.sub(r'\br\b', 'are', text)
        text = re.sub(r'\bur\b', 'your', text)
        text = re.sub(r'\bpls\b', 'please', text)
        text = re.sub(r'\bthx\b', 'thanks', text)
        
        return text
    
    def extract_emoji_features(self, text: str) -> str:
        """Extract emojis and convert to text representation."""
        if emoji is None:
            return ""
        try:
            emojis = emoji.emoji_list(text)
            emoji_text = ' '.join([e['emoji'] for e in emojis])
            return emoji_text
        except Exception:
            return ""
    
    def preprocess(self, text: str, keep_emojis: bool = True) -> str:
        """
        Full preprocessing pipeline.
        This is the EXACT pipeline used during training.
        
        Args:
            text: Raw message text
            keep_emojis: Whether to keep emoji features
            
        Returns:
            Preprocessed text ready for model input
        """
        # Extract emoji features before cleaning
        emoji_features = self.extract_emoji_features(text) if keep_emojis else ""
        
        # Clean text
        text = self.clean_text(text)
        
        # Normalize
        text = self.normalize_text(text)
        
        # Optionally append emoji features
        if keep_emojis and emoji_features:
            text = text + " " + emoji_features
        
        return text.strip()


# Singleton preprocessor instance
_preprocessor_instance: Optional[TextPreprocessor] = None


def get_preprocessor() -> TextPreprocessor:
    """Get singleton instance of TextPreprocessor."""
    global _preprocessor_instance
    if _preprocessor_instance is None:
        _preprocessor_instance = TextPreprocessor()
    return _preprocessor_instance


def preprocess_for_model(text: str) -> str:
    """
    Preprocess text using the same pipeline as training.
    
    Args:
        text: Raw message text
        
    Returns:
        Preprocessed text ready for model input
    """
    preprocessor = get_preprocessor()
    return preprocessor.preprocess(text)


# Patterns to identify and remove from WhatsApp chats
WHATSAPP_PATTERNS = {
    # Timestamp patterns (various formats)
    "timestamp_1": r"^\d{1,2}/\d{1,2}/\d{2,4},?\s*\d{1,2}:\d{2}(?::\d{2})?\s*(?:am|pm|AM|PM)?\s*-\s*",
    "timestamp_2": r"^\[\d{1,2}/\d{1,2}/\d{2,4},?\s*\d{1,2}:\d{2}(?::\d{2})?\s*(?:am|pm|AM|PM)?\]\s*",
    "timestamp_3": r"^\d{1,2}-\d{1,2}-\d{2,4}\s+\d{1,2}:\d{2}(?::\d{2})?\s*-\s*",
    
    # Sender name pattern (captures everything up to the colon after timestamp removal)
    "sender": r"^[^:]+:\s*",
    
    # Emoji pattern near names
    "emoji_cluster": r"[\U0001F300-\U0001F9FF\U00002600-\U000027BF\U0001F600-\U0001F64F\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF]+\s*",
}

# System messages to completely remove
SYSTEM_MESSAGE_PATTERNS = [
    r".*added.*",
    r".*removed.*",
    r".*left.*",
    r".*created.*group.*",
    r".*changed.*subject.*",
    r".*changed.*icon.*",
    r".*changed.*description.*",
    r".*end-to-end encrypted.*",
    r".*messages and calls are end-to-end encrypted.*",
    r".*<media omitted>.*",
    r".*<Media omitted>.*",
    r".*image omitted.*",
    r".*video omitted.*",
    r".*audio omitted.*",
    r".*document omitted.*",
    r".*sticker omitted.*",
    r".*gif omitted.*",
    r".*contact card omitted.*",
    r".*location.*omitted.*",
    r".*missed voice call.*",
    r".*missed video call.*",
    r".*you created this group.*",
    r".*you're now an admin.*",
    r".*changed the group.*",
    r".*security code changed.*",
    r".*waiting for this message.*",
    r".*this message was deleted.*",
    r".*you deleted this message.*",
]


EMOJI_ONLY_PATTERN = re.compile(
    r"[\U0001F300-\U0001F9FF\U00002600-\U000027BF\U0001F600-\U0001F64F"
    r"\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF\u200d\uFE0F]+"
)


def is_emoji_only(text: str) -> bool:
    """Return True if the input contains only emojis and whitespace."""
    if text is None:
        return False
    stripped = EMOJI_ONLY_PATTERN.sub("", str(text))
    stripped = re.sub(r"\s+", "", stripped)
    return stripped == ""


def is_system_message(message: str) -> bool:
    """
    Check if a message is a WhatsApp system message that should be excluded.
    
    Args:
        message: The message text to check
        
    Returns:
        True if it's a system message, False otherwise
    """
    message_lower = message.lower().strip()
    
    for pattern in SYSTEM_MESSAGE_PATTERNS:
        if re.match(pattern, message_lower, re.IGNORECASE):
            return True
    
    return False


def clean_whatsapp_line(line: str) -> Optional[str]:
    """
    Clean a single WhatsApp chat line to extract only the message content.
    
    Args:
        line: A single line from WhatsApp chat export
        
    Returns:
        The cleaned message text or None if the line should be excluded
    """
    if not line or not line.strip():
        return None
    
    cleaned = line.strip()
    
    # Remove timestamp (various formats)
    # Format: "19/01/2026, 3:06 pm - "
    cleaned = re.sub(r"^\d{1,2}/\d{1,2}/\d{2,4},?\s*\d{1,2}:\d{2}(?::\d{2})?\s*(?:am|pm|AM|PM)?\s*-\s*", "", cleaned)
    # Format: "[19/01/2026, 3:06 pm] "
    cleaned = re.sub(r"^\[\d{1,2}/\d{1,2}/\d{2,4},?\s*\d{1,2}:\d{2}(?::\d{2})?\s*(?:am|pm|AM|PM)?\]\s*", "", cleaned)
    # Format: "19-01-2026 15:06 - "
    cleaned = re.sub(r"^\d{1,2}-\d{1,2}-\d{2,4}\s+\d{1,2}:\d{2}(?::\d{2})?\s*-\s*", "", cleaned)
    # Format: "2026-01-19 15:06:30 - " (ISO format)
    cleaned = re.sub(r"^\d{4}-\d{1,2}-\d{1,2}\s+\d{1,2}:\d{2}(?::\d{2})?\s*-\s*", "", cleaned)
    
    # Check if this is a system message (before removing sender)
    if is_system_message(cleaned):
        return None
    
    # Remove sender name and emojis (everything before the first colon)
    # Handle cases like "Vinu 🙋❤️🔵: message" or "User_1: message"
    if ":" in cleaned:
        parts = cleaned.split(":", 1)
        if len(parts) > 1:
            # Keep only the message part (after the colon)
            cleaned = parts[1].strip()
    
    # Remove any leading/trailing emojis that might be part of the name
    cleaned = re.sub(r"^[\U0001F300-\U0001F9FF\U00002600-\U000027BF\U0001F600-\U0001F64F\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF\s]+", "", cleaned)
    
    # Final cleanup
    cleaned = cleaned.strip()
    
    # Skip empty messages or messages that are too short
    if not cleaned or len(cleaned) < 2:
        return None
    
    # Skip messages that are only emojis
    if is_emoji_only(cleaned):
        return None
    
    return cleaned


def clean_whatsapp_chat(file_content: str) -> List[str]:
    """
    Clean an entire WhatsApp chat file and extract only message content.
    
    Args:
        file_content: The raw content of the WhatsApp chat export file
        
    Returns:
        List of cleaned message strings
    """
    messages = []
    current_message = ""
    
    lines = file_content.split("\n")
    
    for line in lines:
        # Check if this line starts a new message (has timestamp)
        is_new_message = bool(re.match(r"^\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}", line.strip()))
        is_new_message = is_new_message or bool(re.match(r"^\[\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}", line.strip()))
        
        if is_new_message:
            # Process the previous message if exists
            if current_message:
                cleaned = clean_whatsapp_line(current_message)
                if cleaned:
                    messages.append(cleaned)
            current_message = line
        else:
            # This is a continuation of the previous message
            current_message += " " + line.strip()
    
    # Don't forget the last message
    if current_message:
        cleaned = clean_whatsapp_line(current_message)
        if cleaned:
            messages.append(cleaned)
    
    logger.info(f"Cleaned WhatsApp chat: {len(lines)} lines -> {len(messages)} messages")
    
    return messages


def clean_whatsapp_chat_from_file(file_path: str) -> List[str]:
    """
    Read and clean a WhatsApp chat file.
    
    Args:
        file_path: Path to the WhatsApp chat export file
        
    Returns:
        List of cleaned message strings
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        return clean_whatsapp_chat(content)
    except UnicodeDecodeError:
        # Try with different encoding
        with open(file_path, 'r', encoding='latin-1') as f:
            content = f.read()
        return clean_whatsapp_chat(content)


def clean_single_message(message: str) -> str:
    """
    Clean a single message by removing timestamps, sender names, etc.
    This is used for individual message analysis.
    
    Args:
        message: The raw message text
        
    Returns:
        The cleaned message text
    """
    cleaned = clean_whatsapp_line(message)
    return cleaned if cleaned else message.strip()


def extract_messages_from_csv_data(data: List[dict], text_column: str) -> Tuple[List[str], List[str]]:
    """
    Extract and clean messages from CSV data.
    
    Args:
        data: List of dictionaries representing CSV rows
        text_column: Name of the column containing message text
        
    Returns:
        Tuple of (original_messages, cleaned_messages)
    """
    original_messages = []
    cleaned_messages = []
    
    for row in data:
        original = row.get(text_column, "")
        if original:
            original_messages.append(original)
            cleaned = clean_single_message(original)
            cleaned_messages.append(cleaned)
    
    return original_messages, cleaned_messages


if __name__ == "__main__":
    # Test the preprocessing functions
    print("Testing WhatsApp Chat Preprocessing...")
    
    test_lines = [
        "19/01/2026, 3:06 pm - Vinu: You are useless idiot",
        "19/01/2026, 3:07 pm - Vinu added Rahul",
        "19/01/2026, 3:08 pm - Messages and calls are end-to-end encrypted. No one outside of this chat, not even WhatsApp, can read or listen to them.",
        "19/01/2026, 3:09 pm - You created this group",
        "19/01/2026, 3:10 pm - Rahul: Hello everyone!",
        "19/01/2026, 3:11 pm - Vinu 🙋❤️🔵: Come to class tomorrow",
        "[19/01/2026, 3:12 pm] User_1: This is another format",
        "19-01-2026 15:13 - Admin: Meeting at 5pm",
        "19/01/2026, 3:14 pm - System: <Media omitted>",
    ]
    
    print("\nTesting individual line cleaning:")
    for line in test_lines:
        cleaned = clean_whatsapp_line(line)
        status = "KEPT" if cleaned else "REMOVED"
        print(f"  [{status}] Original: {line[:60]}...")
        if cleaned:
            print(f"           Cleaned: {cleaned}")
    
    print("\nTesting full chat cleaning:")
    test_chat = "\n".join(test_lines)
    messages = clean_whatsapp_chat(test_chat)
    print(f"  Extracted {len(messages)} messages:")
    for i, msg in enumerate(messages, 1):
        print(f"    {i}. {msg}")
