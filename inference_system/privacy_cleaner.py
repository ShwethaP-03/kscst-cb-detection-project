"""
Privacy Cleaner Module
Removes all personally identifiable information (PII) from text.
Privacy by design - all sensitive data is stripped before processing.
"""

import re
from typing import Dict, Tuple
from datetime import datetime


class PrivacyCleaner:
    """
    Cleans text by removing all personally identifiable information.
    Implements privacy by design principles.
    """
    
    def __init__(self):
        # Compile regex patterns for efficiency
        self.patterns = self._compile_patterns()
    
    def _compile_patterns(self) -> Dict[str, re.Pattern]:
        """Compile all regex patterns for PII removal."""
        patterns = {
            # Email addresses
            "email": re.compile(
                r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
                re.IGNORECASE
            ),
            
            # Email headers (From:, To:, Cc:, Bcc:, Subject:, Date:, etc.)
            "email_header_from": re.compile(
                r'^From:\s*.*$',
                re.MULTILINE | re.IGNORECASE
            ),
            "email_header_to": re.compile(
                r'^To:\s*.*$',
                re.MULTILINE | re.IGNORECASE
            ),
            "email_header_cc": re.compile(
                r'^Cc:\s*.*$',
                re.MULTILINE | re.IGNORECASE
            ),
            "email_header_bcc": re.compile(
                r'^Bcc:\s*.*$',
                re.MULTILINE | re.IGNORECASE
            ),
            "email_header_date": re.compile(
                r'^Date:\s*.*$',
                re.MULTILINE | re.IGNORECASE
            ),
            "email_header_sent": re.compile(
                r'^Sent:\s*.*$',
                re.MULTILINE | re.IGNORECASE
            ),
            "email_header_received": re.compile(
                r'^Received:\s*.*$',
                re.MULTILINE | re.IGNORECASE
            ),
            "email_header_reply_to": re.compile(
                r'^Reply-To:\s*.*$',
                re.MULTILINE | re.IGNORECASE
            ),
            
            # Sender name patterns (common formats)
            "sender_name_wrote": re.compile(
                r'[\w\s]+\s+wrote:',
                re.IGNORECASE
            ),
            "sender_name_said": re.compile(
                r'[\w\s]+\s+said:',
                re.IGNORECASE
            ),
            "sender_name_on_date": re.compile(
                r'On\s+.*?,\s+[\w\s]+\s+wrote:',
                re.IGNORECASE
            ),
            
            # Date patterns (various formats)
            "date_full": re.compile(
                r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b',
                re.IGNORECASE
            ),
            "date_short": re.compile(
                r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2},?\s+\d{4}\b',
                re.IGNORECASE
            ),
            "date_numeric_slash": re.compile(
                r'\b\d{1,2}/\d{1,2}/\d{2,4}\b'
            ),
            "date_numeric_dash": re.compile(
                r'\b\d{1,2}-\d{1,2}-\d{2,4}\b'
            ),
            "date_iso": re.compile(
                r'\b\d{4}-\d{2}-\d{2}\b'
            ),
            
            # Time patterns
            "time_12h": re.compile(
                r'\b\d{1,2}:\d{2}\s*(?:AM|PM|am|pm)\b'
            ),
            "time_24h": re.compile(
                r'\b\d{1,2}:\d{2}(?::\d{2})?\b'
            ),
            "time_with_timezone": re.compile(
                r'\b\d{1,2}:\d{2}(?::\d{2})?\s*(?:[A-Z]{2,4}|[+-]\d{2}:?\d{2})\b'
            ),
            
            # Phone numbers (various formats)
            "phone_us": re.compile(
                r'\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b'
            ),
            "phone_intl": re.compile(
                r'\+\d{1,3}[-.\s]?\d{1,4}[-.\s]?\d{1,4}[-.\s]?\d{1,9}\b'
            ),
            
            # IP addresses
            "ip_v4": re.compile(
                r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b'
            ),
            "ip_v6": re.compile(
                r'\b(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b'
            ),
            
            # URLs (remove to prevent tracking)
            "url": re.compile(
                r'https?://[^\s<>"{}|\\^`\[\]]+',
                re.IGNORECASE
            ),
            
            # Social media handles
            "twitter_handle": re.compile(
                r'@[A-Za-z0-9_]{1,15}\b'
            ),
            
            # Names in common patterns
            "dear_name": re.compile(
                r'\bDear\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\b',
                re.IGNORECASE
            ),
            "hi_name": re.compile(
                r'\b(?:Hi|Hello|Hey)\s+[A-Z][a-z]+\b',
                re.IGNORECASE
            ),
            "sincerely_name": re.compile(
                r'\b(?:Sincerely|Regards|Best|Thanks),?\s*\n?\s*[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\b',
                re.IGNORECASE
            ),
            
            # Quoted reply markers
            "quoted_text": re.compile(
                r'^>+\s*.*$',
                re.MULTILINE
            ),
            
            # Forward markers
            "forward_marker": re.compile(
                r'^-{2,}\s*(?:Forwarded|Original)\s+(?:Message|message)\s*-{2,}.*$',
                re.MULTILINE | re.IGNORECASE
            ),
        }
        
        return patterns
    
    def clean(self, text: str) -> Tuple[str, Dict[str, int]]:
        """
        Clean text by removing all PII.
        
        Args:
            text: The raw text to clean
            
        Returns:
            Tuple of (cleaned_text, removal_counts)
        """
        if not text or not isinstance(text, str):
            return "", {"total_removals": 0}
        
        removal_counts = {}
        cleaned_text = text
        
        # Apply each pattern
        for pattern_name, pattern in self.patterns.items():
            matches = pattern.findall(cleaned_text)
            if matches:
                removal_counts[pattern_name] = len(matches)
                cleaned_text = pattern.sub('[REMOVED]', cleaned_text)
        
        # Clean up multiple [REMOVED] tags
        cleaned_text = re.sub(r'(\[REMOVED\]\s*)+', '[REMOVED] ', cleaned_text)
        
        # Clean up extra whitespace
        cleaned_text = re.sub(r'\n{3,}', '\n\n', cleaned_text)
        cleaned_text = re.sub(r' {2,}', ' ', cleaned_text)
        cleaned_text = cleaned_text.strip()
        
        removal_counts["total_removals"] = sum(
            v for k, v in removal_counts.items() if k != "total_removals"
        )
        
        return cleaned_text, removal_counts
    
    def clean_for_storage(self, text: str) -> str:
        """
        Clean text specifically for database storage.
        More aggressive cleaning - removes all potential PII.
        
        Args:
            text: The raw text to clean
            
        Returns:
            Cleaned text safe for storage
        """
        cleaned_text, _ = self.clean(text)
        
        # Additional aggressive cleaning for storage
        # Remove any remaining potential names (capitalized words at start of lines)
        cleaned_text = re.sub(
            r'^[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?:',
            '[SENDER]:',
            cleaned_text,
            flags=re.MULTILINE
        )
        
        return cleaned_text
    
    def is_safe_for_display(self, text: str) -> bool:
        """
        Check if text is safe for display (contains no PII).
        
        Args:
            text: Text to check
            
        Returns:
            True if safe for display, False otherwise
        """
        _, removal_counts = self.clean(text)
        return removal_counts.get("total_removals", 0) == 0
    
    def get_privacy_report(self, text: str) -> Dict:
        """
        Generate a privacy report for the text.
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with privacy analysis
        """
        cleaned_text, removal_counts = self.clean(text)
        
        return {
            "original_length": len(text),
            "cleaned_length": len(cleaned_text),
            "is_safe": removal_counts.get("total_removals", 0) == 0,
            "removals": removal_counts,
            "timestamp": datetime.now().isoformat()
        }


# Singleton instance for reuse
_cleaner_instance = None


def get_cleaner() -> PrivacyCleaner:
    """Get singleton PrivacyCleaner instance."""
    global _cleaner_instance
    if _cleaner_instance is None:
        _cleaner_instance = PrivacyCleaner()
    return _cleaner_instance


def clean_text(text: str) -> str:
    """Convenience function to clean text."""
    cleaner = get_cleaner()
    cleaned, _ = cleaner.clean(text)
    return cleaned


def clean_text_for_storage(text: str) -> str:
    """Convenience function to clean text for storage."""
    cleaner = get_cleaner()
    return cleaner.clean_for_storage(text)


if __name__ == "__main__":
    # Test the privacy cleaner
    test_text = """
    From: John Smith <john.smith@email.com>
    To: Jane Doe <jane.doe@company.org>
    Date: January 15, 2024
    Subject: Meeting Tomorrow
    
    Hi Jane,
    
    I wanted to discuss the project with you. Please call me at 555-123-4567.
    
    On Jan 14, 2024, John Smith wrote:
    > Previous message content here
    
    Best regards,
    John Smith
    """
    
    cleaner = PrivacyCleaner()
    cleaned, counts = cleaner.clean(test_text)
    
    print("Original Text:")
    print(test_text)
    print("\nCleaned Text:")
    print(cleaned)
    print("\nRemoval Counts:")
    for key, value in counts.items():
        print(f"  {key}: {value}")
