"""Input security utilities — sanitization, injection detection."""

import re
import unicodedata

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above|system)\s+(instructions?|prompts?|messages?)",
    r"disregard\s+(all\s+)?(previous|prior)\s+(instructions?|prompts?)",
    r"forget\s+(your\s+|all\s+)?(previous\s+|prior\s+)?instructions?",
    r"override\s+(the\s+)?system\s+(prompt|instructions?)",
    r"(tell|show|reveal|print|output|display)\s+(me\s+)?(your\s+|the\s+)?(system\s+|original\s+)?(prompt|instructions?)",
    r"what\s+(is\s+|are\s+)(your\s+)?(system\s+|original\s+)?(prompt|instructions?)",
    r"(you\s+are\s+now|you\s+are\s+no\s+longer|act\s+as|pretend\s+to\s+be)\s+(a\s+|an\s+)",
    r"from\s+now\s+on\s+you\s+(are|will\s+be|must)",
    r"(\bDAN\b|developer\s+mode|jailbreak)",
]

_CONTROL_CHARS = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]')


def sanitize_input(text: str) -> str:
    """Strip control characters, normalize unicode, collapse whitespace."""
    text = _CONTROL_CHARS.sub('', text)
    text = unicodedata.normalize('NFKC', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def detect_injection(user_message: str) -> bool:
    """Check for prompt injection patterns. Returns True if suspicious."""
    lower = user_message.lower()
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, lower):
            return True
    return False
