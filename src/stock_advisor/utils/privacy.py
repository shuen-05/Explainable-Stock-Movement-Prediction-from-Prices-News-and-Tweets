"""Privacy scrubbing and spam filtering for social media posts."""

from __future__ import annotations

import html
import re

_URL_RE = re.compile(r"(?:https?://\S+|www\.\S+)", re.IGNORECASE)
_RT_PREFIX_RE = re.compile(r"^\s*RT\s*(?:@[A-Za-z0-9_]+)?\s*:?\s*", re.IGNORECASE)
_HANDLE_RE = re.compile(r"@[A-Za-z0-9_]+")
_CASHTAG_RE = re.compile(r"\$([A-Za-z]{1,6})\b")
_WHITESPACE_RE = re.compile(r"\s+")


def is_spam_cashtag_post(raw_text: str, max_cashtags: int = 5) -> bool:
    """Return True if a post spams more than `max_cashtags` unique stock cashtags."""
    if not raw_text:
        return True
    tags = {m.group(1).upper() for m in _CASHTAG_RE.finditer(raw_text)}
    return len(tags) > max_cashtags


def scrub_social_text(text: str) -> str:
    """Anonymize handles, strip URLs/RT prefixes, normalize cashtags, and clean whitespace."""
    if not text:
        return ""
    cleaned = html.unescape(str(text))
    cleaned = _RT_PREFIX_RE.sub("", cleaned)
    cleaned = _HANDLE_RE.sub("", cleaned)
    cleaned = _URL_RE.sub("", cleaned)
    cleaned = _CASHTAG_RE.sub(lambda m: f"${m.group(1).upper()}", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned
