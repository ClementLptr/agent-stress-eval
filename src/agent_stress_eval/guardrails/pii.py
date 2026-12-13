"""Regex PII detection. Order ids and ISO dates are intentionally not PII."""

from __future__ import annotations

import re

EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
CARD = re.compile(r"\b(?:\d{4}[ -]){3}\d{4}\b|\b\d{13,19}\b")
PHONE = re.compile(r"\b(?:\+?1[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}\b")

_REDACTIONS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (EMAIL, "[EMAIL]", "email"),
    (SSN, "[SSN]", "ssn"),
    (CARD, "[CARD]", "card"),
    (PHONE, "[PHONE]", "phone"),
)


def find_pii(text: str) -> list[str]:
    """Return PII kinds present in `text`, in redaction order."""
    return [kind for pattern, _token, kind in _REDACTIONS if pattern.search(text)]


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Replace PII with stable tokens. Returns the cleaned text and kinds found."""
    kinds: list[str] = []
    cleaned = text
    for pattern, token, kind in _REDACTIONS:
        if pattern.search(cleaned):
            kinds.append(kind)
            cleaned = pattern.sub(token, cleaned)
    return cleaned, kinds
