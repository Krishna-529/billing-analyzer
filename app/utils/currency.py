import re

_CURRENCY_PATTERNS = [
    (re.compile(r"\u20b9"), "INR"),
    (re.compile(r"\brs\b", re.IGNORECASE), "INR"),
    (re.compile(r"\bINR\b", re.IGNORECASE), "INR"),
    (re.compile(r"\u0930\u0941"), "INR"),
    (re.compile(r"\bUSD\b", re.IGNORECASE), "USD"),
    (re.compile(r"\$"), "USD"),
]


def detect_currency(raw_text: str) -> str:
    for pattern, code in _CURRENCY_PATTERNS:
        if pattern.search(raw_text):
            return code
    return "INR"
