import re

AMOUNT_RE = re.compile(r"\b\d{1,3}(?:[,\s]\d{2,3})*(?:\.\d{1,2})?\b")
PLAIN_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
PCT_RE = re.compile(r"\b\d+(?:\.\d+)?%\b")
