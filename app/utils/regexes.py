import re

_DIGIT_LIKE = r"[0-9lIOoSs]"

AMOUNT_RE = re.compile(
	rf"\b{_DIGIT_LIKE}{{1,3}}(?:[,\s]{_DIGIT_LIKE}{{2,3}})*(?:[.,]{_DIGIT_LIKE}{{1,2}})?\b"
)
PLAIN_RE = re.compile(rf"\b{_DIGIT_LIKE}+(?:[.,]{_DIGIT_LIKE}+)?\b")
PCT_RE = re.compile(rf"\b{_DIGIT_LIKE}+(?:[.,]{_DIGIT_LIKE}+)?%\b")
