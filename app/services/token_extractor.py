from app.models.stage1 import Stage1Output, TokenSpan
from app.utils.currency import detect_currency
from app.utils.regexes import AMOUNT_RE, PLAIN_RE, PCT_RE


def extract_tokens(raw_text: str, ocr_confidence: float) -> Stage1Output:
    spans: list[TokenSpan] = []

    for match in PCT_RE.finditer(raw_text):
        spans.append(TokenSpan(token=match.group(), start=match.start(), end=match.end(), is_percent=True))

    for match in AMOUNT_RE.finditer(raw_text):
        if _overlaps(spans, match.start(), match.end()):
            continue
        spans.append(TokenSpan(token=match.group(), start=match.start(), end=match.end()))

    for match in PLAIN_RE.finditer(raw_text):
        if _overlaps(spans, match.start(), match.end()):
            continue
        spans.append(TokenSpan(token=match.group(), start=match.start(), end=match.end()))

    spans.sort(key=lambda item: item.start)
    raw_tokens = [span.token for span in spans]

    confidence = _stage1_confidence(raw_text, ocr_confidence)
    currency_hint = detect_currency(raw_text)

    return Stage1Output(raw_tokens=raw_tokens, currency_hint=currency_hint, confidence=confidence, spans=spans)


def _overlaps(existing: list[TokenSpan], start: int, end: int) -> bool:
    for span in existing:
        if not (end <= span.start or start >= span.end):
            return True
    return False


def _stage1_confidence(raw_text: str, ocr_confidence: float) -> float:
    if not raw_text:
        return 0.0

    corrupt = [c for c in raw_text if ord(c) > 127 or c in "|}{\\"]
    corrupt_ratio = len(corrupt) / max(len(raw_text), 1)
    penalty_steps = int(corrupt_ratio / 0.05)
    confidence = ocr_confidence - (0.05 * penalty_steps)
    return max(0.5, round(confidence, 4))
