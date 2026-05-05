from app.models.stage2 import Stage2Output
from app.models.stage1 import TokenSpan
from app.services.token_extractor import build_spatial_context


_OCR_CORRECTIONS = {
    "l": "1",
    "I": "1",
    "O": "0",
    "S": "5",
    "B": "8",
}


def normalize_tokens(
    raw_tokens: list[str],
    spans: list[TokenSpan],
    raw_text: str = "",
    spatial_tokens: list[dict] = [],
) -> tuple[Stage2Output, list[dict[str, object]]]:
    normalized: list[float] = []
    normalized_spans: list[dict[str, object]] = []
    substitutions = 0
    unresolvable = 0

    for idx, span in enumerate(spans):
        if span.is_percent:
            continue

        raw = span.token
        cleaned = raw.strip()
        if "," in cleaned:
            last_comma = cleaned.rfind(",")
            if last_comma != -1 and last_comma == len(cleaned) - 3:
                cleaned = cleaned[:last_comma] + "." + cleaned[last_comma + 1:]
        cleaned = cleaned.replace(",", "").replace(" ", "")
        corrected, sub_count = _apply_ocr_corrections(cleaned)
        substitutions += sub_count

        value = _parse_number(corrected)
        if value is None:
            unresolvable += 1
            continue

        normalized.append(value)
        if spatial_tokens:
            context = build_spatial_context(span.start, span.end, spatial_tokens, raw_text)
        else:
            context_start = max(span.start - 40, 0)
            context_end = min(span.end + 40, len(raw_text))
            context = raw_text[context_start:context_end] if raw_text else ""
        normalized_spans.append(
            {
                "span_id": idx,
                "token": raw,
                "value": value,
                "start": span.start,
                "end": span.end,
                "context": context,
            }
        )

    confidence = _normalization_confidence(substitutions, unresolvable)
    return Stage2Output(normalized_amounts=normalized, normalization_confidence=confidence), normalized_spans


def _apply_ocr_corrections(token: str) -> tuple[str, int]:
    if not token:
        return token, 0

    chars = list(token)
    substitutions = 0
    for index, char in enumerate(chars):
        if char in _OCR_CORRECTIONS and _numeric_context(chars, index):
            chars[index] = _OCR_CORRECTIONS[char]
            substitutions += 1

    return "".join(chars), substitutions


def _numeric_context(chars: list[str], index: int) -> bool:
    digit_ratio = sum(1 for c in chars if c.isdigit()) / max(len(chars), 1)
    if digit_ratio > 0.4:
        return True
    left = chars[index - 1] if index > 0 else ""
    right = chars[index + 1] if index < len(chars) - 1 else ""
    lone_non_numeric = all(
        c.isdigit() or c == "."
        for i2, c in enumerate(chars)
        if i2 != index
    )
    return left.isdigit() or right.isdigit() or lone_non_numeric


def _parse_number(token: str) -> float | None:
    try:
        return float(int(token))
    except ValueError:
        pass

    try:
        return float(token)
    except ValueError:
        return None


def _normalization_confidence(substitutions: int, unresolvable: int) -> float:
    confidence = 1.0
    confidence -= 0.04 * substitutions
    confidence -= 0.10 * unresolvable
    return max(0.40, round(confidence, 4))
