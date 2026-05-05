import re

from app.models.stage1 import Stage1Output, TokenSpan
from app.utils.currency import detect_currency
from app.utils.regexes import AMOUNT_RE, PLAIN_RE, PCT_RE


_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
_DATE_RE = re.compile(r"\b\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}\b")
_LONG_DIGITS_RE = re.compile(r"^\d{7,}$")
_PHONE_RE = re.compile(r"^\d{3}[\-\.]\d{3}[\-\.]\d{4}$")
_NUMERIC_TOKEN_RE = re.compile(r"^[\d,.$]+$")


def extract_tokens(
    raw_text: str,
    ocr_confidence: float,
    spatial_tokens: list[dict] = [],
) -> Stage1Output:
    spans: list[TokenSpan] = []

    for match in PCT_RE.finditer(raw_text):
        if not _is_valid_context(raw_text, match.start(), match.end(), match.group()):
            continue
        spans.append(TokenSpan(token=match.group(), start=match.start(), end=match.end(), is_percent=True))

    for match in AMOUNT_RE.finditer(raw_text):
        if _overlaps(spans, match.start(), match.end()):
            continue
        if not _is_valid_context(raw_text, match.start(), match.end(), match.group()):
            continue
        spans.append(TokenSpan(token=match.group(), start=match.start(), end=match.end()))

    for match in PLAIN_RE.finditer(raw_text):
        if _overlaps(spans, match.start(), match.end()):
            continue
        if not _is_valid_context(raw_text, match.start(), match.end(), match.group()):
            continue
        spans.append(TokenSpan(token=match.group(), start=match.start(), end=match.end()))

    spans.sort(key=lambda item: item.start)
    if spatial_tokens:
        spans = _filter_by_terminal_peak(raw_text, spans, spatial_tokens)
    raw_tokens = [span.token for span in spans]

    confidence = _stage1_confidence(raw_text, ocr_confidence)
    currency_hint = detect_currency(raw_text)

    return Stage1Output(raw_tokens=raw_tokens, currency_hint=currency_hint, confidence=confidence, spans=spans)


def _overlaps(existing: list[TokenSpan], start: int, end: int) -> bool:
    for span in existing:
        if not (end <= span.start or start >= span.end):
            return True
    return False


def _is_valid_context(raw_text: str, start: int, end: int, token: str) -> bool:
    stripped = token.strip()

    if not any(char.isdigit() for char in stripped):
        return False

    if len(stripped) == 1:
        return False

    if "." not in stripped and "," not in stripped and 5 <= len(stripped) <= 7:
        return False

    if len(stripped) > 8 and "." not in stripped and "," not in stripped:
        return False

    left = raw_text[start - 1] if start > 0 else ""
    right = raw_text[end] if end < len(raw_text) else ""
    if left in {"/", "-"} or right in {"/", "-"}:
        return False

    return True


def _filter_by_terminal_peak(
    raw_text: str,
    spans: list[TokenSpan],
    spatial_tokens: list[dict],
) -> list[TokenSpan]:
    token_positions = _build_spatial_positions(raw_text, spatial_tokens)
    if not token_positions:
        return spans

    span_xmax: list[tuple[TokenSpan, float]] = []
    for span in spans:
        candidate = _match_span_to_spatial(span, token_positions, raw_text)
        if candidate is None:
            continue
        x_max = candidate["left"] + candidate["width"]
        span_xmax.append((span, x_max))

    if not span_xmax:
        return spans

    clusters = _cluster_by_xmax(span_xmax, threshold=100.0)
    if not clusters:
        return spans

    page_width_approx = max(_avg_xmax(cluster) for cluster in clusters)
    keep: set[int] = set()
    for cluster in clusters:
        if _avg_xmax(cluster) > (page_width_approx * 0.40):
            for item in cluster:
                keep.add(id(item[0]))
    return [span for span in spans if id(span) in keep]


def _build_spatial_positions(raw_text: str, spatial_tokens: list[dict]) -> list[dict[str, object]]:
    positions: list[dict[str, object]] = []
    cursor = 0
    for token in spatial_tokens:
        text = str(token.get("text", ""))
        if not text:
            continue
        idx = raw_text.find(text, cursor)
        if idx == -1:
            idx = raw_text.find(text)
        if idx == -1:
            continue
        entry = {
            "text": text,
            "start": idx,
            "end": idx + len(text),
            "left": float(token.get("left", 0)),
            "top": float(token.get("top", 0)),
            "width": float(token.get("width", 0)),
            "height": float(token.get("height", 0)),
        }
        positions.append(entry)
        cursor = entry["end"]
    return positions


def _match_span_to_spatial(
    span: TokenSpan,
    token_positions: list[dict[str, object]],
    raw_text: str,
) -> dict[str, object] | None:
    for token in token_positions:
        if span.start <= token["start"] < span.end:
            return token
    span_text = raw_text[span.start:span.end]
    for token in token_positions:
        if token["text"] and token["text"] in span_text:
            return token
    return None


def build_spatial_context(
    span_start: int,
    span_end: int,
    spatial_tokens: list[dict],
    raw_text: str,
) -> str:
    if not spatial_tokens:
        context_start = max(span_start - 40, 0)
        context_end = min(span_end + 40, len(raw_text))
        return raw_text[context_start:context_end]

    token_positions = _build_spatial_positions(raw_text, spatial_tokens)
    span = TokenSpan(token="", start=span_start, end=span_end)
    candidate = _match_span_to_spatial(span, token_positions, raw_text)
    if not candidate:
        context_start = max(span_start - 40, 0)
        context_end = min(span_end + 40, len(raw_text))
        return raw_text[context_start:context_end]

    amount_top = float(candidate.get("top", 0))
    amount_left = float(candidate.get("left", 0))
    amount_height = float(candidate.get("height", 0))
    height_window = amount_height * 1.2

    same_row = [
        token
        for token in token_positions
        if abs(float(token.get("top", 0)) - amount_top) <= height_window
    ]

    row_tokens: list[str] = []
    for token in same_row:
        text = str(token.get("text", "")).strip()
        if not text:
            continue
        if span_start <= int(token.get("start", 0)) < span_end:
            continue
        if _YEAR_RE.search(text):
            continue
        if _DATE_RE.search(text):
            continue
        if _LONG_DIGITS_RE.match(text):
            continue
        if _PHONE_RE.match(text):
            continue
        if _NUMERIC_TOKEN_RE.match(text) or text.upper() in {"USD", "INR", "RS"}:
            continue
        row_tokens.append(text)

    row_label = " ".join(row_tokens).strip()

    column_candidates = [
        token
        for token in token_positions
        if abs(float(token.get("left", 0)) - amount_left) <= 35
        and float(token.get("top", 0)) < amount_top
    ]
    column_candidates.sort(key=lambda item: float(item.get("top", 0)), reverse=True)
    column_header = ""
    for token in column_candidates:
        text = str(token.get("text", "")).strip()
        if not text:
            continue
        if _NUMERIC_TOKEN_RE.match(text) or _YEAR_RE.search(text) or _DATE_RE.search(text):
            continue
        column_header = text
        break

    if column_header and row_label:
        return f"{column_header} | {row_label}"
    if column_header:
        return column_header
    if row_label:
        return row_label

    context_start = max(span_start - 40, 0)
    context_end = min(span_end + 40, len(raw_text))
    return raw_text[context_start:context_end]


def _cluster_by_xmax(
    span_xmax: list[tuple[TokenSpan, float]],
    threshold: float,
) -> list[list[tuple[TokenSpan, float]]]:
    ordered = sorted(span_xmax, key=lambda item: item[1])
    clusters: list[list[tuple[TokenSpan, float]]] = []
    current: list[tuple[TokenSpan, float]] = []

    for item in ordered:
        if not current:
            current = [item]
            continue
        if abs(item[1] - _avg_xmax(current)) <= threshold:
            current.append(item)
        else:
            clusters.append(current)
            current = [item]

    if current:
        clusters.append(current)
    return clusters


def _avg_xmax(items: list[tuple[TokenSpan, float]]) -> float:
    if not items:
        return 0.0
    return sum(item[1] for item in items) / len(items)


def _stage1_confidence(raw_text: str, ocr_confidence: float) -> float:
    if not raw_text:
        return 0.0

    corrupt = [c for c in raw_text if ord(c) > 127 or c in "|}{\\"]
    corrupt_ratio = len(corrupt) / max(len(raw_text), 1)
    penalty_steps = int(corrupt_ratio / 0.05)
    confidence = ocr_confidence - (0.05 * penalty_steps)
    return max(0.5, round(confidence, 4))
