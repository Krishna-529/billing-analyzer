import hashlib
import json

from app.core.logging import log_event
from app.core.llm_client import LLMError, call_llm_json
from app.core.settings import settings


TAXONOMY = ["total_bill", "paid", "due", "discount", "tax", "advance", "refund", "unknown"]
_cache: dict[str, list[dict[str, object]]] = {}


def classify_with_llm(
    raw_text: str,
    normalized_spans: list[dict[str, object]],
    rule_fallback: list[dict[str, object]] | None = None,
    request_id: str | None = None,
) -> list[dict[str, object]]:
    key = hashlib.md5(
        json.dumps({"text": raw_text, "spans": normalized_spans}, sort_keys=True).encode()
    ).hexdigest()
    if key in _cache:
        return _cache[key]

    prompt = _build_prompt(raw_text, normalized_spans, strict=False)
    if settings.log_llm_payload and request_id:
        log_event("llm_prompt", request_id, {"prompt": prompt})
    try:
        response = call_llm_json(prompt)
        parsed = _parse_response(response)
        _cache[key] = parsed
        return parsed
    except (LLMError, ValueError, KeyError):
        strict_prompt = _build_prompt(raw_text, normalized_spans, strict=True)
        try:
            if settings.log_llm_payload and request_id:
                log_event("llm_prompt", request_id, {"prompt": strict_prompt})
            response = call_llm_json(strict_prompt)
            parsed = _parse_response(response)
            _cache[key] = parsed
            return parsed
        except (LLMError, ValueError, KeyError):
            if rule_fallback is not None:
                return rule_fallback
            raise


def clear_cache() -> None:
    _cache.clear()


def _build_prompt(raw_text: str, normalized_spans: list[dict[str, object]], strict: bool) -> str:
    instruction = (
        "Return JSON only. Use the context field around each amount to determine its label. "
        "Examples: 'TOTAL CHARGES $654' -> total_bill, 'Insurance Payment $0.00' -> paid, "
        "'Uninsured Discount -235' -> discount, 'BALANCE: $419' -> due. "
        "Return keys: total_bill, paid, due."
    )
    if strict:
        instruction += " Begin your response with '{' and include no extra text."

    payload = {
        "amounts": _build_amount_contexts(normalized_spans),
        "format": {"total_bill": 0, "paid": 0, "due": 0},
    }
    return instruction + "\n" + json.dumps(payload)


def _parse_response(response: dict[str, object]) -> list[dict[str, object]]:
    total = response.get("total_bill")
    paid = response.get("paid")
    due = response.get("due")
    if total is None or paid is None or due is None:
        raise ValueError("invalid_llm_response")

    return [
        {"span_id": -1, "type": "total_bill", "value": float(total), "label_confidence": 0.7},
        {"span_id": -1, "type": "paid", "value": float(paid), "label_confidence": 0.7},
        {"span_id": -1, "type": "due", "value": float(due), "label_confidence": 0.7},
    ]


def _build_amount_contexts(
    normalized_spans: list[dict[str, object]],
) -> list[dict[str, object]]:
    contexts: list[dict[str, object]] = []
    for item in normalized_spans:
        snippet = str(item.get("context", ""))
        contexts.append(
            {
                "span_id": int(item.get("span_id", -1)),
                "token": str(item.get("token", "")),
                "value": float(item.get("value", 0.0)),
                "context": snippet,
            }
        )
    return contexts
