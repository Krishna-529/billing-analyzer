import hashlib
import json

from app.core.llm_client import LLMError, call_llm_json


TAXONOMY = ["total_bill", "paid", "due", "discount", "tax", "advance", "refund", "unknown"]
_cache: dict[str, list[dict[str, object]]] = {}


def classify_with_llm(
    raw_text: str,
    normalized_spans: list[dict[str, object]],
    rule_fallback: list[dict[str, object]] | None = None,
) -> list[dict[str, object]]:
    key = hashlib.md5(
        json.dumps({"text": raw_text, "spans": normalized_spans}, sort_keys=True).encode()
    ).hexdigest()
    if key in _cache:
        return _cache[key]

    prompt = _build_prompt(raw_text, normalized_spans, strict=False)
    try:
        response = call_llm_json(prompt)
        parsed = _parse_response(response)
        _cache[key] = parsed
        return parsed
    except (LLMError, ValueError, KeyError):
        strict_prompt = _build_prompt(raw_text, normalized_spans, strict=True)
        try:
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
        "Return JSON only. Label each amount with one of: " + ", ".join(TAXONOMY) + "."
    )
    if strict:
        instruction += " Begin your response with '{' and include no extra text."

    payload = {
        "raw_text": raw_text,
        "amounts": normalized_spans,
        "taxonomy": TAXONOMY,
        "format": {"amounts": [{"span_id": 0, "type": "total_bill", "value": 0, "label_confidence": 0.9}]},
    }
    return instruction + "\n" + json.dumps(payload)


def _parse_response(response: dict[str, object]) -> list[dict[str, object]]:
    amounts = response.get("amounts")
    if not isinstance(amounts, list):
        raise ValueError("invalid_llm_response")
    parsed: list[dict[str, object]] = []
    for item in amounts:
        parsed.append(
            {
                "span_id": int(item["span_id"]),
                "type": str(item["type"]),
                "value": float(item["value"]),
                "label_confidence": float(item.get("label_confidence", 0.7)),
            }
        )
    return parsed
