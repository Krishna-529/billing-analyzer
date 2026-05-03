import json

from app.core.llm_client import LLMError, call_llm_json


TAXONOMY = ["total_bill", "paid", "due", "discount", "tax", "advance", "refund", "unknown"]


def classify_with_llm(raw_text: str, normalized_spans: list[dict[str, object]]) -> list[dict[str, object]]:
    prompt = _build_prompt(raw_text, normalized_spans, strict=False)
    try:
        response = call_llm_json(prompt)
        return _parse_response(response)
    except (LLMError, ValueError, KeyError):
        strict_prompt = _build_prompt(raw_text, normalized_spans, strict=True)
        response = call_llm_json(strict_prompt)
        return _parse_response(response)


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
