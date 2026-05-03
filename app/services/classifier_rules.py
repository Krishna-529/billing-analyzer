from collections import Counter

LABEL_KEYWORDS = {
    "total_bill": ["total", "grand total", "net amount", "bill amount"],
    "paid": ["paid", "received", "payment"],
    "due": ["due", "balance", "outstanding", "pending"],
    "discount": ["discount", "concession"],
    "tax": ["tax", "gst", "vat", "cgst", "sgst"],
    "advance": ["advance", "deposit"],
    "refund": ["refund", "reversal"],
}


def classify_by_rules(raw_text: str, normalized_spans: list[dict[str, object]]) -> tuple[list[dict[str, object]], bool, list[dict[str, object]]]:
    results: list[dict[str, object]] = []
    warnings: list[dict[str, object]] = []
    needs_llm = False

    value_counts = Counter(float(item["value"]) for item in normalized_spans)
    duplicates = [value for value, count in value_counts.items() if count > 1]
    if duplicates:
        warnings.append({"duplicate_value": duplicates})
        needs_llm = True

    for item in normalized_spans:
        span_id = int(item["span_id"])
        value = float(item["value"])
        start = int(item["start"])
        end = int(item["end"])
        window_start = max(0, start - 40)
        window_end = min(len(raw_text), end + 40)
        context = raw_text[window_start:window_end].lower()

        labels = _match_labels(context)
        if len(labels) == 1:
            label = labels[0]
            confidence = 1.0
        elif len(labels) > 1:
            label = "unknown"
            confidence = 0.5
            needs_llm = True
        else:
            label = "unknown"
            confidence = 0.5
            needs_llm = True

        results.append(
            {
                "span_id": span_id,
                "type": label,
                "value": value,
                "label_confidence": confidence,
                "context": context,
            }
        )

    return results, needs_llm, warnings


def _match_labels(context: str) -> list[str]:
    matches: list[str] = []
    for label, keywords in LABEL_KEYWORDS.items():
        if any(keyword in context for keyword in keywords):
            matches.append(label)
    return matches
