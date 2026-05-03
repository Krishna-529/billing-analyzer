from app.services.classifier_rules import classify_by_rules


def test_classifier_rules():
    text = "Total: INR 1200 | Paid: 1000 | Due: 200"
    normalized_spans = [
        {"span_id": 0, "value": 1200.0, "start": 10, "end": 14},
        {"span_id": 1, "value": 1000.0, "start": 22, "end": 26},
        {"span_id": 2, "value": 200.0, "start": 34, "end": 37},
    ]
    results, needs_llm, _ = classify_by_rules(text, normalized_spans)
    assert needs_llm is False
    assert [item["type"] for item in results] == ["total_bill", "paid", "due"]
