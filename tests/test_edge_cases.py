from app.core.safety_harness import anti_hallucination_filter, math_integrity_check
from app.core.settings import settings
from app.models.stage1 import TokenSpan
from app.services.classifier_rules import classify_by_rules
from app.services.normalizer import normalize_tokens
from app.services.token_extractor import extract_tokens


def test_no_amounts_found():
    output = extract_tokens("no amounts here", 1.0, [])
    assert output.raw_tokens == []


def test_noisy_ocr_input():
    output = extract_tokens("T0tal: Rs l200 | Pald: 1000 | Due: 200", 1.0, [])
    assert "l200" in output.raw_tokens or "1200" in output.raw_tokens


def test_ocr_correction_leading_char():
    spans = [TokenSpan(token="l200", start=0, end=4)]
    stage2, _ = normalize_tokens(["l200"], spans, "")
    assert stage2.normalized_amounts == [1200.0]


def test_duplicate_value_triggers_llm():
    text = "Paid: 1000 | Paid again: 1000"
    normalized_spans = [
        {"span_id": 0, "value": 1000.0, "start": 6, "end": 10},
        {"span_id": 1, "value": 1000.0, "start": 26, "end": 30},
    ]
    _, needs_llm, warnings = classify_by_rules(text, normalized_spans)
    assert needs_llm is True
    assert any("duplicate_value" in warning for warning in warnings)


def test_math_check_soft_warn():
    amounts = [
        {"type": "total_bill", "value": 1200.0},
        {"type": "paid", "value": 900.0},
        {"type": "due", "value": 200.0},
    ]
    ok, warning = math_integrity_check(amounts)
    assert ok is True
    assert warning is not None


def test_math_check_strict_mode(monkeypatch):
    monkeypatch.setattr(settings, "strict_mode", True)
    amounts = [
        {"type": "total_bill", "value": 1200.0},
        {"type": "paid", "value": 900.0},
        {"type": "due", "value": 200.0},
    ]
    ok, _ = math_integrity_check(amounts)
    assert ok is False


def test_anti_hallucination_rejects_invented():
    amounts = [{"type": "paid", "value": 9999.0}]
    filtered, warnings = anti_hallucination_filter(amounts, [1200.0, 1000.0])
    assert filtered == []
    assert any("hallucinated_value_rejected" in warning for warning in warnings)
