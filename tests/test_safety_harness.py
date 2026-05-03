from app.core.safety_harness import anti_hallucination_filter, math_integrity_check


def test_anti_hallucination_filter():
    amounts = [{"type": "paid", "value": 1000.0}]
    filtered, warnings = anti_hallucination_filter(amounts, [1000.0])
    assert filtered == amounts
    assert warnings == []


def test_math_integrity_check():
    amounts = [
        {"type": "total_bill", "value": 1200.0},
        {"type": "paid", "value": 1000.0},
        {"type": "due", "value": 200.0},
    ]
    ok, warning = math_integrity_check(amounts)
    assert ok is True
    assert warning is None
