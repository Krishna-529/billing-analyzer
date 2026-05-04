from app.services.token_extractor import extract_tokens


def test_extract_tokens_basic():
    text = "Total: INR 1200 | Paid: 1000 | Due: 200 | Discount: 10%"
    output = extract_tokens(text, 1.0, [])
    assert output.raw_tokens == ["1200", "1000", "200", "10%"]
    assert output.currency_hint == "INR"


def test_extract_tokens_allows_large_formatted_amounts():
    text = "Total: INR 1,25,000.00 | Paid: 125000.00 | Due: 0"
    output = extract_tokens(text, 1.0, [])
    assert "1,25,000.00" in output.raw_tokens
    assert "125000.00" in output.raw_tokens


def test_extract_tokens_rejects_long_unformatted_and_dates():
    text = "Patient ID 1234567890 | Date 04/25/08 | Total 1200"
    output = extract_tokens(text, 1.0, [])
    assert "1234567890" not in output.raw_tokens
    assert "04" not in output.raw_tokens
    assert "25" not in output.raw_tokens
    assert "08" not in output.raw_tokens
    assert "1200" in output.raw_tokens
