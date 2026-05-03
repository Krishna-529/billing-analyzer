from app.services.token_extractor import extract_tokens


def test_extract_tokens_basic():
    text = "Total: INR 1200 | Paid: 1000 | Due: 200 | Discount: 10%"
    output = extract_tokens(text, 1.0)
    assert output.raw_tokens == ["1200", "1000", "200", "10%"]
    assert output.currency_hint == "INR"
