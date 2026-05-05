from app.models.stage1 import TokenSpan
from app.services.normalizer import normalize_tokens


def test_normalization():
    spans = [
        TokenSpan(token="l200", start=0, end=4),
        TokenSpan(token="1000", start=6, end=10),
        TokenSpan(token="200", start=12, end=15),
    ]
    stage2, _ = normalize_tokens([s.token for s in spans], spans, "")
    assert stage2.normalized_amounts == [1200.0, 1000.0, 200.0]
