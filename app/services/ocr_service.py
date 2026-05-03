from typing import Any, Tuple

from app.services.preprocess_image import preprocess_image


def ocr_image(image_bytes: bytes) -> Tuple[str, float]:
    try:
        import pytesseract
    except ImportError as exc:
        raise RuntimeError("tesseract_not_installed") from exc

    processed = preprocess_image(image_bytes)
    data = pytesseract.image_to_data(processed, output_type=pytesseract.Output.DICT, config="--psm 6")

    words = data.get("text", [])
    confs = data.get("conf", [])

    extracted_words = [w for w in words if w and w.strip()]
    confidences = [float(c) for c in confs if str(c).strip() and float(c) >= 0]

    raw_text = " ".join(extracted_words)
    if confidences:
        ocr_confidence = sum(confidences) / (len(confidences) * 100.0)
    else:
        ocr_confidence = 0.0

    return raw_text, ocr_confidence
