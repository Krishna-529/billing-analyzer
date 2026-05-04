from typing import Any, Tuple

from app.core.settings import settings
from app.services.preprocess_image import preprocess_image


def ocr_image(image_bytes: bytes) -> Tuple[str, float, list[dict[str, object]]]:
    try:
        import pytesseract
    except ImportError as exc:
        raise RuntimeError("tesseract_not_installed") from exc

    if settings.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd

    processed = preprocess_image(image_bytes)
    config = (
        f"--oem {settings.ocr_oem} --psm {settings.ocr_psm} --dpi {settings.ocr_dpi} "
        "-c preserve_interword_spaces=1"
    )
    data = pytesseract.image_to_data(
        processed,
        output_type=pytesseract.Output.DICT,
        config=config,
    )

    words = data.get("text", [])
    confs = data.get("conf", [])
    lefts = data.get("left", [])
    tops = data.get("top", [])
    widths = data.get("width", [])
    heights = data.get("height", [])

    spatial_tokens: list[dict[str, object]] = []
    extracted_words: list[str] = []
    confidences: list[float] = []

    for word, conf, left, top, width, height in zip(words, confs, lefts, tops, widths, heights):
        if not word or not word.strip():
            continue
        try:
            conf_value = float(conf)
        except (TypeError, ValueError):
            continue
        if conf_value < 0:
            continue

        spatial_tokens.append(
            {
                "text": word,
                "conf": conf_value,
                "left": int(left),
                "top": int(top),
                "width": int(width),
                "height": int(height),
            }
        )
        extracted_words.append(word)
        confidences.append(conf_value)

    raw_text = " ".join(extracted_words)
    if confidences:
        ocr_confidence = sum(confidences) / (len(confidences) * 100.0)
    else:
        ocr_confidence = 0.0

    return raw_text, ocr_confidence, spatial_tokens
