from typing import Any


def preprocess_image(image_bytes: bytes) -> Any:
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("opencv_not_installed") from exc

    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("invalid_image")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    scale = 2.0 if max(height, width) < 1600 else 1.0
    if scale != 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    denoised = cv2.fastNlMeansDenoising(enhanced)
    threshold = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        10,
    )
    deskewed = _deskew(threshold)
    return deskewed


def _deskew(threshold_image: Any) -> Any:
    import cv2
    import numpy as np

    lines = cv2.HoughLinesP(
        threshold_image,
        1,
        np.pi / 180,
        threshold=100,
        minLineLength=50,
        maxLineGap=10,
    )
    if lines is None:
        return threshold_image

    angles: list[float] = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        angles.append(angle)

    if not angles:
        return threshold_image

    median_angle = float(np.median(angles))
    if median_angle < -15 or median_angle > 15:
        return threshold_image

    height, width = threshold_image.shape[:2]
    center = (width / 2.0, height / 2.0)
    rotation = cv2.getRotationMatrix2D(center, -median_angle, 1.0)
    rotated = cv2.warpAffine(
        threshold_image,
        rotation,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated
