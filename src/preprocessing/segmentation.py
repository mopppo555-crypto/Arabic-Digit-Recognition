
import cv2
from .image_ops import preprocess_image


def segment_digits(image, reading_order="ltr", min_area=12):
    if image is None:
        raise ValueError("Could not read image.")

    gray = (
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if image.ndim == 3 else image.copy()
    )

    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    binary = cv2.threshold(
        blurred, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )[1]

    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    boxes = []

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)

        if w * h >= min_area and h >= 4 and w >= 2:
            boxes.append((x, y, w, h))

    boxes.sort(
        key=lambda b: b[0],
        reverse=(reading_order == "rtl")
    )

    digits = []

    for x, y, w, h in boxes:
        pad = max(2, int(0.12 * max(w, h)))

        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(gray.shape[1], x + w + pad)
        y1 = min(gray.shape[0], y + h + pad)

        crop = gray[y0:y1, x0:x1]

        digits.append({
            "box": (x, y, w, h),
            "image": preprocess_image(crop)
        })

    return digits, binary


def draw_boxes(image, digits):
    output = image.copy()

    for i, item in enumerate(digits):
        x, y, w, h = item["box"]

        cv2.rectangle(
            output, (x, y), (x+w, y+h), (0, 180, 0), 2
        )

        cv2.putText(
            output, str(i+1),
            (x, max(15, y-5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (0, 180, 0), 1
        )

    return output
