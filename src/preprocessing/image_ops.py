
import cv2
import numpy as np


def preprocess_image(image, size=28, invert_if_needed=True):
    if image is None:
        raise ValueError("Could not read image.")

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    _, binary = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    if invert_if_needed and np.mean(binary) > 180:
        binary = 255 - binary

    coords = cv2.findNonZero(binary)

    if coords is None:
        return np.zeros((size, size), dtype=np.uint8)

    x, y, w, h = cv2.boundingRect(coords)
    crop = binary[y:y+h, x:x+w]

    side = max(w, h) + 8
    canvas = np.zeros((side, side), dtype=np.uint8)

    ox = (side - w) // 2
    oy = (side - h) // 2

    canvas[oy:oy+h, ox:ox+w] = crop

    return cv2.resize(
        canvas, (size, size),
        interpolation=cv2.INTER_AREA
    )


def segment_digits(image, min_area=10):
    if image is None:
        raise ValueError("Could not read image.")

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    _, binary = cv2.threshold(
        blurred, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    boxes = []

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)

        if w * h >= min_area:
            boxes.append((x, y, w, h))

    # ترتيب الأرقام من اليمين إلى اليسار
    boxes.sort(key=lambda box: box[0], reverse=True)
    digits = []

    for x, y, w, h in boxes:
        digit_crop = binary[y:y+h, x:x+w]
        processed = preprocess_image(digit_crop)
        digits.append(processed)

    return digits, boxes, binary
