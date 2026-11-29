from io import BytesIO
import re

from PIL import Image, ImageOps
from pypdf import PdfReader


def pdf_text(data):
    reader = PdfReader(BytesIO(data))
    if reader.is_encrypted:
        raise ValueError("Upload an unlocked PDF.")
    text = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
    if not text:
        raise ValueError("This PDF has no selectable text. Upload its poster page as an image.")
    return text


def poster_word_spaces(pixels, box, words):
    """Restore lost spaces only when the image has one ink group per OCR character."""
    import cv2
    import numpy as np

    if not re.fullmatch(r"[+A-Z]{8,60}", words):
        return words
    points = np.float32(box)
    width = int(np.linalg.norm(points[1] - points[0]))
    height = int(np.linalg.norm(points[3] - points[0]))
    if min(width, height) < 8:
        return words
    rectangle = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    matrix = cv2.getPerspectiveTransform(points, rectangle)
    crop = cv2.warpPerspective(pixels, matrix, (width, height))
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if np.mean(mask) > 127:
        mask = 255 - mask
    columns = np.flatnonzero((mask > 0).sum(axis=0) > height * 0.08)
    gaps = np.diff(columns)
    between = gaps[gaps > 1] - 1
    if len(between) != len(words) - 1:
        return words
    threshold = max(0.28 * height, 2 * np.median(between))
    return words[0] + "".join((" " if gap > threshold else "") + char
                              for gap, char in zip(between, words[1:]))


def read_poster(data, ocr):
    import numpy as np
    with Image.open(BytesIO(data)) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        image.thumbnail((2400, 2400))
        pixels = np.asarray(image)
        rows, _ = ocr(pixels[:, :, ::-1].copy())
    if not rows:
        raise ValueError("No text recognized. Try a sharper, upright photograph.")
    # Poster OCR can split one printed line into several adjacent boxes.
    lines = []
    title_boxes = []
    for box, words, _ in rows:
        if max(p[0] for p in box) < .075 * image.width or min(p[0] for p in box) > .925 * image.width:
            continue
        words = poster_word_spaces(pixels, box, words)
        words = re.sub(r"(?<=[a-z])(?=[A-Z][a-z])", " ", words)
        center = sum(point[1] for point in box) / 4
        height = max(point[1] for point in box) - min(point[1] for point in box)
        left, right = min(p[0] for p in box), max(p[0] for p in box)
        if (center < image.height * 0.70 and right > image.width * 0.14
                and left < image.width * 0.88 and re.search(r"[a-zA-Z]{2}", words)
                and not re.search(r"cityu$|university of|contact|^(?:date|time|venue|eligibility)[: ]", words, re.I)
                and len(words.split()) <= 8 and len(words.strip()) >= 3):
            title_boxes.append((center, left, right, height, words.strip()))
        if not lines or abs(lines[-1][0] - center) > height * 0.5:
            lines.append((center, []))
        lines[-1][1].append((min(p[0] for p in box), max(p[0] for p in box), height, words))
    transcript = []
    for _, parts in lines:
        previous_right = None
        for left, right, height, words in sorted(parts):
            if previous_right is None or left - previous_right > 2 * height:
                transcript.append(words)
            else:
                transcript[-1] += " " + words
            previous_right = right
    text = "\n".join(transcript)
    return text, poster_heading(title_boxes)


def poster_heading(boxes):
    """Group nearby headline-sized boxes in reading order, using their horizontal alignment."""
    if not boxes:
        return ""
    y, left, right, height, _ = max(boxes, key=lambda b: b[3])
    group = [b for b in boxes if b[3] >= 0.58 * height and abs(y-b[0]) < 5*height
             and min(right,b[2]) - max(left,b[1]) > 0.15 * min(right-left,b[2]-b[1])]
    heading = " ".join(b[4] for b in sorted(group))
    return heading if 5 <= len(heading) <= 150 else ""


def image_text(data, ocr):
    return read_poster(data, ocr)[0]

