"""Nhánh ảnh OCR tiếng Việt (giới hạn cạnh ảnh, tự xả VRAM 6GB sau khi chạy)."""
import math
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

from config import MAX_OCR_SIDE, OCR_BACKEND, OCR_CACHE_DIR, OCR_USE_GPU, RELEASE_OCR_AFTER_RUN, clear_memory
from text_norm import normalize_text

_EASYOCR_READER = None


def _get_easyocr_reader():
    global _EASYOCR_READER
    if _EASYOCR_READER is None:
        import easyocr
        import torch
        use_gpu = OCR_USE_GPU and torch.cuda.is_available()
        _EASYOCR_READER = easyocr.Reader(
            ["vi", "en"],
            gpu=use_gpu,
            model_storage_directory=str(OCR_CACHE_DIR),
            verbose=False,
        )
    return _EASYOCR_READER


def release_ocr_gpu() -> None:
    """Giải phóng toàn bộ trọng số EasyOCR khỏi VRAM 6GB & RAM 12GB."""
    global _EASYOCR_READER
    if _EASYOCR_READER is not None:
        del _EASYOCR_READER
        _EASYOCR_READER = None
        clear_memory()


def pil_to_bgr(pil_img: Image.Image) -> np.ndarray:
    rgb = np.array(pil_img.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _clamp_size(img_bgr: np.ndarray, max_side: int = MAX_OCR_SIDE) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    m = max(h, w)
    if m > max_side:
        scale = max_side / float(m)
        img_bgr = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return img_bgr


def preprocess_for_ocr(img_bgr: np.ndarray) -> np.ndarray:
    img_bgr = _clamp_size(img_bgr, MAX_OCR_SIDE)
    h, w = img_bgr.shape[:2]
    if max(h, w) < 900:
        scale = 900.0 / max(h, w)
        img_bgr = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return cv2.bilateralFilter(enhanced, d=5, sigmaColor=55, sigmaSpace=55)


def detect_crossout_and_strikethrough(img_bgr: np.ndarray) -> Dict:
    img_bgr = _clamp_size(img_bgr, MAX_OCR_SIDE)
    annotated = img_bgr.copy()
    h, w = img_bgr.shape[:2]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    mask_r1 = cv2.inRange(hsv, np.array([0, 90, 70]), np.array([12, 255, 255]))
    mask_r2 = cv2.inRange(hsv, np.array([165, 90, 70]), np.array([180, 255, 255]))
    red_mask = cv2.bitwise_or(mask_r1, mask_r2)

    edges_red = cv2.Canny(red_mask, 50, 150)
    edges_dark = cv2.Canny(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), 80, 200)

    def _find_diag(edge_img, min_len: int) -> Tuple[List, List]:
        lines = cv2.HoughLinesP(edge_img, 1, np.pi / 180, threshold=55, minLineLength=min_len, maxLineGap=12)
        dp, dn = [], []
        if lines is None:
            return dp, dn
        for ln in np.asarray(lines).reshape(-1, 4):
            x1, y1, x2, y2 = ln
            ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
            if 20 <= ang <= 70:
                dp.append(ln)
            elif -70 <= ang <= -20:
                dn.append(ln)
        return dp, dn

    red_pos, red_neg = _find_diag(edges_red, max(25, int(min(h, w) * 0.05)))
    dark_pos, dark_neg = _find_diag(edges_dark, max(70, int(min(h, w) * 0.16)))
    has_x_mark = (len(red_pos) >= 1 and len(red_neg) >= 1) or (len(dark_pos) >= 3 and len(dark_neg) >= 3)

    red_h_lines = cv2.HoughLinesP(edges_red, 1, np.pi / 180, threshold=45, minLineLength=max(40, int(w * 0.08)), maxLineGap=10)
    strikes = []
    if red_h_lines is not None:
        for ln in np.asarray(red_h_lines).reshape(-1, 4):
            x1, y1, x2, y2 = ln
            if abs(math.degrees(math.atan2(y2 - y1, x2 - x1))) <= 8:
                strikes.append(ln)
    has_strikethrough = len(strikes) >= 1

    for ln in red_pos + red_neg + strikes:
        cv2.line(annotated, (ln[0], ln[1]), (ln[2], ln[3]), (0, 255, 255), 2)

    warnings = []
    if has_x_mark:
        warnings.append("Phát hiện dấu X (gạch chéo) trên ảnh — nội dung có thể sai, bị phủ định hoặc bác bỏ.")
    if has_strikethrough:
        warnings.append("Phát hiện nét gạch bỏ ngang — có thể là nhận định/điều khoản đã bị loại bỏ hoặc sửa đổi.")

    return {
        "has_x_mark": bool(has_x_mark),
        "has_strikethrough": bool(has_strikethrough),
        "x_line_count": len(red_pos) + len(red_neg),
        "strike_count": len(strikes),
        "warnings": warnings,
        "annotated_bgr": annotated,
    }


def extract_text_from_image(pil_img: Image.Image, backend: str = OCR_BACKEND) -> Dict:
    img_bgr = pil_to_bgr(pil_img)
    pre_gray = preprocess_for_ocr(img_bgr)
    crossout = detect_crossout_and_strikethrough(img_bgr)

    lines: List[str] = []
    used_backend = backend

    if backend == "easyocr":
        try:
            reader = _get_easyocr_reader()
            res = reader.readtext(pre_gray, detail=0, paragraph=True)
            lines = [str(x).strip() for x in res if str(x).strip()]
        except Exception as exc:
            release_ocr_gpu()
            used_backend = f"tesseract (fallback từ easyocr: {exc})"
            backend = "tesseract"
        finally:
            if RELEASE_OCR_AFTER_RUN:
                release_ocr_gpu()

    if backend == "tesseract":
        import pytesseract
        txt = pytesseract.image_to_string(pre_gray, lang="vie+eng")
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]

    raw_text = " ".join(lines)
    return {
        "raw_text": raw_text,
        "norm_text": normalize_text(raw_text, expand_abbr=True),
        "lines": lines,
        "preprocessed_gray": pre_gray,
        "crossout": crossout,
        "backend_used": used_backend,
    }