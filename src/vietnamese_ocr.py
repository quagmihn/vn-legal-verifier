import difflib
import re
import unicodedata
from typing import Dict, List, Tuple

import cv2
import easyocr
import numpy as np
from PIL import Image

try:
    from vietocr.tool.config import Cfg
    from vietocr.tool.predictor import Predictor

    HAS_VIETOCR = True
except Exception:
    HAS_VIETOCR = False


class VietnameseOCREngine:
    """
    Bộ trích xuất văn bản tiếng Việt có dấu tối ưu cho infographic pháp luật,
    banner báo chí (Thư Viện Pháp Luật) và ảnh chụp màn hình:
      - Ưu tiên dùng VietOCR Transformer (vgg_transformer) kết hợp EasyOCR Detector nếu có.
      - Fallback 3 nhánh tiền xử lý đa tương phản + tách cột layout + hậu xử lý dấu pháp lý.
    """

    VIETNAMESE_DIACRITIC_RE = re.compile(
        r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡ"
        r"ùúụủũưừứựửữỳýỵỷỹđ"
        r"ÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠ"
        r"ÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ]"
    )

    # Sửa các lỗi mất dấu thanh đặc trưng của CRNN trên chữ IN HOA đậm / nền màu
    LEGAL_OCR_FIXES: List[Tuple[str, str]] = [
        (r"\bTRÈ\s+EM\b", "TRẺ EM"),
        (r"\bTRE\s+EM\b", "TRẺ EM"),
        (r"\bBI\s+PHAT\b", "BỊ PHẠT"),
        (r"\bBỊ\s+PHAT\b", "BỊ PHẠT"),
        (r"\bPHAT\s+TIỀN\b", "PHẠT TIỀN"),
        (r"\bPHAT\s+ĐẾN\b", "PHẠT ĐẾN"),
        (r"\b(\d+)\s*TRIÊU\b", r"\1 TRIỆU"),
        (r"\b(\d+)\s*TRIEU\b", r"\1 TRIỆU"),
        (r"\bĐĂNG\s+ANH\b", "ĐĂNG ẢNH"),
        (r"\bDĂNG\s+ẢNH\b", "ĐĂNG ẢNH"),
        (r"\bHINH\s+ẢNH\b", "HÌNH ẢNH"),
        (r"\bHÌNH\s+ANH\b", "HÌNH ẢNH"),
        (r"\bTIÊT\s+LỘ\b", "TIẾT LỘ"),
        (r"\bTIẾT\s+LÔ\b", "TIẾT LỘ"),
        (r"\bCHƯA\s+ĐƯƠC\b", "CHƯA ĐƯỢC"),
        (r"\bCHƯA\s+DUOC\b", "CHƯA ĐƯỢC"),
        (r"\bĐƯƠC\s+PHÉP\b", "ĐƯỢC PHÉP"),
        (r"\bĐƯỢC\s+PHEP\b", "ĐƯỢC PHÉP"),
        (r"\bHOC\s+TẬP\b", "HỌC TẬP"),
        (r"\bHỌC\s+TÂP\b", "HỌC TẬP"),
        (r"\bKÊT\s+QUẢ\b", "KẾT QUẢ"),
        (r"\bKẾT\s+QUA\b", "KẾT QUẢ"),
        (r"\bQUY\s+ĐINH\b", "QUY ĐỊNH"),
        (r"\bNGHI\s+ĐINH\b", "NGHỊ ĐỊNH"),
        (r"\bNGHỊ\s+ĐINH\b", "NGHỊ ĐỊNH"),
        (r"\bBẢO\s+VÊ\b", "BẢO VỆ"),
        (r"\bBAO\s+VỆ\b", "BẢO VỆ"),
        (r"\bXÂM\s+HAI\b", "XÂM HẠI"),
        (r"\bXAM\s+HẠI\b", "XÂM HẠI"),
        (r"\bSỨC\s+KHOE\b", "SỨC KHỎE"),
        (r"\bSƯC\s+KHỎE\b", "SỨC KHỎE"),
        (r"\bQUYÊN\s+CỦA\b", "QUYỀN CỦA"),
        (r"\bMỘT\s+SÔ\b", "MỘT SỐ"),
        (r"\bLÊN\s+MANG\b", "LÊN MẠNG"),
        (r"\bTRÊN\s+MANG\b", "TRÊN MẠNG"),
        (r"\bBÍ\s+MÂT\b", "BÍ MẬT"),
        (r"\bĐỜI\s+TƯ\b", "ĐỜI TƯ"),
        (r"\bVI\s+PHAM\b", "VI PHẠM"),
        (r"\bHƠP\s+PHÁP\b", "HỢP PHÁP"),
        (r"\bNGHIÊM\s+CÂM\b", "NGHIÊM CẤM"),
    ]

    def __init__(self, use_gpu: bool = True):
        self.reader = easyocr.Reader(["vi", "en"], gpu=use_gpu, verbose=False)
        self.vietocr_predictor = None
        if HAS_VIETOCR:
            try:
                config = Cfg.load_config_from_name("vgg_transformer")
                config["cnn"]["pretrained"] = False
                config["device"] = "cuda:0" if use_gpu else "cpu"
                self.vietocr_predictor = Predictor(config)
            except Exception:
                self.vietocr_predictor = None

    @staticmethod
    def _adaptive_scale(rgb: np.ndarray, min_long: int = 1280, max_long: int = 1920) -> np.ndarray:
        """Giữ độ phân giải vùng tối ưu cho CRNN (không phóng quá to gây vỡ nét dấu)."""
        h, w = rgb.shape[:2]
        long_side = max(h, w)
        if long_side < min_long:
            scale = min(min_long / max(long_side, 1), 2.2)
            rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
        elif long_side > max_long:
            scale = max_long / long_side
            rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return rgb

    @staticmethod
    def _gentle_sharpen(img: np.ndarray, strength: float = 0.45) -> np.ndarray:
        blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=0.9)
        return cv2.addWeighted(img, 1.0 + strength, blurred, -strength, 0)

    @classmethod
    def _prep_clean_rgb(cls, pil_img: Image.Image) -> np.ndarray:
        """Nhánh 1: Giữ nguyên màu gốc sắc nét (không bilateral blur làm mất dấu nặng/hỏi)."""
        rgb = np.array(pil_img.convert("RGB"))
        rgb = cls._adaptive_scale(rgb)
        return cls._gentle_sharpen(rgb, strength=0.40)

    @classmethod
    def _prep_clahe_lab(cls, pil_img: Image.Image) -> np.ndarray:
        """Nhánh 2: Tăng tương phản cục bộ kênh sáng L cho chữ mờ hoặc có bóng đổ."""
        rgb = np.array(pil_img.convert("RGB"))
        rgb = cls._adaptive_scale(rgb)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        l_ch = clahe.apply(l_ch)
        enhanced = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2RGB)
        return cls._gentle_sharpen(enhanced, strength=0.45)

    @classmethod
    def _prep_inverted_banner(cls, pil_img: Image.Image) -> np.ndarray:
        """Nhánh 3: Đảo sáng cho banner màu đậm (nền đỏ/xanh đậm, chữ trắng/vàng)."""
        rgb = np.array(pil_img.convert("RGB"))
        rgb = cls._adaptive_scale(rgb)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        inv = cv2.bitwise_not(gray)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        inv = clahe.apply(inv)
        inv = cls._gentle_sharpen(inv, strength=0.50)
        return cv2.cvtColor(inv, cv2.COLOR_GRAY2RGB)

    def _run_with_vietocr(self, img: np.ndarray) -> List[Tuple]:
        """Dùng EasyOCR phát hiện khung chữ + VietOCR Transformer đọc chính xác dấu tiếng Việt."""
        horiz_list, _ = self.reader.detect(img, mag_ratio=1.15, text_threshold=0.55, low_text=0.30)
        boxes = horiz_list[0] if horiz_list else []
        h, w = img.shape[:2]
        results = []
        for box in boxes:
            x1, x2, y1, y2 = [int(v) for v in box]
            pad_x = max(4, int(0.04 * (x2 - x1)))
            pad_y = max(4, int(0.18 * (y2 - y1)))
            cx1, cx2 = max(0, x1 - pad_x), min(w, x2 + pad_x)
            cy1, cy2 = max(0, y1 - pad_y), min(h, y2 + pad_y)
            if cx2 - cx1 < 8 or cy2 - cy1 < 8:
                continue
            crop = Image.fromarray(img[cy1:cy2, cx1:cx2])
            try:
                text, prob = self.vietocr_predictor.predict(crop, return_prob=True)
            except Exception:
                continue
            bbox = [[cx1, cy1], [cx2, cy1], [cx2, cy2], [cx1, cy2]]
            results.append((bbox, text, float(prob)))
        return results

    def _run_easyocr(self, img: np.ndarray) -> List[Tuple]:
        return self.reader.readtext(
            img,
            detail=1,
            paragraph=False,
            decoder="beamsearch",
            beamWidth=5,
            mag_ratio=1.1,
            contrast_ths=0.1,
            adjust_contrast=0.5,
            text_threshold=0.55,
            low_text=0.28,
            link_threshold=0.28,
            add_margin=0.18,
            width_ths=0.65,
        )

    @classmethod
    def _repair_vietnamese_legal_ocr(cls, text: str) -> str:
        out = unicodedata.normalize("NFC", text)
        for pat, repl in cls.LEGAL_OCR_FIXES:
            out = re.sub(pat, repl, out, flags=re.IGNORECASE)
        return unicodedata.normalize("NFC", out)

    @classmethod
    def _score_results(cls, results: List[Tuple]) -> float:
        if not results:
            return 0.0
        confs, texts = [], []
        for _, txt, c in results:
            t = str(txt).strip()
            if t and c >= 0.22:
                confs.append(float(c))
                texts.append(t)
        if not confs:
            return 0.0
        joined = " ".join(texts)
        diacritics = len(cls.VIETNAMESE_DIACRITIC_RE.findall(joined))
        diacritic_ratio = diacritics / max(len(joined), 1)
        avg_conf = float(np.mean(confs))
        len_bonus = min(len(joined) / 80.0, 1.3)
        return avg_conf * (0.55 + 0.45 * len_bonus) + min(diacritic_ratio * 1.5, 0.30)

    @staticmethod
    def _group_boxes_layout_aware(results: List[Tuple], img_width: int) -> List[str]:
        """
        Gom dòng thông minh có nhận diện bố cục nhiều cột (tránh trộn chữ cột trái sang cột phải
        trên các infographic chia 2-3 cột).
        """
        if not results:
            return []

        items = []
        for bbox, text, conf in results:
            cleaned = " ".join(str(text).strip().split())
            if not cleaned or conf < 0.22:
                continue
            if len(cleaned) == 1 and not cleaned.isalnum() and conf < 0.55:
                continue

            xs = [pt[0] for pt in bbox]
            ys = [pt[1] for pt in bbox]
            x_min, x_max = min(xs), max(xs)
            y_min, y_max = min(ys), max(ys)
            items.append({
                "text": cleaned,
                "x_min": x_min,
                "x_max": x_max,
                "x_center": 0.5 * (x_min + x_max),
                "y_min": y_min,
                "y_max": y_max,
                "y_center": 0.5 * (y_min + y_max),
                "height": max(y_max - y_min, 1.0),
            })

        if not items:
            return []

        # Kiểm tra xem ảnh có chia 2 cột rõ rệt (khoảng trống dọc ở giữa >= 8% chiều rộng ảnh)
        mid_x = img_width * 0.5
        left_items = [it for it in items if it["x_max"] < mid_x * 0.96]
        right_items = [it for it in items if it["x_min"] > mid_x * 1.04]
        header_items = [it for it in items if it not in left_items and it not in right_items]

        def _merge_column_lines(col_items: List[Dict]) -> List[str]:
            if not col_items:
                return []
            col_items.sort(key=lambda it: it["y_center"])
            lines: List[List[Dict]] = []
            for it in col_items:
                placed = False
                for line in lines:
                    ly_min = min(x["y_min"] for x in line)
                    ly_max = max(x["y_max"] for x in line)
                    overlap = min(it["y_max"], ly_max) - max(it["y_min"], ly_min)
                    avg_h = float(np.mean([x["height"] for x in line]))
                    min_h = min(it["height"], avg_h)
                    # Chỉ ghép cùng dòng nếu chồng lấp theo trục Y và khoảng cách ngang không quá xa
                    line_x_max = max(x["x_max"] for x in line)
                    line_x_min = min(x["x_min"] for x in line)
                    h_gap = max(0.0, it["x_min"] - line_x_max, line_x_min - it["x_max"])
                    if overlap >= 0.42 * min_h and h_gap <= avg_h * 3.5:
                        line.append(it)
                        placed = True
                        break
                if not placed:
                    lines.append([it])

            out_lines = []
            for line in lines:
                line.sort(key=lambda x: x["x_min"])
                out_lines.append(" ".join(x["text"] for x in line))
            return out_lines

        if len(left_items) >= 3 and len(right_items) >= 3:
            return (
                _merge_column_lines(header_items)
                + _merge_column_lines(left_items)
                + _merge_column_lines(right_items)
            )
        return _merge_column_lines(items)

    @staticmethod
    def _deduplicate_lines(lines: List[str], sim_threshold: float = 0.84) -> List[str]:
        kept: List[str] = []
        for ln in lines:
            low = ln.lower().strip()
            is_dup = False
            for prev in kept:
                prev_low = prev.lower().strip()
                if low == prev_low or (len(low) >= 14 and low in prev_low):
                    is_dup = True
                    break
                if difflib.SequenceMatcher(None, low, prev_low).ratio() >= sim_threshold:
                    is_dup = True
                    break
            if not is_dup:
                kept.append(ln)
        return kept

    @classmethod
    def _clean_legal_query_from_lines(cls, lines: List[str]) -> str:
        noise_patterns = [
            r"^ngày\s*đăng\s*:",
            r"^thư\s*viện\s*pháp\s*luật$",
            r"^từ\s*hôm\s*nay\s*\(\d{1,2}/\d{1,2}\)\s*:?$",
            r"^(www\.|https?://)",
            r"^(nguồn|source|theo)\s*:",
        ]
        useful = []
        for ln in lines:
            fixed = cls._repair_vietnamese_legal_ocr(ln).strip()
            low = fixed.lower()
            if len(low) <= 2:
                continue
            if any(re.search(pat, low) for pat in noise_patterns):
                continue
            useful.append(fixed)

        if not useful:
            return ""

        useful = cls._deduplicate_lines(useful)
        full_text = " ".join(useful)
        full_text = re.sub(r"\s+([,.:;!?])", r"\1", full_text)
        full_text = re.sub(r"([(\[])\s+", r"\1", full_text)
        full_text = re.sub(r"\s+([)\]])", r"\1", full_text)
        full_text = re.sub(r"\s+", " ", full_text)
        return unicodedata.normalize("NFC", full_text).strip()

    def extract(self, pil_img: Image.Image) -> Dict[str, object]:
        img_rgb = self._prep_clean_rgb(pil_img)
        img_h, img_w = img_rgb.shape[:2]

        # Nếu có VietOCR Transformer, dùng làm bộ đọc chính cho dấu tiếng Việt siêu chuẩn
        if self.vietocr_predictor is not None:
            res_viet = self._run_with_vietocr(img_rgb)
            if self._score_results(res_viet) >= 0.55:
                lines = self._group_boxes_layout_aware(res_viet, img_w)
                lines = [self._repair_vietnamese_legal_ocr(ln) for ln in lines]
                confs = [float(c) for _, _, c in res_viet if c >= 0.22]
                return {
                    "raw_text": "\n".join(lines),
                    "clean_claim": self._clean_legal_query_from_lines(lines),
                    "avg_confidence": round(float(np.mean(confs)), 4) if confs else 0.0,
                    "pass_used": "vietocr_transformer",
                    "num_boxes": len(res_viet),
                }

        # Đa nhánh EasyOCR (Clean RGB -> LAB CLAHE -> Inverted Banner)
        candidates = [("clean_rgb", img_rgb, self._run_easyocr(img_rgb))]
        best_pass, best_img, best_res = candidates[0]
        best_score = self._score_results(best_res)

        if best_score < 0.85:
            img_clahe = self._prep_clahe_lab(pil_img)
            res_clahe = self._run_easyocr(img_clahe)
            sc_clahe = self._score_results(res_clahe)
            if sc_clahe > best_score:
                best_pass, best_img, best_res, best_score = "clahe_lab", img_clahe, res_clahe, sc_clahe

        # Kiểm tra nếu ảnh có nền tối/màu đậm (chữ trắng/vàng trên banner)
        gray_mean = float(np.mean(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)))
        if best_score < 0.85 or gray_mean < 135.0:
            img_inv = self._prep_inverted_banner(pil_img)
            res_inv = self._run_easyocr(img_inv)
            sc_inv = self._score_results(res_inv)
            if sc_inv > best_score:
                best_pass, best_img, best_res, best_score = "inverted_banner", img_inv, res_inv, sc_inv

        lines = self._group_boxes_layout_aware(best_res, best_img.shape[1])
        lines = [self._repair_vietnamese_legal_ocr(ln) for ln in lines]
        raw_display = "\n".join(lines)
        clean_claim = self._clean_legal_query_from_lines(lines)
        confs = [float(c) for _, _, c in best_res if c >= 0.22]

        return {
            "raw_text": raw_display,
            "clean_claim": clean_claim,
            "avg_confidence": round(float(np.mean(confs)), 4) if confs else 0.0,
            "pass_used": best_pass,
            "num_boxes": len(best_res),
        }