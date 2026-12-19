"""Chuẩn hóa Unicode, tiền tệ/số 1:1->x, viết tắt, từ điển pháp lý & nhận diện cực tính."""
import re
import unicodedata
from typing import Dict, List, Set, Tuple

# ===================== 1. TỪ VIẾT TẮT PHÁP LÝ =====================
LEGAL_ABBR_MAP: Dict[str, str] = {
    r"\bnđ-cp\b": "nghị định chính phủ",
    r"\btt-bca\b": "thông tư bộ công an",
    r"\btt-bgtvt\b": "thông tư bộ giao thông vận tải",
    r"\btt-byt\b": "thông tư bộ y tế",
    r"\bubnd\b": "ủy ban nhân dân",
    r"\bhđnd\b": "hội đồng nhân dân",
    r"\bcsgt\b": "cảnh sát giao thông",
    r"\bgplx\b": "giấy phép lái xe",
    r"\bgtgt\b": "giá trị gia tăng",
    r"\bbhxh\b": "bảo hiểm xã hội",
    r"\bbhyt\b": "bảo hiểm y tế",
    r"\bcccd\b": "căn cước công dân",
    r"\bcmnd\b": "chứng minh nhân dân",
    r"\bqđ\b": "quyết định",
    r"\bblhs\b": "bộ luật hình sự",
    r"\bblds\b": "bộ luật dân sự",
    r"\bbllđ\b": "bộ luật lao động",
    r"\bđ\.": "điều ",
    r"\bk\.": "khoản ",
}

# ===================== 2. ĐỒNG NGHĨA ĐỜI THƯỜNG -> PHÁP LÝ (CHỈ DÙNG KHI RETRIEVE) =====================
LEGAL_SYNONYMS: List[Tuple[str, str]] = [
    (r"\bvượt đèn đỏ\b", "không chấp hành hiệu lệnh của đèn tín hiệu giao thông"),
    (r"\bvượt đèn vàng\b", "không chấp hành hiệu lệnh của đèn tín hiệu giao thông"),
    (r"\bđi ngược chiều\b", "đi ngược chiều của đường một chiều biển cấm đi ngược chiều"),
    (r"\bxe máy\b", "xe mô tô xe gắn máy"),
    (r"\bxế hộp\b|\bxe hơi\b", "xe ô tô"),
    (r"\bkhông đội mũ bảo hiểm\b", "không đội mũ bảo hiểm cho người đi mô tô xe máy"),
    (r"\bnồng độ cồn\b|\bsay xỉn\b|\buống rượu bia\b|\bnhậu\b", "trong máu hoặc hơi thở có nồng độ cồn"),
    (r"\bchạy quá tốc độ\b|\bphóng nhanh\b", "chạy quá tốc độ quy định"),
    (r"\bkhông bằng lái\b|\bchưa có bằng lái\b", "không có giấy phép lái xe"),
    (r"\blạng lách\b|\bđánh võng\b|\bbốc đầu\b", "lạng lách đánh võng trên đường bộ"),
    (r"\bđăng ảnh trẻ em\b|\btiết lộ thông tin trẻ\b|\bchụp hình trẻ em\b", "đời sống riêng tư bí mật cá nhân của trẻ em công bố tiết lộ thông tin"),
    (r"\bbạo hành trẻ em\b|\bđánh đập trẻ em\b", "xâm hại trẻ em hành hạ ngược đãi trẻ em"),
    (r"\băn cắp\b|\btrộm đồ\b", "trộm cắp tài sản"),
    (r"\bđánh người\b|\bđánh nhau\b", "cố ý gây thương tích"),
    (r"\blừa đảo\b|\bquỵt tiền\b", "lừa đảo chiếm đoạt tài sản"),
    (r"\bnói xấu trên mạng\b|\bbóc phốt\b|\bchửi trên mạng\b", "xúc phạm nghiêm trọng nhân phẩm danh dự trên không gian mạng"),
    (r"\btin giả\b|\btin đồn nhảm\b", "thông tin sai sự thật trên không gian mạng"),
    (r"\bsa thải trái luật\b|\bđuổi việc\b", "đơn phương chấm dứt hợp đồng lao động trái pháp luật"),
    (r"\bquỵt lương\b|\btrả chậm lương\b", "không trả lương trả lương không đúng hạn cho người lao động"),
]

# Từ theo sau số không phải tiền (tránh gắn nhầm VND cho "2 triệu người", "1k km")
NON_MONEY_FOLLOW_WORDS = {
    "người", "xe", "km", "mét", "m", "kg", "lít", "ngày", "tháng", "năm",
    "tuổi", "lần", "giờ", "phút", "giây", "bản", "chiếc", "cái", "con", "dân",
}

# Danh sách stopword nhẹ cho BM25 (GIỮ NGUYÊN từ phủ định, điều kiện & nghĩa vụ pháp lý)
VI_STOPWORDS: Set[str] = {
    "là", "và", "của", "các", "những", "cho", "với", "tại", "trong", "này", "đó",
    "thì", "mà", "như", "về", "đến", "từ", "đã", "đang", "sẽ", "được", "bị",
    "cũng", "rất", "vẫn", "hoặc", "hay", "nhưng", "vì", "nên", "do", "khi",
}

# Cụm cực tính khẳng định/phủ định hành vi & meta-claim
META_CLAIM_LEGAL_RE = re.compile(
    r"\b(là hợp pháp|không vi phạm|chẳng vi phạm|được phép làm|đúng pháp luật|đúng quy định|hợp lệ)\s*[\.\?!]*$",
    re.IGNORECASE,
)
META_CLAIM_ILLEGAL_RE = re.compile(
    r"\b(là vi phạm|bị cấm|nghiêm cấm|trái pháp luật|trái quy định|bị xử phạt|bị phạt|không hợp pháp)\s*[\.\?!]*$",
    re.IGNORECASE,
)
LAW_PROHIBITION_RE = re.compile(
    r"\b(không được|nghiêm cấm|bị cấm|phạt tiền|xử phạt|tước quyền|tịch thu|không chấp hành|cấm thực hiện|bị phạt tù)\b",
    re.IGNORECASE,
)
LAW_PERMISSION_RE = re.compile(
    r"\b(được phép|có quyền|được quyền|không bị cấm|được miễn)\b",
    re.IGNORECASE,
)
NEG_STRONG_RE = re.compile(
    r"\b(không được phép|không được|nghiêm cấm|bị cấm|chưa được phép|không có quyền|không bắt buộc|không cần phải|không phải)\b",
    re.IGNORECASE,
)

# Token hóa số/tiền & đơn vị thực
RE_NUM_UNIT = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(VND|đồng|tháng|ngày|năm|tuổi|%|km/h)\b",
    re.IGNORECASE,
)


def normalize_unicode(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    text = re.sub(r"[“”„‟]", '"', text)
    text = re.sub(r"[‘’‚‛]", "'", text)
    text = re.sub(r"[–—−]", "-", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _parse_vn_float(s: str) -> float:
    return float(s.replace(",", "."))


def _format_money(val: float) -> str:
    return f"{int(round(val))} VND"


def _normalize_money_and_units(text: str) -> str:
    # 1) Dạng ghép: "1tr5", "2 tỷ 3", "1 triệu rưỡi"
    text = re.sub(
        r"\b(\d+)\s*(?:tỷ|tỉ)\s*rưỡi\b",
        lambda m: _format_money(int(m.group(1)) * 1_000_000_000 + 500_000_000),
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(\d+)\s*(?:triệu|tr)\s*rưỡi\b",
        lambda m: _format_money(int(m.group(1)) * 1_000_000 + 500_000),
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(\d+)\s*(?:tỷ|tỉ)\s*(\d)\b",
        lambda m: _format_money(int(m.group(1)) * 1_000_000_000 + int(m.group(2)) * 100_000_000),
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(\d+)\s*tr\s*(\d)\b",
        lambda m: _format_money(int(m.group(1)) * 1_000_000 + int(m.group(2)) * 100_000),
        text,
        flags=re.IGNORECASE,
    )

    # 2) Dạng đơn vị rút gọn: "2,5 triệu", "1.5 tỷ", "500k", "200 nghìn"
    def _repl_scaled(m: re.Match, mult: int) -> str:
        tail = (m.group(2) or "").strip().lower()
        if tail in NON_MONEY_FOLLOW_WORDS:
            return m.group(0)
        val = _parse_vn_float(m.group(1)) * mult
        return _format_money(val) + (f" {m.group(2)}" if m.group(2) else "")

    text = re.sub(
        r"\b(\d+(?:[.,]\d+)?)\s*(?:tỷ|tỉ)(?:\s+đồng|\s+vnđ|\s+vnd)?(?:\s+([a-zA-ZÀ-ỹ]+))?\b",
        lambda m: _repl_scaled(m, 1_000_000_000),
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(\d+(?:[.,]\d+)?)\s*(?:triệu|tr)(?:\s+đồng|\s+vnđ|\s+vnd)?(?:\s+([a-zA-ZÀ-ỹ]+))?\b",
        lambda m: _repl_scaled(m, 1_000_000),
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(\d+(?:[.,]\d+)?)\s*(?:nghìn|ngàn|k)(?:\s+đồng|\s+vnđ|\s+vnd)?(?:\s+([a-zA-ZÀ-ỹ]+))?\b",
        lambda m: _repl_scaled(m, 1_000),
        text,
        flags=re.IGNORECASE,
    )

    # 3) Dạng đầy đủ có dấu phân cách nghìn: "200.000đ", "500,000 đồng", "200 000 VND"
    def _repl_full_money(m: re.Match) -> str:
        raw_num = re.sub(r"[.,\s]", "", m.group(1))
        if raw_num.isdigit():
            return f"{int(raw_num)} VND"
        return m.group(0)

    text = re.sub(
        r"\b(\d{1,3}(?:[.,\s]\d{3})+|\d+)\s*(?:đ|đồng|vnđ|vnd)\b",
        _repl_full_money,
        text,
        flags=re.IGNORECASE,
    )
    return text


def normalize_text(text: str, expand_abbr: bool = True) -> str:
    text = normalize_unicode(text)
    if not text:
        return ""
    text = _normalize_money_and_units(text)
    if expand_abbr:
        for pat, repl in LEGAL_ABBR_MAP.items():
            text = re.sub(pat, repl, text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()


def expand_legal_query(query: str) -> str:
    """Mở rộng câu truy vấn đời thường bằng cụm từ pháp lý đồng nghĩa khi tìm kiếm."""
    norm = normalize_text(query, expand_abbr=True)
    # Bỏ đuôi meta-claim để không làm nhiễu vector tìm kiếm điều luật
    norm_clean = META_CLAIM_LEGAL_RE.sub("", norm).strip()
    norm_clean = META_CLAIM_ILLEGAL_RE.sub("", norm_clean).strip()
    if len(norm_clean.split()) < 3:
        norm_clean = norm

    additions: List[str] = []
    low = norm_clean.lower()
    for pat, syn in LEGAL_SYNONYMS:
        if re.search(pat, low, flags=re.IGNORECASE):
            additions.append(syn)
    if additions:
        return f"{norm_clean} " + " ".join(additions)
    return norm_clean


# ===================== 3. TÁCH TỪ TIẾNG VIỆT =====================
_SEG_BACKEND = None
try:
    from underthesea import word_tokenize as _uts_tok
    _SEG_BACKEND = "underthesea"
except Exception:
    try:
        from pyvi import ViTokenizer as _pyvi_tok
        _SEG_BACKEND = "pyvi"
    except Exception:
        _SEG_BACKEND = "whitespace"


def segment_vi(text: str) -> str:
    if not text:
        return ""
    # Bảo vệ chuỗi "<số> VND" không bị tách rời trước khi đưa vào PhoBERT
    protected = re.sub(r"\b(\d+)\s+VND\b", r"\1_VND", text)
    if _SEG_BACKEND == "underthesea":
        try:
            out = _uts_tok(protected, format="text")
        except Exception:
            out = protected
    elif _SEG_BACKEND == "pyvi":
        try:
            out = _pyvi_tok.tokenize(protected)
        except Exception:
            out = protected
    else:
        out = protected
    return out.replace("_VND", " VND")


def tokenize_bm25(text: str) -> List[str]:
    low = normalize_text(text, expand_abbr=True).lower()
    tokens = re.findall(r"[0-9a-zA-ZÀ-ỹ_]+", low)
    return [t for t in tokens if len(t) > 1 and t not in VI_STOPWORDS]


# ===================== 4. SHINGLES & JACCARD (KHỬ TRÙNG LẶP) =====================
def compute_shingles(text: str, k: int = 3) -> Set[str]:
    toks = text.lower().split()
    if len(toks) < k:
        return set(toks)
    return {" ".join(toks[i : i + k]) for i in range(len(toks) - k + 1)}


def jaccard_similarity(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


# ===================== 5. TRÍCH XUẤT ĐẶC TRƯNG SỐ & CỰC TÍNH PHÁP LÝ =====================
def extract_num_units(text: str) -> List[Tuple[float, str]]:
    out = []
    for m in RE_NUM_UNIT.finditer(text):
        try:
            val = float(m.group(1))
            unit = m.group(2).lower()
            if unit == "đồng":
                unit = "vnd"
            out.append((val, unit))
        except ValueError:
            continue
    return out


def compute_numeric_features(claim_norm: str, evidence_norm: str) -> Tuple[float, float]:
    """Trả về (numeric_match_ratio, numeric_mismatch_flag)."""
    c_nums = extract_num_units(claim_norm)
    e_nums = extract_num_units(evidence_norm)
    if not c_nums:
        return 0.5, 0.0
    if not e_nums:
        return 0.0, 0.0

    matched = 0
    mismatch = 0.0
    for c_val, c_unit in c_nums:
        same_unit_vals = [ev_v for ev_v, ev_u in e_nums if ev_u == c_unit]
        if not same_unit_vals:
            continue
        if any(abs(c_val - ev_v) <= 0.05 * max(ev_v, 1.0) for ev_v in same_unit_vals):
            matched += 1
        else:
            mismatch = 1.0
    ratio = matched / max(len(c_nums), 1)
    return float(ratio), float(mismatch)


def detect_polarity_conflict(claim_norm: str, evidence_norm: str) -> float:
    """Phát hiện xung đột phủ định trực tiếp hoặc meta-claim ('là hợp pháp' vs điều luật cấm)."""
    c_low = claim_norm.lower().strip()
    e_low = evidence_norm.lower().strip()

    # 1) Xung đột meta-claim: người dùng khẳng định "là hợp pháp / không vi phạm" nhưng luật cấm/phạt
    claim_says_legal = bool(META_CLAIM_LEGAL_RE.search(c_low))
    claim_says_illegal = bool(META_CLAIM_ILLEGAL_RE.search(c_low))
    law_prohibits = bool(LAW_PROHIBITION_RE.search(e_low))
    law_permits = bool(LAW_PERMISSION_RE.search(e_low))

    if claim_says_legal and law_prohibits and not law_permits:
        return 1.0
    if claim_says_illegal and law_permits and not law_prohibits:
        return 1.0

    # 2) Xung đột phủ định thông thường (đảo "được phép" <-> "không được phép")
    c_neg = bool(NEG_STRONG_RE.search(c_low))
    e_neg = bool(NEG_STRONG_RE.search(e_low))
    return 1.0 if (c_neg != e_neg) else 0.0


def lexical_overlap_f1(claim_norm: str, evidence_norm: str) -> float:
    c_toks = set(tokenize_bm25(claim_norm))
    e_toks = set(tokenize_bm25(evidence_norm))
    if not c_toks or not e_toks:
        return 0.0
    inter = len(c_toks & e_toks)
    if inter == 0:
        return 0.0
    prec = inter / len(c_toks)
    rec = inter / len(e_toks)
    return float(2 * prec * rec / (prec + rec))


def split_clauses(text: str) -> List[str]:
    """Tách câu ghép thành các mệnh đề con để kiểm tra theo logic AND."""
    raw = re.split(r"(?:;|\bvà\b|\bđồng thời\b|\bngoài ra\b|\bnhưng\b)", text, flags=re.IGNORECASE)
    clauses = [c.strip(" ,.;:") for c in raw if len(c.strip().split()) >= 4]
    return clauses if clauses else [text.strip()]

def is_question(text: str) -> bool:
    """Nhận diện câu hỏi tra cứu để chọn nhánh Retrieval thay vì phân loại."""
    t = text.strip().lower()
    if t.endswith("?"):
        return True
    q_markers = ("bao nhiêu", "như thế nào", "là gì", "khi nào", "ở đâu", "ai ", "quy định nào", "điều mấy", "có được không")
    return any(m in t for m in q_markers)