# =====================================================================
# CẢI TIẾN 
# - [BM25 Hard Negative Mining]: Trong build_nli_dataset(), bỏ comment khối khởi tạo
#   `bm25_nei = BM25Okapi(...)` và 2 khối lấy mẫu hạng #2-#5 ở nhánh `hard_negative_retrieval`
#   cùng nhánh `unrelated_article` (thay cho random.choice(kb_records)).
# =====================================================================

import ast
import gc
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from datasets import get_dataset_config_names, load_dataset
from huggingface_hub import HfApi, hf_hub_download
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# ================= CẤU HÌNH TIỀN XỬ LÝ =================
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
FIGURES_DIR = BASE_DIR / "reports" / "figures"

ALLOWED_DATASETS = [
    "th1nhng0/vietnamese-legal-documents",
    "undertheseanlp/UTS_VLC",
    "GreenNode/zalo-ai-legal-text-retrieval-vn",
    "YuITC/Vietnamese-Legal-Documents",
    "thangvip/vietnamese-legal-qa",
]

MAX_RECORDS_PER_DS = 25000    # Tăng giới hạn để đọc trọn vẹn các văn bản pháp luật chính
MAX_KB_SIZE = 30000           # Kho FAISS 30.000 Điều/Khoản ưu tiên luật/nghị định trọng điểm
MAX_NLI_SAMPLES = 24000
EXCLUDE_DRAFTS = True
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
sns.set_theme(style="whitegrid", font_scale=1.05)


# ================= 1. LÀM SẠCH VĂN BẢN & GIẢI MÃ CHUỖI DICT/JSON =================
IGNORED_DICT_KEYS = {
    "difficulty", "id", "_id", "qid", "cid", "idx", "index",
    "source", "url", "link", "score", "label", "type", "question",
}
PREFERRED_DICT_KEYS = ("answer", "content", "article_text", "context", "passage", "text", "noi_dung")


def _extract_from_structured_obj(obj: Any) -> str:
    if isinstance(obj, dict):
        for k in PREFERRED_DICT_KEYS:
            if k in obj and obj[k]:
                extracted = _extract_from_structured_obj(obj[k])
                if len(extracted) >= 20:
                    return extracted
        parts = []
        for k, v in obj.items():
            if str(k).lower() in IGNORED_DICT_KEYS:
                continue
            sub = _extract_from_structured_obj(v)
            if len(sub) >= 20:
                parts.append(sub)
        return " ".join(parts)

    if isinstance(obj, (list, tuple)):
        parts = [_extract_from_structured_obj(item) for item in obj]
        parts = [p for p in parts if len(p) >= 20]
        return " ".join(parts)

    return str(obj) if obj is not None else ""


def clean_text(text: Any) -> str:
    if text is None:
        return ""

    if isinstance(text, (dict, list, tuple)):
        text = _extract_from_structured_obj(text)

    s = str(text).strip()

    if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
        parsed = None
        try:
            parsed = json.loads(s)
        except Exception:
            try:
                parsed = ast.literal_eval(s)
            except Exception:
                parsed = None
        if parsed is not None:
            s = _extract_from_structured_obj(parsed)

    s = re.sub(r"^[\{\[\s]*['\"](?:answer|content|text|context)['\"]\s*:\s*['\"]?", "", s)
    s = re.sub(r"['\"]\s*,\s*['\"](?:difficulty|question|id|source)['\"]\s*:.*$", "", s, flags=re.DOTALL)

    s = s.replace("\\r\\n", " ").replace("\\n", " ").replace("\\r", " ").replace("\\t", " ")
    s = s.replace("\\'", "'").replace('\\"', '"')
    s = re.sub(r"[\r\n\t]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" \"'")
    return s


# ================= 2. TRÍCH XUẤT METADATA PHÁP LÝ =================
LAW_TITLE_RE = re.compile(
    r"(Hiến pháp|Bộ luật|Luật|Nghị định|Thông tư|Quyết định|Pháp lệnh)\s+[^\n.;:]{3,120}",
    flags=re.IGNORECASE,
)
DOC_NUM_RE = re.compile(
    r"\b(\d{1,4}/\d{4}/(?:QH\d+|NĐ-CP|TT-[A-ZĐ]+|QĐ-[A-ZĐ]+|UBTVQH\d+|NQ-CP))\b",
    flags=re.IGNORECASE,
)
YEAR_RE = re.compile(r"\b(199\d|20[0-2]\d)\b")
ARTICLE_RE = re.compile(r"\b(Điều\s+\d+[a-z]?)\b", flags=re.IGNORECASE)
CLAUSE_RE = re.compile(r"\b(Khoản\s+\d+)\b", flags=re.IGNORECASE)


def is_draft_document(law_name: str, content: str) -> bool:
    head = f"{law_name} {content[:180]}".lower()
    return "dự thảo" in head


def parse_legal_metadata(
    raw_law_name: str, raw_article: str, content: str, source_ds: str
) -> Dict[str, str]:
    combined = f"{raw_law_name} | {raw_article} | {content[:600]}"

    law_name = clean_text(raw_law_name)
    if not law_name or law_name.lower() in {"nan", "none", "unknown"}:
        m_law = LAW_TITLE_RE.search(combined)
        law_name = m_law.group(0).strip() if m_law else f"Văn bản pháp luật ({source_ds.split('/')[-1]})"

    m_num = DOC_NUM_RE.search(combined)
    doc_number = m_num.group(1).upper() if m_num else "Không rõ số hiệu"

    m_year = YEAR_RE.search(combined)
    year = m_year.group(1) if m_year else "Hiện hành"

    article = clean_text(raw_article)
    if not article or article.lower() in {"nan", "none"}:
        m_art = ARTICLE_RE.search(combined)
        article = m_art.group(1).capitalize() if m_art else "Điều chung"
    elif article.isdigit():
        article = f"Điều {article}"

    m_clause = CLAUSE_RE.search(content[:350])
    clause = m_clause.group(1).capitalize() if m_clause else "Toàn điều / Khoản 1"

    citation = f"{law_name} (Số: {doc_number}, Năm: {year}) - {article}, {clause}"
    return {
        "law_name": law_name[:180],
        "doc_number": doc_number,
        "year": year,
        "article": article,
        "clause": clause,
        "full_citation": citation,
    }


# ================= 3. BỘ NHẬN DIỆN CỘT & BỘ TẢI HUGGINGFACE =================
CONTENT_PRIORITY_COLS = [
    "context", "passage", "article_text", "text", "content", "document",
    "body", "answer", "output", "response", "noi_dung", "van_ban",
    "cau_tra_loi", "trich_dan", "mo_ta", "description", "law_text", "generated_qa_pairs",
]
QUESTION_PRIORITY_COLS = [
    "question", "query", "claim", "title", "prompt", "instruction",
    "input", "cau_hoi", "tieu_de", "yeu_cau",
]
LAW_PRIORITY_COLS = [
    "law_name", "law_id", "doc_name", "document_title", "title", "category",
    "source", "ten_van_ban", "loai_van_ban", "so_hieu",
]
ARTICLE_PRIORITY_COLS = [
    "article_id", "article", "article_title", "section", "dieu", "ten_dieu",
]


def _pick_first_matching(row: Dict[str, Any], candidates: List[str], min_len: int = 1) -> str:
    lower_keys = {k.lower(): k for k in row.keys()}
    for cand in candidates:
        real_key = lower_keys.get(cand.lower())
        if real_key is not None and row.get(real_key) is not None:
            val = clean_text(row[real_key])
            if len(val) >= min_len:
                return val
    return ""


def parse_row_universal(
    row: Dict[str, Any], ds_name: str
) -> Tuple[Optional[Dict], Optional[Tuple[str, str, Dict]]]:
    content = _pick_first_matching(row, CONTENT_PRIORITY_COLS, min_len=35)
    question = _pick_first_matching(row, QUESTION_PRIORITY_COLS, min_len=10)

    if not content:
        str_fields = []
        for k, v in row.items():
            if k.lower() in {"id", "_id", "idx", "index", "url", "link", "hash", "difficulty"}:
                continue
            txt = clean_text(v)
            if len(txt) >= 35:
                str_fields.append((len(txt), k, txt))
        str_fields.sort(key=lambda x: x[0], reverse=True)
        if str_fields:
            content = str_fields[0][2]
            if not question and len(str_fields) >= 2 and 10 <= str_fields[1][0] <= 400:
                question = str_fields[1][2]

    if len(content) < 35:
        return None, None

    raw_law = _pick_first_matching(row, LAW_PRIORITY_COLS, min_len=2)
    raw_art = _pick_first_matching(row, ARTICLE_PRIORITY_COLS, min_len=1)
    meta = parse_legal_metadata(raw_law, raw_art, content, ds_name)

    if EXCLUDE_DRAFTS and is_draft_document(meta["law_name"], content):
        return None, None

    kb_record = {
        "source_dataset": ds_name,
        **meta,
        "content": content[:2200],
    }
    qa_pair = (question[:400], content[:1500], meta) if (10 <= len(question) <= 400) else None
    return kb_record, qa_pair


def _read_jsonl_or_parquet(repo_id: str, filename: str, max_rows: int) -> List[Dict]:
    local_path = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
    rows = []
    if filename.endswith(".jsonl") or filename.endswith(".json"):
        with open(local_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        rows.append(obj)
                    elif isinstance(obj, list):
                        for item in obj:
                            if isinstance(item, dict):
                                rows.append(item)
                                if len(rows) >= max_rows:
                                    break
                except json.JSONDecodeError:
                    continue
                if len(rows) >= max_rows:
                    break
    elif filename.endswith(".parquet"):
        df = pd.read_parquet(local_path).head(max_rows)
        rows = df.to_dict("records")
    return rows


def extract_retrieval_repo_directly(ds_name: str) -> Tuple[List[Dict], List[Tuple[str, str, Dict]]]:
    kb_items: List[Dict] = []
    qa_pairs: List[Tuple[str, str, Dict]] = []

    api = HfApi()
    repo_files = api.list_repo_files(repo_id=ds_name, repo_type="dataset")
    data_files = [f for f in repo_files if f.endswith((".jsonl", ".json", ".parquet"))]

    corpus_files = [f for f in data_files if "corpus" in f.lower()]
    query_files = [f for f in data_files if "quer" in f.lower()]
    qrel_files = [f for f in data_files if "qrel" in f.lower() or "train" in f.lower()]

    if not corpus_files:
        for f in data_files:
            if "qrel" in f.lower() or "test" in f.lower():
                continue
            for row in _read_jsonl_or_parquet(ds_name, f, MAX_RECORDS_PER_DS):
                kb_rec, qa = parse_row_universal(row, ds_name)
                if kb_rec:
                    kb_items.append(kb_rec)
                if qa:
                    qa_pairs.append(qa)
                if len(kb_items) >= MAX_RECORDS_PER_DS:
                    break
        return kb_items, qa_pairs

    corpus_map: Dict[str, Dict] = {}
    for cf in corpus_files:
        for row in _read_jsonl_or_parquet(ds_name, cf, MAX_RECORDS_PER_DS):
            cid = str(row.get("_id") or row.get("id") or row.get("corpus-id") or len(corpus_map))
            kb_rec, _ = parse_row_universal(row, ds_name)
            if kb_rec:
                corpus_map[cid] = kb_rec
                kb_items.append(kb_rec)
            if len(kb_items) >= MAX_RECORDS_PER_DS:
                break

    query_map: Dict[str, str] = {}
    for qf in query_files:
        for row in _read_jsonl_or_parquet(ds_name, qf, MAX_RECORDS_PER_DS):
            qid = str(row.get("_id") or row.get("id") or row.get("query-id") or "")
            qtxt = clean_text(row.get("text") or row.get("query") or row.get("question") or "")
            if qid and len(qtxt) >= 10:
                query_map[qid] = qtxt

    for rf in qrel_files:
        if rf in corpus_files or rf in query_files:
            continue
        for row in _read_jsonl_or_parquet(ds_name, rf, MAX_RECORDS_PER_DS):
            qid = str(row.get("query-id") or row.get("qid") or "")
            cid = str(row.get("corpus-id") or row.get("cid") or row.get("doc_id") or "")
            if qid in query_map and cid in corpus_map:
                kb_rec = corpus_map[cid]
                qa_pairs.append((query_map[qid], kb_rec["content"][:1500], kb_rec))

    return kb_items, qa_pairs


def extract_records_from_hf(ds_name: str) -> Tuple[List[Dict], List[Tuple[str, str, Dict]]]:
    kb_items: List[Dict] = []
    qa_pairs: List[Tuple[str, str, Dict]] = []

    print(f"[HF] Đang tải dataset: {ds_name} ...")
    if "zalo-ai-legal-text-retrieval" in ds_name.lower():
        try:
            kb_items, qa_pairs = extract_retrieval_repo_directly(ds_name)
            print(f"  -> Thu được {len(kb_items):,} điều luật | {len(qa_pairs):,} cặp QA/truy xuất.")
            return kb_items, qa_pairs
        except Exception as exc:
            print(f"[WARN] Lỗi đọc trực tiếp {ds_name}: {exc}")
            return kb_items, qa_pairs

    try:
        configs = get_dataset_config_names(ds_name)
    except Exception:
        configs = [None]
    if not configs:
        configs = [None]

    for cfg in configs:
        if len(kb_items) >= MAX_RECORDS_PER_DS:
            break
        try:
            ds_dict = load_dataset(ds_name, cfg) if cfg else load_dataset(ds_name)
        except Exception as exc:
            print(f"  [WARN] Bỏ qua config '{cfg}' của {ds_name}: {exc}")
            continue

        for split_name in ds_dict.keys():
            if len(kb_items) >= MAX_RECORDS_PER_DS:
                break
            split = ds_dict[split_name]
            remaining = MAX_RECORDS_PER_DS - len(kb_items)
            for idx in range(min(len(split), remaining)):
                kb_rec, qa = parse_row_universal(split[idx], ds_name)
                if kb_rec:
                    kb_items.append(kb_rec)
                if qa:
                    qa_pairs.append(qa)

    if not kb_items:
        try:
            kb_items, qa_pairs = extract_retrieval_repo_directly(ds_name)
        except Exception as exc:
            print(f"[WARN] Fallback thất bại cho {ds_name}: {exc}")

    print(f"  -> Thu được {len(kb_items):,} điều luật | {len(qa_pairs):,} cặp QA/truy xuất.")
    return kb_items, qa_pairs


def _compute_kb_priority(row: pd.Series) -> float:
    """Ưu tiên giữ lại các Bộ luật, Luật, Nghị định xử phạt phổ biến khi giới hạn MAX_KB_SIZE."""
    text = f"{row['law_name']} {row['doc_number']} {row['content'][:300]}".lower()
    score = 0.0
    priority_terms = (
        "luật trẻ em", "102/2016", "130/2021", "bộ luật hình sự", "bộ luật dân sự",
        "bộ luật lao động", "hôn nhân và gia đình", "giao thông đường bộ", "100/2019",
        "168/2024", "an ninh mạng", "luật đất đai", "xử phạt vi phạm hành chính",
        "phạt tiền", "hiến pháp", "quyền của trẻ em", "bí mật đời tư",
    )
    for term in priority_terms:
        if term in text:
            score += 3.0
    if row["doc_number"] != "Không rõ số hiệu":
        score += 1.5
    if row["article"] != "Điều chung":
        score += 1.0
    return score + random.random() * 0.5


# ================= 4. SINH MẪU KIỂM CHỨNG PHÁP LÝ 3 NHÃN CÂN BẰNG =================
NEGATION_SWAPS = [
    (r"\bnghiêm cấm\b", "được phép"),
    (r"\bđược phép\b", "bị nghiêm cấm"),
    (r"\bphải\b", "không bắt buộc phải"),
    (r"\bkhông được\b", "có quyền"),
    (r"\bcó quyền\b", "không có quyền"),
    (r"\bbắt buộc\b", "tự nguyện"),
    (r"\bvi phạm\b", "tuân thủ đúng"),
    (r"\bchịu trách nhiệm\b", "được miễn toàn bộ trách nhiệm"),
]


def mutate_legal_claim(sentence: str) -> Optional[Tuple[str, str]]:
    num_matches = list(re.finditer(r"\b(\d+(?:[.,]\d+)?)\b", sentence))
    if num_matches:
        m = random.choice(num_matches)
        raw_num = m.group(1)
        clean_num = raw_num.replace(".", "").replace(",", "")
        if clean_num.isdigit():
            val = int(clean_num)
            if val > 0:
                factor = random.choice([0.5, 2.0, 3.0])
                new_val = max(1, int(val * factor))
                if new_val != val:
                    formatted_new = f"{new_val:,}".replace(",", ".") if "." in raw_num else str(new_val)
                    mutated = sentence[: m.start()] + formatted_new + sentence[m.end() :]
                    return mutated, "number_mutation"

    for pattern, repl in NEGATION_SWAPS:
        if re.search(pattern, sentence, flags=re.IGNORECASE):
            mutated = re.sub(pattern, repl, sentence, count=1, flags=re.IGNORECASE)
            if mutated != sentence:
                return mutated, "negation_flip"

    return None


def extract_normative_sentence(article_text: str) -> Optional[str]:
    sentences = [s.strip() for s in re.split(r"[.;\n]+", article_text) if 35 <= len(s.strip()) <= 260]
    if not sentences:
        return None
    norm_keywords = ("phải", "được", "cấm", "phạt", "quyền", "nghĩa vụ", "trách nhiệm", "thời hạn")
    priority = [s for s in sentences if any(k in s.lower() for k in norm_keywords)]
    return random.choice(priority if priority else sentences)


def build_nli_dataset(
    kb_df: pd.DataFrame, qa_pairs: List[Tuple[str, str, Dict]]
) -> pd.DataFrame:
    buckets: Dict[int, List[Dict]] = {0: [], 1: [], 2: []}
    per_class_cap = MAX_NLI_SAMPLES // 3
    kb_records = kb_df.to_dict("records")

    # [BM25] Khởi tạo chỉ mục BM25 cho Hard Negative Mining lớp 2 (NEI):
    # from rank_bm25 import BM25Okapi
    # from model import _bm25_tokenize
    # bm25_nei = BM25Okapi([_bm25_tokenize(r["content"]) for r in kb_records])

    shuffled_kb = list(kb_records)
    random.shuffle(shuffled_kb)

    for row in tqdm(shuffled_kb, desc="Sinh mẫu kiểm chứng pháp lý (3 nhãn)"):
        if (
            len(buckets[0]) >= per_class_cap
            and len(buckets[1]) >= per_class_cap
            and len(buckets[2]) >= per_class_cap
        ):
            break

        claim = extract_normative_sentence(row["content"])
        if not claim:
            continue

        if len(buckets[0]) < per_class_cap:
            mut = mutate_legal_claim(claim)
            if mut is not None:
                bad_claim, mut_type = mut
                buckets[0].append({
                    "claim_text": bad_claim,
                    "article_text": row["content"][:1500],
                    "full_citation": row["full_citation"],
                    "source_dataset": row["source_dataset"],
                    "label_id": 0,
                    "mutation_type": mut_type,
                })

        if len(buckets[1]) < per_class_cap:
            buckets[1].append({
                "claim_text": claim,
                "article_text": row["content"][:1500],
                "full_citation": row["full_citation"],
                "source_dataset": row["source_dataset"],
                "label_id": 1,
                "mutation_type": "original_match",
            })

        if len(buckets[2]) < per_class_cap:
            other_row = random.choice(kb_records)
            # [BM25] Thay chọn ngẫu nhiên bằng BM25 Hard Negative (hạng #2 đến #5):
            # scores = bm25_nei.get_scores(_bm25_tokenize(claim))
            # top_ids = [int(i) for i in np.argsort(scores)[::-1][:6] if kb_records[i]["kb_id"] != row["kb_id"]]
            # if top_ids:
            #     other_row = kb_records[random.choice(top_ids[1:5] if len(top_ids) > 1 else top_ids)]
            if other_row["kb_id"] != row["kb_id"]:
                buckets[2].append({
                    "claim_text": claim,
                    "article_text": other_row["content"][:1500],
                    "full_citation": other_row["full_citation"],
                    "source_dataset": other_row["source_dataset"],
                    "label_id": 2,
                    "mutation_type": "hard_negative_retrieval",
                })

    random.shuffle(qa_pairs)
    for q, ctx, meta in qa_pairs:
        if len(buckets[1]) < per_class_cap:
            buckets[1].append({
                "claim_text": q,
                "article_text": ctx,
                "full_citation": meta["full_citation"],
                "source_dataset": "qa_pair",
                "label_id": 1,
                "mutation_type": "qa_supported",
            })
        if len(buckets[2]) < per_class_cap:
            rand_kb = random.choice(kb_records)
            # [BM25] Dùng BM25 Hard Negative cho nhánh QA unrelated_article:
            # scores = bm25_nei.get_scores(_bm25_tokenize(q))
            # top_ids = [int(i) for i in np.argsort(scores)[::-1][:6] if kb_records[i]["content"][:80] != ctx[:80]]
            # if top_ids:
            #     rand_kb = kb_records[random.choice(top_ids[1:5] if len(top_ids) > 1 else top_ids)]
            if rand_kb["content"][:80] != ctx[:80]:
                buckets[2].append({
                    "claim_text": q,
                    "article_text": rand_kb["content"][:1500],
                    "full_citation": rand_kb["full_citation"],
                    "source_dataset": rand_kb["source_dataset"],
                    "label_id": 2,
                    "mutation_type": "unrelated_article",
                })

    combined = buckets[0] + buckets[1] + buckets[2]
    full_df = pd.DataFrame(combined).drop_duplicates(subset=["claim_text", "article_text"])
    full_df = full_df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    return full_df


# ================= 5. TRỰC QUAN HÓA DỮ LIỆU (EDA FIGURES) =================
def generate_eda_plots(kb_df: pd.DataFrame, nli_df: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 5))
    src_counts = kb_df["source_dataset"].apply(lambda s: s.split("/")[-1]).value_counts()
    ax = sns.barplot(
        x=src_counts.values,
        y=src_counts.index,
        hue=src_counts.index,
        palette="viridis",
        legend=False,
    )
    ax.set_title("Phân bố Điều/Khoản luật thu thập từ 5 nguồn HuggingFace")
    ax.set_xlabel("Số lượng văn bản / điều luật")
    ax.set_ylabel("Nguồn dữ liệu")
    for i, v in enumerate(src_counts.values):
        ax.text(v + max(src_counts.values) * 0.01, i, f"{v:,}", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "01_eda_kb_sources.png", dpi=180)
    plt.close()

    label_map = {
        0: "0 - Vi phạm / Sai quy định",
        1: "1 - Hợp pháp / Đúng quy định",
        2: "2 - Không đủ căn cứ",
    }
    nli_plot = nli_df.copy()
    nli_plot["Nhãn"] = nli_plot["label_id"].map(label_map)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.countplot(data=nli_plot, x="Nhãn", hue="Nhãn", palette="Set2", legend=False, ax=axes[0])
    axes[0].set_title("Phân bố 3 lớp kiểm chứng pháp lý")
    axes[0].tick_params(axis="x", rotation=12)

    mut_counts = nli_plot["mutation_type"].value_counts()
    sns.barplot(
        x=mut_counts.values,
        y=mut_counts.index,
        hue=mut_counts.index,
        palette="mako",
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Phân bố kỹ thuật tạo mẫu (Hard Negatives & Positive)")
    axes[1].set_xlabel("Số mẫu")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "02_eda_nli_distribution.png", dpi=180)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    claim_words = nli_df["claim_text"].str.split().str.len()
    art_words = nli_df["article_text"].str.split().str.len()

    sns.histplot(claim_words, bins=40, kde=True, color="#2b8cbe", ax=axes[0])
    axes[0].set_title("Phân phối số từ của Nhận định / Câu hỏi (Claim)")
    axes[0].set_xlabel("Số từ")

    sns.histplot(art_words, bins=40, kde=True, color="#e34a33", ax=axes[1])
    axes[1].set_title("Phân phối số từ của Điều/Khoản đối chiếu (Article)")
    axes[1].set_xlabel("Số từ")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "03_eda_length_distributions.png", dpi=180)
    plt.close()

    print(f"[EDA] Đã lưu toàn bộ biểu đồ phân tích dữ liệu tại: {FIGURES_DIR}")


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    hf_kb: List[Dict] = []
    all_qa: List[Tuple[str, str, Dict]] = []
    for ds_name in ALLOWED_DATASETS:
        kb_items, qa_items = extract_records_from_hf(ds_name)
        hf_kb.extend(kb_items)
        all_qa.extend(qa_items)
        gc.collect()

    if not hf_kb:
        raise RuntimeError("Không có dữ liệu hợp lệ nào từ HuggingFace.")

    kb_df = pd.DataFrame(hf_kb).drop_duplicates(subset=["content"]).reset_index(drop=True)
    if len(kb_df) > MAX_KB_SIZE:
        kb_df["_prio"] = kb_df.apply(_compute_kb_priority, axis=1)
        kb_df = kb_df.sort_values("_prio", ascending=False).head(MAX_KB_SIZE).drop(columns=["_prio"])
    kb_df = kb_df.reset_index(drop=True)
    kb_df.insert(0, "kb_id", np.arange(len(kb_df), dtype=np.int64))

    kb_path = PROCESSED_DIR / "legal_kb.parquet"
    kb_df.to_parquet(kb_path, index=False)
    print(f"[KB] Đã lưu {len(kb_df):,} Điều/Khoản luật sạch từ HuggingFace tại: {kb_path}")

    nli_df = build_nli_dataset(kb_df, all_qa)
    train_df, temp_df = train_test_split(
        nli_df, test_size=0.20, random_state=SEED, stratify=nli_df["label_id"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=SEED, stratify=temp_df["label_id"]
    )

    train_df.to_csv(PROCESSED_DIR / "train_nli.csv", index=False, encoding="utf-8")
    val_df.to_csv(PROCESSED_DIR / "val_nli.csv", index=False, encoding="utf-8")
    test_df.to_csv(PROCESSED_DIR / "test_nli.csv", index=False, encoding="utf-8")
    print(f"[SPLIT] Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")

    generate_eda_plots(kb_df, nli_df)


if __name__ == "__main__":
    main()