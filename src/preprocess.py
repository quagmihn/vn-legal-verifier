"""Bước 1: Tải HF (streaming + fallback raw, ẩn log thừa), khử trùng, chỉ mục .docx & đặc trưng."""
import config  # PHẢI import đầu tiên để gán HF_HOME, HF_HUB_CACHE, CUDA/OMP env

import csv
import hashlib
import json
import random
import re
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set, Tuple

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

from datasets import load_dataset
from datasets.utils import logging as datasets_logging
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import logging as hub_logging
from tqdm import tqdm

# Tắt log thừa (YAML malformed, repo card missing, progress bar nội bộ HF)
datasets_logging.set_verbosity_error()
datasets_logging.disable_progress_bar()
hub_logging.set_verbosity_error()

from config import (
    DEDUP_JACCARD_THRESHOLD,
    HARD_NEG_PER_RULE,
    HF_DATASETS,
    HF_HUB_CACHE_DIR,
    HF_STREAMING,
    LABEL2ID,
    LAW_DOCX_DIR,
    MAX_HF_BASE_ITEMS,
    MAX_HF_RAW_FILE_MB,
    MAX_HF_RECORDS_PER_DATASET,
    MULTI_CLAUSE_RATIO,
    PROCESSED_DIR,
    RAW_HF_DIR,
    REPORTS_DIR,
    ROOT_DIR,
    SEED,
    TRAIN_RATIO,
    UNANSWERABLE_RATIO,
    VAL_RATIO,
    clear_memory,
    get_hw_stats,
    seed_everything,
    setup_dirs,
)
from legal_docx import load_all_law_docx
from retriever import HybridRetriever
from text_norm import (
    compute_shingles,
    jaccard_similarity,
    normalize_text,
    normalize_unicode,
    segment_vi,
)

csv.field_size_limit(min(sys.maxsize, 10_000_000))

# Repo có file qrels/test.jsonl làm datasets đọc nhầm Parquet -> đi thẳng raw_fallback cho sạch log
FORCE_RAW_FALLBACK = {
    "GreenNode/zalo-ai-legal-text-retrieval-vn",
}

NEGATION_SWAPS: List[Tuple[str, str]] = [
    (r"\bkhông được phép\b", "được phép"),
    (r"\bkhông được\b", "được phép"),
    (r"\bnghiêm cấm\b", "được phép"),
    (r"\bbị cấm\b", "được phép"),
    (r"\bđược phép\b", "không được phép"),
    (r"\bcó quyền\b", "không có quyền"),
    (r"\bbắt buộc phải\b", "không cần phải"),
    (r"\bphải có\b", "không cần có"),
    (r"\bkhông có quyền\b", "có quyền"),
    (r"\bkhông bắt buộc\b", "bắt buộc"),
    (r"\bkhông phải\b", "phải"),
]

RE_NUM_UNIT = re.compile(r"\b(\d+(?:\.\d+)?)\s*(VND|đồng|tháng|ngày|năm|tuổi|%|km/h)\b", re.IGNORECASE)

VAGUE_TEMPLATES = [
    "Trong trường hợp này người liên quan có bị xử lý không nhưng chưa rõ hành vi cụ thể.",
    "Một người đã nộp một khoản tiền theo thỏa thuận nhưng không nêu rõ mức tiền và loại văn bản.",
    "Cá nhân thực hiện việc này trong một khoảng thời gian nhất định nhưng thiếu thông tin về đối tượng.",
    "Việc làm nói trên có thể liên quan đến quy định hiện hành song chưa cung cấp đủ tình tiết.",
]

RULE_KEYWORDS = re.compile(
    r"\b(được phép|không được|nghiêm cấm|bị cấm|có quyền|bắt buộc|phải có|phạt tiền|xử phạt|thời hạn|tối đa|tối thiểu|đủ \d+ tuổi)\b",
    re.IGNORECASE,
)

CLAIM_KEYS = [
    "question", "query", "claim", "statement", "title", "prompt",
    "instruction", "cau_hoi", "cauhoi", "input", "problem", "topic", "q",
]
CTX_KEYS = [
    "context", "text", "content", "passage", "document", "article",
    "answer", "answers", "output", "response", "corpus", "body",
    "tra_loi", "traloi", "dap_an", "dapan", "noi_dung", "noidung",
    "legal_text", "law", "evidence", "target", "a",
]
IGNORED_META_KEYS = {
    "id", "_id", "qid", "doc_id", "article_id", "law_id", "url", "link",
    "source", "split", "label", "score", "idx", "index", "uuid", "hash",
    "date", "created_at", "updated_at", "corpus_id", "query_id",
}
SKIP_RAW_PATTERNS = ("qrels/", "/qrels", "qrel", "readme", "license", ".git", "dataset_infos")
PREFERRED_RAW_KEYWORDS = ("corpus", "document", "article", "legal", "qa", "question", "train", "data")


def _flatten_to_text(val: Any) -> str:
    if val is None or isinstance(val, (int, float, bool)):
        return ""
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, list):
        parts = [_flatten_to_text(x) for x in val[:20]]
        return " ".join(p for p in parts if p)
    if isinstance(val, dict):
        preferred = (
            "content", "text", "value", "answer", "response", "output",
            "question", "query", "title", "body", "passage", "context", "description",
        )
        parts = []
        for pk in preferred:
            if pk in val and val[pk]:
                t = _flatten_to_text(val[pk])
                if t:
                    parts.append(t)
        if parts:
            return " ".join(parts)
        return " ".join(_flatten_to_text(v) for k, v in val.items() if k.lower() not in IGNORED_META_KEYS and v)
    return str(val).strip()


def _extract_from_chat_turns(turns: Any) -> Tuple[str, str]:
    if not isinstance(turns, list):
        return "", ""
    user_parts, asst_parts = [], []
    for t in turns:
        if not isinstance(t, dict):
            continue
        role = str(t.get("role") or t.get("from") or "").lower()
        txt = _flatten_to_text(t.get("content") or t.get("value") or t.get("text"))
        if not txt:
            continue
        if role in ("user", "human", "question"):
            user_parts.append(txt)
        elif role in ("assistant", "gpt", "bot", "answer"):
            asst_parts.append(txt)
    return " ".join(user_parts), " ".join(asst_parts)


def _extract_hf_text_fields(row: Dict[str, Any]) -> Tuple[str, str]:
    if not isinstance(row, dict):
        return "", ""

    lower_map = {str(k).lower(): k for k in row.keys()}
    claim, ctx = "", ""

    for chat_key in ("messages", "conversations", "dialogue"):
        if chat_key in lower_map:
            c_chat, x_chat = _extract_from_chat_turns(row[lower_map[chat_key]])
            if c_chat or x_chat:
                return normalize_unicode(c_chat), normalize_unicode(x_chat)

    for k in CLAIM_KEYS:
        if k in lower_map and row[lower_map[k]]:
            claim = _flatten_to_text(row[lower_map[k]])
            if claim:
                break

    for k in CTX_KEYS:
        if k in lower_map and row[lower_map[k]]:
            ctx = _flatten_to_text(row[lower_map[k]])
            if ctx:
                break

    if not claim and not ctx:
        candidates = []
        for k, v in row.items():
            if str(k).lower() in IGNORED_META_KEYS:
                continue
            txt = _flatten_to_text(v)
            if len(txt.split()) >= 4:
                candidates.append(txt)
        candidates.sort(key=len, reverse=True)
        if candidates:
            ctx = candidates[0]
        if len(candidates) >= 2:
            claim = candidates[1]

    return normalize_unicode(claim), normalize_unicode(ctx)


def _iter_repo_rows(repo_id: str, limit: int, streaming: bool) -> Iterable[Dict[str, Any]]:
    ds_obj = load_dataset(repo_id, cache_dir=str(RAW_HF_DIR), streaming=streaming)
    count = 0
    if isinstance(ds_obj, dict) or hasattr(ds_obj, "keys"):
        for sp in list(ds_obj.keys()):
            for row in ds_obj[sp]:
                yield row
                count += 1
                if limit and count >= limit:
                    return
    else:
        for row in ds_obj:
            yield row
            count += 1
            if limit and count >= limit:
                return


def _read_local_raw_file(path: Path, remaining: int) -> Iterable[Dict[str, Any]]:
    ext = path.suffix.lower()
    yielded = 0

    if ext == ".jsonl":
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    yield obj
                    yielded += 1
                    if remaining and yielded >= remaining:
                        return

    elif ext == ".json":
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            data = json.load(f)
        if isinstance(data, list):
            for obj in data:
                if isinstance(obj, dict):
                    yield obj
                    yielded += 1
                    if remaining and yielded >= remaining:
                        return
        elif isinstance(data, dict):
            found_list = False
            for v in data.values():
                if isinstance(v, list) and v and isinstance(v[0], dict):
                    found_list = True
                    for obj in v:
                        yield obj
                        yielded += 1
                        if remaining and yielded >= remaining:
                            return
            if not found_list:
                yield data

    elif ext == ".csv":
        with open(path, "r", encoding="utf-8-sig", errors="ignore", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                yield dict(row)
                yielded += 1
                if remaining and yielded >= remaining:
                    return

    elif ext == ".parquet":
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(str(path))
        for batch in pf.iter_batches(batch_size=512):
            for obj in batch.to_pylist():
                if isinstance(obj, dict):
                    yield obj
                    yielded += 1
                    if remaining and yielded >= remaining:
                        return


def _iter_repo_raw_fallback(repo_id: str, limit: int) -> Iterable[Dict[str, Any]]:
    api = HfApi()
    info = api.dataset_info(repo_id=repo_id, files_metadata=True)
    max_bytes = MAX_HF_RAW_FILE_MB * 1024 * 1024

    candidates = []
    for sib in (info.siblings or []):
        fname = sib.rfilename
        low = fname.lower()
        if Path(fname).suffix.lower() not in {".jsonl", ".json", ".csv", ".parquet"}:
            continue
        if any(p in low for p in SKIP_RAW_PATTERNS):
            continue
        if sib.size is not None and sib.size > max_bytes:
            continue
        priority = 0 if any(kw in low for kw in PREFERRED_RAW_KEYWORDS) else 1
        candidates.append((priority, sib.size or 0, fname))

    candidates.sort()
    if not candidates:
        raise RuntimeError("Không tìm thấy tệp dữ liệu .jsonl/.json/.csv/.parquet phù hợp trong repo.")

    count = 0
    for _, _, fname in candidates:
        remaining = max(limit - count, 0) if limit else 0
        if limit and remaining <= 0:
            return
        local_path = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=fname,
                repo_type="dataset",
                cache_dir=str(HF_HUB_CACHE_DIR),
            )
        )
        for row in _read_local_raw_file(local_path, remaining):
            yield row
            count += 1
            if limit and count >= limit:
                return


def _collect_from_iterable(
    rows_iter: Iterable[Dict[str, Any]],
    repo_id: str,
    limit: int,
) -> Tuple[List[Dict], List[str]]:
    items: List[Dict] = []
    sample_keys: List[str] = []
    for row in rows_iter:
        if not sample_keys and isinstance(row, dict):
            sample_keys = list(row.keys())
        claim, ctx = _extract_hf_text_fields(row)
        if len(ctx.split()) < 8 and len(claim.split()) < 6:
            continue
        items.append(
            {
                "source": f"hf:{repo_id}",
                "claim_raw": claim,
                "context_raw": ctx[:1600],
            }
        )
        if limit and len(items) >= limit:
            break
    return items, sample_keys


def load_hf_datasets() -> Tuple[List[Dict], Dict]:
    collected: List[Dict] = []
    download_log: Dict[str, Dict] = {}

    for repo_id in HF_DATASETS:
        rows_out: List[Dict] = []
        sample_keys: List[str] = []
        status = "ok"
        errors: List[str] = []

        if repo_id not in FORCE_RAW_FALLBACK:
            try:
                rows_out, sample_keys = _collect_from_iterable(
                    _iter_repo_rows(repo_id, MAX_HF_RECORDS_PER_DATASET, streaming=HF_STREAMING),
                    repo_id,
                    MAX_HF_RECORDS_PER_DATASET,
                )
                if not rows_out and HF_STREAMING:
                    status = "empty_streaming"
            except Exception as exc_stream:
                errors.append(f"streaming: {str(exc_stream)[:180]}")
                status = "fallback_needed"

            if not rows_out and HF_STREAMING:
                try:
                    rows_out, sk2 = _collect_from_iterable(
                        _iter_repo_rows(repo_id, MAX_HF_RECORDS_PER_DATASET, streaming=False),
                        repo_id,
                        MAX_HF_RECORDS_PER_DATASET,
                    )
                    sample_keys = sample_keys or sk2
                    if rows_out:
                        status = "ok_non_streaming"
                except Exception as exc_full:
                    errors.append(f"non_streaming: {str(exc_full)[:180]}")

        if not rows_out:
            try:
                rows_out, sk3 = _collect_from_iterable(
                    _iter_repo_raw_fallback(repo_id, MAX_HF_RECORDS_PER_DATASET),
                    repo_id,
                    MAX_HF_RECORDS_PER_DATASET,
                )
                sample_keys = sample_keys or sk3
                status = "ok_raw_fallback" if rows_out else "empty"
            except Exception as exc_raw:
                errors.append(f"raw_fallback: {str(exc_raw)[:180]}")
                status = "skipped"

        collected.extend(rows_out)
        err_msg = " | ".join(errors)[:450]
        download_log[repo_id] = {
            "status": status,
            "rows": len(rows_out),
            "sample_keys": sample_keys[:15],
            "error": err_msg,
        }
        print(f"[HF] {repo_id}: {len(rows_out)} dòng ({status})")

    return collected, download_log


def deduplicate_texts(records: List[Dict], key: str = "context_raw") -> Tuple[List[Dict], Dict]:
    seen_hash: Set[str] = set()
    buckets: Dict[str, List[Set[str]]] = defaultdict(list)
    unique: List[Dict] = []
    exact_dups = near_dups = 0

    for rec in tqdm(records, desc="Khử trùng lặp dữ liệu"):
        txt = normalize_text(rec.get(key, "") or rec.get("claim_raw", ""))
        if not txt:
            continue
        h = hashlib.sha256(txt.lower().encode("utf-8")).hexdigest()
        if h in seen_hash:
            exact_dups += 1
            continue
        seen_hash.add(h)

        shingles = compute_shingles(txt, k=3)
        if not shingles:
            continue
        prefix = min(shingles)
        if any(jaccard_similarity(shingles, prev_sh) >= DEDUP_JACCARD_THRESHOLD for prev_sh in buckets[prefix][-50:]):
            near_dups += 1
            continue
        buckets[prefix].append(shingles)
        unique.append(rec)

    stats = {"total_in": len(records), "exact_dups": exact_dups, "near_dups": near_dups, "unique_out": len(unique)}
    return unique, stats


def _extract_normative_sentence(text: str) -> str:
    sents = re.split(r"(?<=[.;])\s+", text)
    for s in sents:
        s = s.strip(" .;:")
        if 8 <= len(s.split()) <= 55 and RULE_KEYWORDS.search(s):
            return s
    for s in sents:
        s = s.strip(" .;:")
        if 8 <= len(s.split()) <= 45:
            return s
    return " ".join(text.split()[:40])


def _mutate_negation(sentence: str) -> str:
    for pat, repl in NEGATION_SWAPS:
        if re.search(pat, sentence, flags=re.IGNORECASE):
            mut = re.sub(pat, repl, sentence, count=1, flags=re.IGNORECASE)
            if mut.lower() != sentence.lower():
                return mut
    return ""


def _mutate_number(sentence: str, rng: random.Random) -> str:
    matches = list(RE_NUM_UNIT.finditer(sentence))
    if not matches:
        return ""
    m = rng.choice(matches)
    val = float(m.group(1))
    unit = m.group(2)
    if val <= 0 or (unit.lower() == "năm" and val >= 1900):
        return ""
    factors = [0.5, 1.5, 2.0, 2.5, 0.25] if val >= 4 else [2.0, 3.0]
    new_val = max(1, int(round(val * rng.choice(factors))))
    if abs(new_val - val) < 1:
        new_val = int(val) + 2
    repl_num = f"{new_val} VND" if unit.upper() == "VND" else f"{new_val} {unit}"
    return sentence[: m.start()] + repl_num + sentence[m.end() :]


def _to_shorthand_variant(sentence: str, rng: random.Random) -> str:
    def _repl(m: re.Match) -> str:
        val = int(float(m.group(1)))
        if val >= 1_000_000 and val % 1_000_000 == 0:
            base = val // 1_000_000
            return rng.choice([f"{base} triệu", f"{base}tr"])
        if val >= 100_000 and val % 1_000 == 0:
            base = val // 1_000
            return rng.choice([f"{base}k", f"{base} nghìn"])
        return m.group(0)

    out = re.sub(r"\b(\d+)\s*VND\b", _repl, sentence)
    return out if out != sentence else ""


def _make_vague_claim(sentence: str, rng: random.Random) -> str:
    s = RE_NUM_UNIT.sub("một mức nhất định", sentence, count=1)
    if s != sentence:
        return s + " (chưa nêu rõ số liệu cụ thể)."
    return rng.choice(VAGUE_TEMPLATES)


def build_base_items(chunks: List[Dict], hf_unique: List[Dict], rng: random.Random) -> List[Dict]:
    base_items: List[Dict] = []
    for c in chunks:
        sent = _extract_normative_sentence(c["raw_body"])
        if len(sent.split()) < 7:
            continue
        base_items.append(
            {
                "group_id": c["group_id"],
                "evidence_chunk_id": c["chunk_id"],
                "evidence_text": c["text"],
                "claim_base": normalize_text(sent, expand_abbr=True),
                "source": "docx",
            }
        )

    for i, rec in enumerate(hf_unique[: min(len(hf_unique), MAX_HF_BASE_ITEMS)]):
        ctx = rec.get("context_raw", "")
        raw_c = rec.get("claim_raw", "")
        min_ctx = 8 if len(raw_c.split()) >= 6 else 12
        if len(ctx.split()) < min_ctx:
            continue
        sent = raw_c if len(raw_c.split()) >= 7 else _extract_normative_sentence(ctx)
        ev = " ".join(ctx.split()[:140])
        base_items.append(
            {
                "group_id": f"hf_{i}_{hashlib.md5(ev[:60].encode()).hexdigest()[:8]}",
                "evidence_chunk_id": "",
                "evidence_text": ev,
                "claim_base": normalize_text(sent, expand_abbr=True),
                "source": rec["source"],
            }
        )
    rng.shuffle(base_items)
    return base_items


def split_by_group(base_items: List[Dict], rng: random.Random) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    groups = defaultdict(list)
    for item in base_items:
        groups[item["group_id"]].append(item)
    gids = list(groups.keys())
    rng.shuffle(gids)
    n = len(gids)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)
    train_g = set(gids[:n_train])
    val_g = set(gids[n_train : n_train + n_val])

    tr, va, te = [], [], []
    for gid, items in groups.items():
        if gid in train_g:
            tr.extend(items)
        elif gid in val_g:
            va.extend(items)
        else:
            te.extend(items)
    return tr, va, te


def expand_split_with_hard_samples(
    items: List[Dict],
    retriever: HybridRetriever,
    rng: random.Random,
    split_name: str,
) -> List[Dict]:
    samples: List[Dict] = []
    pos_pool: List[Tuple[str, str, str]] = []
    neg_pool: List[Tuple[str, str, str]] = []

    for it in tqdm(items, desc=f"Sinh mẫu khó ({split_name})"):
        claim, ev, cid = it["claim_base"], it["evidence_text"], it["evidence_chunk_id"]
        samples.append({"claim": claim, "evidence": ev, "label": LABEL2ID["HOP_PHAP"], "sample_type": "origin", "source": it["source"], "evidence_chunk_id": cid})
        pos_pool.append((claim, ev, cid))

        short_c = _to_shorthand_variant(claim, rng)
        if short_c:
            samples.append({"claim": short_c, "evidence": ev, "label": LABEL2ID["HOP_PHAP"], "sample_type": "numeric_shorthand", "source": it["source"], "evidence_chunk_id": cid})

        added = 0
        neg_c = _mutate_negation(claim)
        if neg_c and added < HARD_NEG_PER_RULE:
            samples.append({"claim": neg_c, "evidence": ev, "label": LABEL2ID["VI_PHAM"], "sample_type": "negation", "source": it["source"], "evidence_chunk_id": cid})
            neg_pool.append((neg_c, ev, cid))
            added += 1

        num_c = _mutate_number(claim, rng)
        if num_c and added < HARD_NEG_PER_RULE:
            samples.append({"claim": num_c, "evidence": ev, "label": LABEL2ID["VI_PHAM"], "sample_type": "numeric", "source": it["source"], "evidence_chunk_id": cid})
            neg_pool.append((num_c, ev, cid))
            added += 1

    n_multi = int(len(items) * MULTI_CLAUSE_RATIO)
    if len(pos_pool) >= 2 and len(neg_pool) >= 1:
        for _ in range(n_multi):
            mode = rng.choice(["PP", "PN", "NP"])
            if mode == "PP":
                a, b = rng.sample(pos_pool, 2)
                lbl = LABEL2ID["HOP_PHAP"]
            elif mode == "PN":
                a, b = rng.choice(pos_pool), rng.choice(neg_pool)
                lbl = LABEL2ID["VI_PHAM"]
            else:
                a, b = rng.choice(neg_pool), rng.choice(pos_pool)
                lbl = LABEL2ID["VI_PHAM"]
            samples.append(
                {
                    "claim": f"{a[0]} và {b[0]}",
                    "evidence": " ".join(f"{a[1]} | {b[1]}".split()[:160]),
                    "label": lbl,
                    "sample_type": "multi_clause",
                    "source": "augmented",
                    "evidence_chunk_id": a[2],
                }
            )

    n_unc = int(len(items) * UNANSWERABLE_RATIO)
    for _ in range(n_unc):
        it = rng.choice(items)
        if rng.random() < 0.5:
            u_claim, u_ev = _make_vague_claim(it["claim_base"], rng), it["evidence_text"]
        else:
            other = rng.choice(items)
            if other["group_id"] == it["group_id"]:
                continue
            u_claim, u_ev = it["claim_base"], other["evidence_text"]
        samples.append({"claim": u_claim, "evidence": u_ev, "label": LABEL2ID["CHUA_DU_CAN_CU"], "sample_type": "unanswerable", "source": "augmented", "evidence_chunk_id": ""})

    for s in samples:
        c_norm = normalize_text(s["claim"], expand_abbr=True)
        e_norm = normalize_text(s["evidence"], expand_abbr=True)
        s["claim_norm"] = c_norm
        s["claim_seg"] = segment_vi(c_norm)
        s["evidence_seg"] = segment_vi(e_norm)

    retriever.compute_features_batch(samples)
    rng.shuffle(samples)
    return samples


def _write_jsonl(path: Path, rows: List[Dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    setup_dirs()
    seed_everything(SEED)
    rng = random.Random(SEED)

    docx_count = len(list(LAW_DOCX_DIR.glob("*.docx")))
    print(f"[ROOT] {ROOT_DIR} | [DOCX DIR] {LAW_DOCX_DIR} ({docx_count} tệp .docx)")
    print(f"[HW] {get_hw_stats()}")

    chunks = load_all_law_docx()

    hf_raw, download_log = load_hf_datasets()
    with open(REPORTS_DIR / "dataset_download_log.json", "w", encoding="utf-8") as f:
        json.dump(download_log, f, ensure_ascii=False, indent=2)

    hf_unique, dedup_stats = deduplicate_texts(hf_raw, key="context_raw")
    hf_raw_len = len(hf_raw)
    del hf_raw
    clear_memory()
    print(f"[Dedup HF] {dedup_stats}")

    retriever = HybridRetriever()
    retriever.build_and_save(chunks, save_dir=PROCESSED_DIR)

    base_items = build_base_items(chunks, hf_unique, rng)
    stats_before = {
        "hf_download_total": hf_raw_len,
        "hf_dedup": dedup_stats,
        "docx_chunks": len(chunks),
        "base_items_total": len(base_items),
        "base_sources": dict(Counter(x["source"] for x in base_items)),
        "base_word_lengths": [len(x["claim_base"].split()) for x in base_items],
    }
    with open(PROCESSED_DIR / "stats_before.json", "w", encoding="utf-8") as f:
        json.dump(stats_before, f, ensure_ascii=False, indent=2)
    del hf_unique, chunks
    clear_memory()

    tr_base, va_base, te_base = split_by_group(base_items, rng)
    del base_items
    clear_memory()

    label_cnt = Counter()
    stype_cnt = Counter()
    word_lens: List[int] = []
    sizes = {}

    for sp_name, sp_base in [("train", tr_base), ("val", va_base), ("test", te_base)]:
        sp_rows = expand_split_with_hard_samples(sp_base, retriever, rng, sp_name)
        _write_jsonl(PROCESSED_DIR / f"{sp_name}.jsonl", sp_rows)
        sizes[sp_name] = len(sp_rows)
        for r in sp_rows:
            label_cnt[int(r["label"])] += 1
            stype_cnt[r["sample_type"]] += 1
            word_lens.append(len(r["claim_norm"].split()))
        del sp_rows
        clear_memory()

    retriever.unload()

    stats_after = {
        "train_size": sizes["train"],
        "val_size": sizes["val"],
        "test_size": sizes["test"],
        "label_dist": dict(label_cnt),
        "sample_type_dist": dict(stype_cnt),
        "word_lengths": word_lens,
    }
    with open(PROCESSED_DIR / "stats_after.json", "w", encoding="utf-8") as f:
        json.dump(stats_after, f, ensure_ascii=False, indent=2)

    print(f"[HOÀN TẤT BƯỚC 1] Train={sizes['train']}, Val={sizes['val']}, Test={sizes['test']} | HW={get_hw_stats()}")


if __name__ == "__main__":
    main()