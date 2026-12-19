"""Hybrid Retrieval: GPU Sparse-CSR BM25 + Bi-Encoder tiếng Việt (FAISS / GPU Matmul) + RRF."""
import json
import math
import pickle
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

import faiss
import numpy as np
import torch
from rank_bm25 import BM25Okapi
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()

from config import (
    BM25_B,
    BM25_K1,
    BM25_NORM_SCALE,
    EMBED_BATCH_SIZE,
    EMBEDDING_FALLBACK_NAME,
    EMBEDDING_MODEL_NAME,
    GPU_RETRIEVAL_MAX_CHUNKS,
    HF_CACHE_DIR,
    HYBRID_ALPHA,
    MAX_SEQ_LEN,
    PHOBERT_MODEL_NAME,
    PROCESSED_DIR,
    RRF_K,
    TOP_K_RETRIEVE,
    USE_GPU_RETRIEVAL,
    clear_memory,
    configure_cuda_backend,
    get_device,
    resolve_amp_dtype,
)
from text_norm import (
    compute_numeric_features,
    detect_polarity_conflict,
    expand_legal_query,
    lexical_overlap_f1,
    normalize_text,
    segment_vi,
    tokenize_bm25,
)


def _mean_pool_l2(last_hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1).expand(last_hidden.size()).float()
    summed = torch.sum(last_hidden.float() * m, dim=1)
    denom = torch.clamp(m.sum(dim=1), min=1e-9)
    vec = summed / denom
    return torch.nn.functional.normalize(vec, p=2, dim=1)


def _load_embedding_model(preferred_name: str, cache_dir: str, device: str):
    candidates = [preferred_name, EMBEDDING_FALLBACK_NAME, PHOBERT_MODEL_NAME]
    seen = set()
    for name in candidates:
        if not name or name in seen:
            continue
        seen.add(name)
        try:
            tok = AutoTokenizer.from_pretrained(name, cache_dir=cache_dir)
            mdl = AutoModel.from_pretrained(name, cache_dir=cache_dir).to(device)
            mdl.eval()
            print(f"[Retriever] Đã nạp mô hình embedding: {name}")
            return name, tok, mdl
        except Exception as exc:
            print(f"[Retriever] Không nạp được {name} ({str(exc)[:100]}), thử fallback...")
    raise RuntimeError("Không thể nạp bất kỳ mô hình embedding nào cho Retriever.")


class GPUBM25Index:
    """Ma trận thưa CSR BM25Okapi trên GPU CUDA (~20MB VRAM), nhanh hơn CPU ~500x."""

    def __init__(self, bm25: BM25Okapi, device: str):
        self.device = device
        self.num_docs = int(bm25.corpus_size)
        self.vocab: Dict[str, int] = {tok: idx for idx, tok in enumerate(bm25.idf.keys())}
        self.vocab_size = len(self.vocab)

        idf_arr = np.zeros(self.vocab_size, dtype=np.float32)
        for tok, idx in self.vocab.items():
            idf_arr[idx] = float(bm25.idf[tok])

        avgdl = float(bm25.avgdl) if bm25.avgdl > 0 else 1.0
        k1 = float(bm25.k1)
        b = float(bm25.b)

        crow = [0]
        cols: List[int] = []
        vals: List[float] = []

        for d_idx, doc_freqs in enumerate(bm25.doc_freqs):
            dl = float(bm25.doc_len[d_idx])
            norm_factor = k1 * (1.0 - b + b * (dl / avgdl))
            pairs = []
            for tok, tf in doc_freqs.items():
                v_idx = self.vocab.get(tok)
                if v_idx is None:
                    continue
                tf_f = float(tf)
                w = idf_arr[v_idx] * (tf_f * (k1 + 1.0)) / (tf_f + norm_factor)
                if w > 0.0:
                    pairs.append((v_idx, w))
            pairs.sort(key=lambda x: x[0])
            for v_idx, w in pairs:
                cols.append(v_idx)
                vals.append(w)
            crow.append(len(cols))

        crow_t = torch.tensor(crow, dtype=torch.int64, device=device)
        col_t = torch.tensor(cols, dtype=torch.int64, device=device)
        val_t = torch.tensor(vals, dtype=torch.float32, device=device)
        self.doc_term_csr = torch.sparse_csr_tensor(
            crow_t,
            col_t,
            val_t,
            size=(self.num_docs, self.vocab_size),
            device=device,
        )

    @torch.inference_mode()
    def batch_top2_scores(self, tokenized_queries: List[List[str]], batch_size: int = 512) -> tuple[np.ndarray, np.ndarray]:
        """Trả về (top1_raw, top2_raw) cho toàn bộ truy vấn chỉ trong vài giây trên GPU."""
        n = len(tokenized_queries)
        top1_all = np.zeros(n, dtype=np.float32)
        top2_all = np.zeros(n, dtype=np.float32)
        if n == 0 or self.num_docs == 0 or self.vocab_size == 0:
            return top1_all, top2_all

        for start in range(0, n, batch_size):
            sub = tokenized_queries[start : start + batch_size]
            bsz = len(sub)
            rows, cols, vals = [], [], []
            for r_idx, toks in enumerate(sub):
                if not toks:
                    continue
                counts = Counter(toks)
                for tok, cnt in counts.items():
                    v_idx = self.vocab.get(tok)
                    if v_idx is not None:
                        rows.append(r_idx)
                        cols.append(v_idx)
                        vals.append(float(cnt))
            if not rows:
                continue

            q_dense = torch.zeros((self.vocab_size, bsz), dtype=torch.float32, device=self.device)
            q_dense[
                torch.tensor(cols, dtype=torch.long, device=self.device),
                torch.tensor(rows, dtype=torch.long, device=self.device),
            ] = torch.tensor(vals, dtype=torch.float32, device=self.device)

            # [num_docs, vocab] @ [vocab, bsz] -> [num_docs, bsz]
            scores_t = torch.sparse.mm(self.doc_term_csr, q_dense).t()
            k = min(2, self.num_docs)
            topk_vals = torch.topk(scores_t, k=k, dim=1).values.cpu().numpy()
            top1_all[start : start + bsz] = topk_vals[:, 0]
            if k > 1:
                top2_all[start : start + bsz] = topk_vals[:, 1]
        return top1_all, top2_all


class HybridRetriever:
    def __init__(self, model_name: Optional[str] = None, device: Optional[str] = None):
        self.model_name = model_name or EMBEDDING_MODEL_NAME
        self.device = device or get_device()
        configure_cuda_backend(self.device)
        self.amp_dtype = resolve_amp_dtype(self.device)

        self.tokenizer = None
        self.encoder = None
        self.loaded_model_name: str = ""

        self.chunks: List[Dict] = []
        self.bm25: Optional[BM25Okapi] = None
        self._gpu_bm25: Optional[GPUBM25Index] = None
        self.faiss_index: Optional[faiss.IndexFlatIP] = None
        self.embeddings: Optional[np.ndarray] = None
        self._gpu_embeddings: Optional[torch.Tensor] = None

    def _ensure_encoder(self) -> None:
        if self.encoder is None:
            name, tok, mdl = _load_embedding_model(self.model_name, str(HF_CACHE_DIR), self.device)
            self.loaded_model_name = name
            self.tokenizer = tok
            self.encoder = mdl

    def _sync_gpu_indexes(self) -> None:
        if (
            USE_GPU_RETRIEVAL
            and self.device == "cuda"
            and self.embeddings is not None
            and len(self.embeddings) <= GPU_RETRIEVAL_MAX_CHUNKS
            and self._gpu_embeddings is None
        ):
            self._gpu_embeddings = torch.from_numpy(self.embeddings).to(
                device=self.device, dtype=torch.float16
            )
        if self.device == "cuda" and self.bm25 is not None and self._gpu_bm25 is None:
            self._gpu_bm25 = GPUBM25Index(self.bm25, self.device)

    @torch.inference_mode()
    def encode_texts(self, texts: List[str], batch_size: int = EMBED_BATCH_SIZE, desc: str = "") -> np.ndarray:
        self._ensure_encoder()
        n = len(texts)
        if n == 0:
            return np.zeros((0, 768), dtype=np.float32)

        # An toàn VRAM 6GB: giới hạn batch tối đa 24 cho Bi-Encoder
        safe_bs = min(batch_size, 24) if self.device == "cuda" else batch_size
        order = np.argsort([len(t) for t in texts])
        sorted_texts = [texts[i] for i in order]
        use_amp = (self.amp_dtype is not None) and self.device == "cuda"

        feats_sorted = []
        rng = range(0, n, safe_bs)
        if desc:
            rng = tqdm(rng, desc=desc, total=math.ceil(n / safe_bs))

        for start in rng:
            batch_txt = sorted_texts[start : start + safe_bs]
            enc = self.tokenizer(
                batch_txt,
                padding=True,
                truncation=True,
                max_length=MAX_SEQ_LEN,
                return_tensors="pt",
            )
            ids = enc["input_ids"].to(self.device, non_blocking=True)
            mask = enc["attention_mask"].to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=use_amp):
                out = self.encoder(input_ids=ids, attention_mask=mask)
            vec = _mean_pool_l2(out.last_hidden_state, mask)
            feats_sorted.append(vec.cpu().numpy().astype(np.float32))

        mat_sorted = np.vstack(feats_sorted)
        mat = np.empty_like(mat_sorted)
        mat[order] = mat_sorted
        return mat

    def _bm25_norm(self, raw_score: float) -> float:
        return float(math.tanh(max(raw_score, 0.0) / BM25_NORM_SCALE))

    def _dense_scores(self, q_vec: np.ndarray) -> np.ndarray:
        if self._gpu_embeddings is not None:
            qt = torch.from_numpy(q_vec).to(device=self.device, dtype=torch.float16)
            scores = torch.matmul(self._gpu_embeddings, qt.squeeze(0))
            return scores.float().cpu().numpy()
        return (self.embeddings @ q_vec[0]).astype(np.float32)

    def build_and_save(self, chunks: List[Dict], save_dir: Path = PROCESSED_DIR) -> None:
        save_dir.mkdir(parents=True, exist_ok=True)
        self.chunks = chunks

        with open(save_dir / "law_chunks.jsonl", "w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")

        tokenized_corpus = [tokenize_bm25(c["text"]) for c in chunks]
        self.bm25 = BM25Okapi(tokenized_corpus, k1=BM25_K1, b=BM25_B)
        with open(save_dir / "bm25_index.pkl", "wb") as f:
            pickle.dump(self.bm25, f)

        seg_texts = [segment_vi(normalize_text(c["text"], expand_abbr=True)) for c in chunks]
        self.embeddings = self.encode_texts(seg_texts, desc="Mã hóa kho luật (Bi-Encoder GPU)")
        dim = self.embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dim)
        self.faiss_index.add(self.embeddings)
        faiss.write_index(self.faiss_index, str(save_dir / "faiss.index"))
        np.save(save_dir / "corpus_embeddings.npy", self.embeddings)
        self._sync_gpu_indexes()

        meta = {"embedding_model": self.loaded_model_name, "num_chunks": len(chunks), "dim": int(dim)}
        with open(save_dir / "retriever_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        print(
            f"[Retriever] Đã lưu {len(chunks)} chunks | model={self.loaded_model_name} | "
            f"GPU_Dense={self._gpu_embeddings is not None} | GPU_BM25={self._gpu_bm25 is not None}"
        )

    def load(self, load_dir: Path = PROCESSED_DIR) -> None:
        self.chunks = []
        with open(load_dir / "law_chunks.jsonl", "r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    self.chunks.append(json.loads(ln))
        with open(load_dir / "bm25_index.pkl", "rb") as f:
            self.bm25 = pickle.load(f)
        self.faiss_index = faiss.read_index(str(load_dir / "faiss.index"))
        emb_path = load_dir / "corpus_embeddings.npy"
        if emb_path.exists():
            self.embeddings = np.load(emb_path).astype(np.float32)
        else:
            self.embeddings = None

        meta_path = load_dir / "retriever_meta.json"
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                saved_name = meta.get("embedding_model")
                if saved_name:
                    self.model_name = saved_name
            except Exception:
                pass
        self._sync_gpu_indexes()

    def search(
        self,
        query_raw: str,
        top_k: int = TOP_K_RETRIEVE,
        alpha: float = HYBRID_ALPHA,
        rrf_k: int = RRF_K,
        mode: str = "hybrid",
    ) -> List[Dict]:
        if not self.chunks:
            return []
        if mode == "bm25":
            q_expanded = expand_legal_query(query_raw)
            scores = np.asarray(self.bm25.get_scores(tokenize_bm25(q_expanded)), dtype=np.float32)
            top_idx = np.argsort(-scores)[:top_k]
            return [
                {
                    "chunk_idx": int(i),
                    "chunk": self.chunks[int(i)],
                    "bm25_norm": self._bm25_norm(float(scores[int(i)])),
                    "faiss_sim": 0.0,
                    "rrf_norm": 0.0,
                    "hybrid_score": self._bm25_norm(float(scores[int(i)])),
                }
                for i in top_idx
            ]
        if mode == "faiss":
            q_expanded = expand_legal_query(query_raw)
            q_vec = self.encode_texts([segment_vi(q_expanded)], batch_size=1)
            if self._gpu_embeddings is not None or self.embeddings is not None:
                sc = self._dense_scores(q_vec)
                top_idx = np.argsort(-sc)[:top_k]
                top_sc = [float(sc[int(i)]) for i in top_idx]
            else:
                d_scores, d_indices = self.faiss_index.search(q_vec, top_k)
                top_idx = [int(i) for i in d_indices[0] if i >= 0]
                top_sc = [float(s) for i, s in zip(d_indices[0], d_scores[0]) if i >= 0]
            return [
                {
                    "chunk_idx": int(i),
                    "chunk": self.chunks[int(i)],
                    "bm25_norm": 0.0,
                    "faiss_sim": s,
                    "rrf_norm": 0.0,
                    "hybrid_score": s,
                }
                for i, s in zip(top_idx, top_sc)
            ]
        q_norm = normalize_text(query_raw, expand_abbr=True)
        q_expanded = expand_legal_query(query_raw)
        q_toks = tokenize_bm25(q_expanded)
        bm25_raw = np.asarray(self.bm25.get_scores(q_toks), dtype=np.float32)

        q_seg = segment_vi(q_expanded)
        q_vec = self.encode_texts([q_seg], batch_size=1)
        if self._gpu_embeddings is not None or self.embeddings is not None:
            dense_scores = self._dense_scores(q_vec)
            d_rank_idx = np.argsort(-dense_scores)[: max(top_k * 8, 40)]
            dense_map = {int(i): float(dense_scores[i]) for i in d_rank_idx}
        else:
            pool_k = min(max(top_k * 8, 40), len(self.chunks))
            d_scores, d_indices = self.faiss_index.search(q_vec, pool_k)
            d_rank_idx = d_indices[0]
            dense_map = {int(i): float(s) for i, s in zip(d_indices[0], d_scores[0]) if i >= 0}

        b_rank_idx = np.argsort(-bm25_raw)[: max(top_k * 8, 40)]
        cand_ids = list(dict.fromkeys([int(i) for i in b_rank_idx] + [int(i) for i in d_rank_idx if i >= 0]))

        b_pos = {int(i): r for r, i in enumerate(b_rank_idx, start=1)}
        d_pos = {int(i): r for r, i in enumerate(d_rank_idx, start=1) if i >= 0}

        bm25_sorted = np.sort(bm25_raw)[::-1]
        b_gap = self._bm25_norm(float(bm25_sorted[0])) - (
            self._bm25_norm(float(bm25_sorted[1])) if len(bm25_sorted) > 1 else 0.0
        )
        d_vals = sorted(dense_map.values(), reverse=True)
        d_gap = float(d_vals[0] - d_vals[1]) if len(d_vals) > 1 else 0.0

        results = []
        for idx in cand_ids:
            ch = self.chunks[idx]
            b_n = self._bm25_norm(float(bm25_raw[idx]))
            f_s = dense_map.get(idx, 0.0)
            rrf = (1.0 / (rrf_k + b_pos.get(idx, 9999))) + (1.0 / (rrf_k + d_pos.get(idx, 9999)))
            rrf_norm = rrf / (2.0 / (rrf_k + 1.0))
            hybrid = alpha * b_n + (1.0 - alpha) * max(f_s, 0.0)

            ev_norm = normalize_text(ch["text"], expand_abbr=True)
            num_ratio, num_mis = compute_numeric_features(q_norm, ev_norm)
            neg_xor = detect_polarity_conflict(q_norm, ev_norm)
            lex_f1 = lexical_overlap_f1(q_expanded, ev_norm)

            results.append(
                {
                    "chunk_idx": idx,
                    "chunk": ch,
                    "bm25_norm": b_n,
                    "bm25_gap": float(b_gap),
                    "faiss_sim": float(f_s),
                    "faiss_gap": float(d_gap),
                    "rrf_norm": float(rrf_norm),
                    "hybrid_score": float(hybrid),
                    "numeric_match_ratio": num_ratio,
                    "numeric_mismatch": num_mis,
                    "neg_xor": neg_xor,
                    "lex_f1": lex_f1,
                    "hybrid_features": [
                        b_n, float(b_gap), float(f_s), float(d_gap),
                        float(rrf_norm), float(hybrid),
                        num_ratio, num_mis, neg_xor, lex_f1,
                    ],
                }
            )

        results.sort(key=lambda x: (x["rrf_norm"], x["hybrid_score"]), reverse=True)
        return results[:top_k]

    def search_only(self, query_raw: str, mode: str = "hybrid", top_k: int = 5) -> List[int]:
        q_expanded = expand_legal_query(query_raw)
        if mode == "bm25":
            scores = self.bm25.get_scores(tokenize_bm25(q_expanded))
            return [int(i) for i in np.argsort(-scores)[:top_k]]
        if mode == "faiss":
            q_vec = self.encode_texts([segment_vi(q_expanded)], batch_size=1)
            if self._gpu_embeddings is not None or self.embeddings is not None:
                sc = self._dense_scores(q_vec)
                return [int(i) for i in np.argsort(-sc)[:top_k]]
            _, idx = self.faiss_index.search(q_vec, top_k)
            return [int(i) for i in idx[0] if i >= 0]
        return [r["chunk_idx"] for r in self.search(query_raw, top_k=top_k)]

    def compute_features_batch(
        self,
        samples: List[Dict],
        alpha: float = HYBRID_ALPHA,
        rrf_k: int = RRF_K,
    ) -> None:
        """Tính 10 đặc trưng lai bằng GPU Sparse-CSR BM25 + GPU Bi-Encoder + đa luồng CPU."""
        if not samples:
            return
        self._sync_gpu_indexes()

        c_segs = [segment_vi(expand_legal_query(s["claim_norm"])) for s in samples]
        e_segs = [s["evidence_seg"] for s in samples]

        c_vecs = self.encode_texts(c_segs, desc="Embed claims (GPU)")
        e_vecs = self.encode_texts(e_segs, desc="Embed evidences (GPU)")
        pair_cos = np.sum(c_vecs * e_vecs, axis=1)

        if self._gpu_embeddings is not None:
            top2_gaps = np.zeros(len(samples), dtype=np.float32)
            for start in range(0, len(samples), 256):
                qb = torch.from_numpy(c_vecs[start : start + 256]).to(device=self.device, dtype=torch.float16)
                sims = torch.matmul(qb, self._gpu_embeddings.t())
                top2 = torch.topk(sims, k=min(2, sims.size(1)), dim=1).values.float().cpu().numpy()
                top2_gaps[start : start + 256] = (top2[:, 0] - top2[:, 1]) if top2.shape[1] > 1 else top2[:, 0]
        else:
            top2_gaps = np.full(len(samples), 0.05, dtype=np.float32)

        # Tokenize đa luồng CPU + nhân ma trận thưa BM25 CSR trên GPU (vài giây cho 31k mẫu)
        with ThreadPoolExecutor(max_workers=4) as ex:
            tok_queries = list(ex.map(lambda s: tokenize_bm25(expand_legal_query(s["claim_norm"])), samples))

        if self._gpu_bm25 is not None:
            b_top1, b_top2 = self._gpu_bm25.batch_top2_scores(tok_queries, batch_size=512)
        else:
            b_top1 = np.zeros(len(samples), dtype=np.float32)
            b_top2 = np.zeros(len(samples), dtype=np.float32)
            for i, toks in enumerate(tqdm(tok_queries, desc="BM25 (CPU fallback)")):
                raw_sc = self.bm25.get_scores(toks)
                if len(raw_sc) >= 2:
                    t2 = np.partition(raw_sc, -2)[-2:]
                    b_top1[i], b_top2[i] = float(max(t2)), float(min(t2))
                elif len(raw_sc) == 1:
                    b_top1[i] = float(raw_sc[0])

        def _build_pair_features(i: int) -> List[float]:
            s = samples[i]
            c_norm = s["claim_norm"]
            e_norm = normalize_text(s["evidence"], expand_abbr=True)
            b_n = self._bm25_norm(float(b_top1[i]))
            b_gap = b_n - self._bm25_norm(float(b_top2[i]))
            f_s = float(pair_cos[i])
            f_gap = float(top2_gaps[i])
            rrf_norm = float(min(max((b_n + max(f_s, 0.0)) / 2.0, 0.0), 1.0))
            hybrid = alpha * b_n + (1.0 - alpha) * max(f_s, 0.0)
            num_ratio, num_mis = compute_numeric_features(c_norm, e_norm)
            neg_xor = detect_polarity_conflict(c_norm, e_norm)
            lex_f1 = lexical_overlap_f1(c_norm, e_norm)
            return [
                b_n, float(b_gap), f_s, f_gap, rrf_norm, float(hybrid),
                num_ratio, num_mis, neg_xor, lex_f1,
            ]

        with ThreadPoolExecutor(max_workers=4) as ex:
            all_feats = list(tqdm(ex.map(_build_pair_features, range(len(samples))), total=len(samples), desc="Tổng hợp 10 đặc trưng lai"))

        for s, feats in zip(samples, all_feats):
            s["hybrid_features"] = feats

    def unload(self) -> None:
        self.encoder = None
        self.tokenizer = None
        self._gpu_embeddings = None
        self._gpu_bm25 = None
        clear_memory(self.device)

def compute_pair_features(
    claim_norm: str,
    evidence_norm: str,
    bm25_norm: float = 0.0,
    bm25_gap: float = 0.0,
    faiss_sim: float = 0.0,
    faiss_gap: float = 0.0,
    rrf_norm: float = 0.0,
    hybrid_score: float = 0.0,
) -> List[float]:
    """Hàm tương thích cho app.py: tính 10 đặc trưng lai cho 1 cặp (claim, evidence)."""
    num_ratio, num_mis = compute_numeric_features(claim_norm, evidence_norm)
    neg_xor = detect_polarity_conflict(claim_norm, evidence_norm)
    lex_f1 = lexical_overlap_f1(claim_norm, evidence_norm)
    return [
        float(bm25_norm), float(bm25_gap), float(faiss_sim), float(faiss_gap),
        float(rrf_norm), float(hybrid_score),
        float(num_ratio), float(num_mis), float(neg_xor), float(lex_f1),
    ]