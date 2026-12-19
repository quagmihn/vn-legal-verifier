"""Bước 4: Giao diện Streamlit kiểm thử trực tuyến kèm theo dõi VRAM RTX 3050 & RAM."""
import json
from typing import Dict, List
import config

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from transformers import AutoTokenizer

from config import (
    CHECKPOINT_DIR,
    CONF_THRESHOLD_UNCERTAIN,
    FIGURES_DIR,
    HF_CACHE_DIR,
    HYBRID_ALPHA,
    LABEL2ID,
    LABEL_NAMES_VI,
    MAX_SEQ_LEN,
    OCR_BACKEND,
    PROCESSED_DIR,
    REPORTS_DIR,
    RETRIEVAL_MIN_SCORE_UNCERTAIN,
    RRF_K,
    TOP_K_RETRIEVE,
    clear_memory,
    configure_cuda_backend,
    get_device,
    get_hw_stats,
    resolve_amp_dtype,
)
from model import HybridLegalClassifier
from ocr_module import extract_text_from_image, release_ocr_gpu
from query_rewriter import rewrite_and_decompose
from retriever import HybridRetriever, compute_pair_features
from text_norm import is_question, normalize_text, segment_vi

st.set_page_config(page_title="VN Legal AI - Kiểm chứng & Tra cứu pháp luật", layout="wide")


@st.cache_resource
def load_pipeline():
    device = get_device()
    configure_cuda_backend(device)
    amp_dtype = resolve_amp_dtype(device)

    retriever = HybridRetriever()
    retriever.load(PROCESSED_DIR)

    with open(CHECKPOINT_DIR / "best_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"], cache_dir=str(HF_CACHE_DIR))
    model = HybridLegalClassifier(
        model_name=cfg["model_name"],
        num_features=cfg["num_features"],
        hidden_dim=cfg["hidden_dim"],
        num_labels=cfg["num_labels"],
        dropout=cfg["dropout"],
        fusion_type=cfg["fusion_type"],
    ).to(device)
    state = torch.load(CHECKPOINT_DIR / "best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return device, amp_dtype, tokenizer, model, retriever, cfg


def get_full_provision_text(retriever: HybridRetriever, target_chunk: Dict) -> str:
    """Chỉ ghép đầy đủ nội dung của đúng Khoản (hoặc Điểm) liên quan nhất."""
    doc_file = target_chunk.get("doc_file")
    art = target_chunk.get("article_num")
    clause = target_chunk.get("clause_num")
    point = target_chunk.get("point_label")

    # Nếu chunk không có số Điều hoặc số Khoản, hiển thị đúng nội dung chunk đó
    if not art or clause is None:
        return (target_chunk.get("raw_body") or "").strip()

    # Lọc đúng tệp + Điều + Khoản
    matched = [
        ch
        for ch in getattr(retriever, "chunks", [])
        if ch.get("doc_file") == doc_file
        and ch.get("article_num") == art
        and ch.get("clause_num") == clause
    ]

    # Nếu retriever khớp trúng một Điểm cụ thể trong Khoản, chỉ lấy các chunk của Điểm đó
    if point is not None:
        point_matched = [ch for ch in matched if ch.get("point_label") == point]
        if point_matched:
            matched = point_matched

    if not matched:
        return (target_chunk.get("raw_body") or "").strip()

    # Ghép các mảnh liền kề và khử trùng lặp overlap
    parts: List[str] = []
    seen_bodies = set()
    for ch in matched:
        body = (ch.get("raw_body") or "").strip()
        if not body or body in seen_bodies:
            continue
        seen_bodies.add(body)

        if not parts:
            parts.append(body)
        else:
            prev = parts[-1]
            overlap = 0
            max_ov = min(len(prev), len(body), 300)
            for k in range(max_ov, 15, -1):
                if prev.endswith(body[:k]):
                    overlap = k
                    break
            tail = body[overlap:].strip()
            if tail:
                parts.append(tail)

    return "\n\n".join(parts)

@torch.inference_mode()
def predict_single_clause(
    claim: str,
    device: str,
    amp_dtype,
    tokenizer,
    model,
    retriever: HybridRetriever,
    top_k: int,
    alpha: float,
    rrf_k: int,
) -> Dict:
    c_norm = normalize_text(claim, expand_abbr=True)
    c_seg = segment_vi(c_norm)
    hits = retriever.search(c_norm, top_k=top_k, mode="hybrid", alpha=alpha, rrf_k=rrf_k)
    top_hit = hits[0]
    ev_text = top_hit["chunk"]["text"]
    ev_seg = top_hit["chunk"]["text_seg"]

    feats = compute_pair_features(
        claim_norm=c_norm,
        evidence_norm=normalize_text(ev_text, expand_abbr=True),
        bm25_norm=top_hit["bm25_norm"],
        bm25_gap=top_hit["bm25_gap"],
        faiss_sim=top_hit["faiss_sim"],
        faiss_gap=top_hit["faiss_gap"],
        rrf_norm=top_hit["rrf_norm"],
        hybrid_score=top_hit["hybrid_score"],
    )

    enc = tokenizer(
        c_seg,
        ev_seg,
        truncation="longest_first",
        max_length=MAX_SEQ_LEN,
        padding=True,
        pad_to_multiple_of=8 if device == "cuda" else None,
        return_tensors="pt",
    ).to(device)
    feat_t = torch.tensor([feats], dtype=torch.float32, device=device)

    use_amp = (amp_dtype is not None) and device == "cuda"
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        logits = model(enc["input_ids"], enc["attention_mask"], feat_t)
    probs = torch.softmax(logits.float(), dim=-1).squeeze(0).cpu().numpy()
    pred_id = int(np.argmax(probs))

    if top_hit["hybrid_score"] < RETRIEVAL_MIN_SCORE_UNCERTAIN or probs[pred_id] < CONF_THRESHOLD_UNCERTAIN:
        final_id = LABEL2ID["CHUA_DU_CAN_CU"]
    else:
        final_id = pred_id

    return {
        "claim_raw": claim,
        "claim_norm": c_norm,
        "pred_id": final_id,
        "pred_label": LABEL_NAMES_VI[final_id],
        "probs": probs,
        "hits": hits,
        "features": feats,
    }


def render_analysis_result(
    query_text: str,
    mode_choice: str,
    pipeline,
    top_k: int,
    alpha: float,
    rrf_k: int,
    crossout_warnings: List[str] = None,
):
    device, amp_dtype, tokenizer, model, retriever, _ = pipeline
    if not query_text.strip():
        st.warning("Vui lòng nhập nhận định hoặc câu hỏi cần kiểm tra.")
        return

    is_q = (mode_choice == "Tra cứu câu hỏi") or (mode_choice == "Tự động" and is_question(query_text))
    if crossout_warnings:
        for w in crossout_warnings:
            st.warning(f"Lưu ý từ hình ảnh: {w}")

    norm_full = normalize_text(query_text, expand_abbr=True)
    with st.expander("Xem văn bản sau chuẩn hóa (quy đổi số / tiền tệ / viết tắt)", expanded=False):
        st.code(norm_full, language="text")

    if is_q:
        st.subheader("Chế độ tra cứu câu hỏi — Danh sách Điều / Khoản / Điểm tham khảo")
        hits = retriever.search(norm_full, top_k=top_k, mode="hybrid", alpha=alpha, rrf_k=rrf_k)
        for i, h in enumerate(hits, start=1):
            c = h["chunk"]
            title = f"#{i} | {c['doc_code']}"
            if c.get("article_num"):
                title += f" — Điều {c['article_num']}"
            if c.get("clause_num"):
                title += f", Khoản {c['clause_num']}"
            if c.get("point_label"):
                title += f", Điểm {c['point_label']}"
            with st.expander(
                f"{title} (Hybrid: {h['hybrid_score']:.3f} | BM25: {h['bm25_norm']:.3f} | FAISS: {h['faiss_sim']:.3f})",
                expanded=(i <= 2),
            ):
                st.markdown(get_full_provision_text(retriever, c))
                st.caption(f"Tệp nguồn: `{c['doc_file']}` | RRF: {h['rrf_norm']:.5f}")
        return

    rw = rewrite_and_decompose(query_text)
    if rw["used_llm"]:
        with st.expander("Văn bản sau khi chuẩn hóa sang thuật ngữ pháp luật (LLM)", expanded=False):
            for i, c in enumerate(rw["clauses"], 1):
                st.markdown(f"- **Vế {i}:** `{c['legal_text']}`")
    clauses = [c["legal_text"] for c in rw["clauses"]]
    clause_results = [
        predict_single_clause(cl, device, amp_dtype, tokenizer, model, retriever, top_k, alpha, rrf_k)
        for cl in clauses
    ]

    if len(clause_results) == 1:
        final_id = clause_results[0]["pred_id"]
        avg_probs = clause_results[0]["probs"]
    else:
        ids = [r["pred_id"] for r in clause_results]
        if LABEL2ID["VI_PHAM"] in ids:
            final_id = LABEL2ID["VI_PHAM"]
        elif LABEL2ID["CHUA_DU_CAN_CU"] in ids:
            final_id = LABEL2ID["CHUA_DU_CAN_CU"]
        else:
            final_id = LABEL2ID["HOP_PHAP"]
        avg_probs = np.mean([r["probs"] for r in clause_results], axis=0)

    badge_colors = {0: ("#fee2e2", "#b91c1c"), 1: ("#dcfce7", "#15803d"), 2: ("#fef3c7", "#b45309")}
    bg, fg = badge_colors[final_id]
    st.markdown(
        f"<div style='padding:14px 18px;border-radius:10px;background:{bg};border-left:6px solid {fg};'>"
        f"<span style='color:{fg};font-size:20px;font-weight:700;'>Kết luận: {LABEL_NAMES_VI[final_id].upper()}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns([1, 1.3])
    with col1:
        st.bar_chart(pd.DataFrame({"Nhãn": [LABEL_NAMES_VI[i] for i in range(3)], "Xác suất": avg_probs}).set_index("Nhãn"))
    with col2:
        if len(clause_results) > 1:
            st.markdown("**Kiểm tra từng mệnh đề con (logic `AND` — 1 mệnh đề sai thì cả câu vi phạm):**")
            for idx, r in enumerate(clause_results, start=1):
                st.write(f"- Mệnh đề {idx} → **{r['pred_label']}**: {r['claim_norm']}")
        else:
            f = clause_results[0]["features"]
            st.markdown("**Tín hiệu Hybrid đưa vào mô hình:**")
            st.caption(
                f"BM25_norm: `{f[0]:.3f}` | FAISS_sim: `{f[2]:.3f}` | RRF_norm: `{f[4]:.3f}` | "
                f"Khớp số: `{f[6]:.2f}` | Lệch số: `{int(f[7])}` | Đảo phủ định: `{int(f[8])}` | Overlap F1: `{f[9]:.3f}`"
            )

    st.subheader("Điều / Khoản / Điểm đối chiếu nổi bật")
    if final_id == LABEL2ID["VI_PHAM"]:
        target_results = [r for r in clause_results if r["pred_id"] == LABEL2ID["VI_PHAM"]]
        st.caption("Câu có mệnh đề vi phạm — chỉ hiển thị đầy đủ căn cứ của vế **Vi phạm** (đã ẩn các vế đúng).")
    elif final_id == LABEL2ID["CHUA_DU_CAN_CU"]:
        target_results = [r for r in clause_results if r["pred_id"] == LABEL2ID["CHUA_DU_CAN_CU"]]
    else:
        target_results = clause_results

    shown_keys = set()
    for r in target_results:
        for h in r["hits"][:3]:
            c = h["chunk"]
            dedup_key = (c.get("doc_file"), c.get("article_num"), c.get("clause_num"), c.get("point_label"))
            if dedup_key in shown_keys:
                continue
            shown_keys.add(dedup_key)
            title = f"{c['doc_code']}" + (f" — Điều {c['article_num']}" if c.get("article_num") else "")
            if c.get("clause_num"):
                title += f", Khoản {c['clause_num']}"
            if c.get("point_label"):
                title += f", Điểm {c['point_label']}"
            with st.expander(
                f"{title} | Hybrid={h['hybrid_score']:.3f} (BM25={h['bm25_norm']:.3f}, FAISS={h['faiss_sim']:.3f})"
            ):
                st.write(get_full_provision_text(retriever, c))
                st.caption(f"Tệp nguồn: `{c['doc_file']}`")


def main():
    st.title("Hệ thống Phân loại Nhận định & Tra cứu Pháp luật Việt Nam")
    st.caption("Hybrid PhoBERT (PyTorch-CUDA AMP) + BM25 + FAISS/GPU + GELU / Focal Loss + OCR Tiếng Việt")

    try:
        pipeline = load_pipeline()
    except Exception as exc:
        st.error(f"Chưa nạp được mô hình/chỉ mục. Hãy chạy `preprocess.py` và `train.py` trước.\nChi tiết: {exc}")
        return

    device, amp_dtype, _, _, _, cfg = pipeline
    hw = get_hw_stats()

    with st.sidebar:
        st.header("Cấu hình truy xuất")
        mode_choice = st.radio("Chế độ phân tích", ["Tự động", "Phân loại nhận định", "Tra cứu câu hỏi"])
        top_k = st.slider("Top-K Điều/Khoản tham khảo", 1, 10, TOP_K_RETRIEVE)
        alpha = st.slider("Trọng số BM25 (alpha)", 0.0, 1.0, float(cfg.get("hybrid_alpha", HYBRID_ALPHA)), 0.05)
        rrf_k = st.number_input("RRF_K", min_value=10, max_value=120, value=int(cfg.get("rrf_k", RRF_K)), step=10)
        ocr_choice = st.selectbox("OCR backend", ["easyocr", "tesseract"], index=0 if OCR_BACKEND == "easyocr" else 1)

        st.divider()
        st.subheader("Tài nguyên phần cứng")
        st.caption(f"Thiết bị: `{hw['gpu_name']}` (`{amp_dtype or 'fp32'}`)")
        st.progress(
            min(hw["vram_used_gb"] / max(hw["vram_total_gb"], 1e-3), 1.0) if hw["vram_total_gb"] else 0.0,
            text=f"VRAM: {hw['vram_used_gb']:.2f} / {hw['vram_total_gb']:.2f} GB",
        )
        st.progress(
            min(hw["ram_used_gb"] / max(hw["ram_total_gb"], 1e-3), 1.0) if hw["ram_total_gb"] else 0.0,
            text=f"RAM: {hw['ram_used_gb']:.2f} / {hw['ram_total_gb']:.2f} GB",
        )
        if st.button("Dọn cache VRAM & RAM"):
            release_ocr_gpu()
            clear_memory(device)
            st.rerun()

        st.caption(
            f"Fusion: `{cfg['fusion_type']}` | Loss: `{cfg['loss_type']}` | Best Epoch: `{cfg['best_epoch']}` (Val F1: `{cfg['best_val_f1']:.4f}`)"
        )

    tab1, tab2, tab3 = st.tabs(["Kiểm thử văn bản", "Truy vấn bằng hình ảnh (OCR)", "Báo cáo & Biểu đồ"])

    with tab1:
        query = st.text_area(
            "Nhập câu nhận định, tình huống hoặc câu hỏi pháp luật:",
            height=110,
            placeholder="Ví dụ: Người đi xe máy không đội mũ bảo hiểm và phạt tiền 200k là đúng quy định...",
        )
        if st.button("Phân tích văn bản", type="primary"):
            render_analysis_result(query, mode_choice, pipeline, top_k, alpha, int(rrf_k))

    with tab2:
        uploaded = st.file_uploader(
            "Tải ảnh tiếng Việt (ảnh bài báo, văn bản, ảnh có dấu X / gạch bỏ):",
            type=["png", "jpg", "jpeg", "webp"],
        )
        extra_query = st.text_input("Câu hỏi / nhận định bổ sung (tùy chọn):")
        if uploaded is not None:
            pil_img = Image.open(uploaded)
            if st.button("Trích xuất chữ tiếng Việt từ ảnh"):
                with st.spinner("Đang tiền xử lý ảnh & nhận dạng tiếng Việt (tự xả OCR VRAM sau khi xong)..."):
                    st.session_state["ocr_result"] = extract_text_from_image(pil_img, backend=ocr_choice)

            ocr_res = st.session_state.get("ocr_result")
            if ocr_res:
                c1, c2, c3 = st.columns(3)
                c1.image(pil_img, caption="Ảnh gốc", use_container_width=True)
                c2.image(ocr_res["preprocessed_gray"], caption="Sau CLAHE & giới hạn cạnh", use_container_width=True)
                c3.image(ocr_res["crossout"]["annotated_bgr"][:, :, ::-1], caption="Phát hiện dấu X / gạch bỏ", use_container_width=True)
                for w in ocr_res["crossout"]["warnings"]:
                    st.warning(w)
                st.caption(f"Engine đã dùng: `{ocr_res['backend_used']}`")

                edited_text = st.text_area(
                    "Văn bản trích xuất (có thể chỉnh sửa trước khi phân tích):",
                    value=ocr_res["raw_text"],
                    height=120,
                )
                if st.button("Đẩy sang nhánh chính để phân tích", type="primary"):
                    combined = f"{extra_query.strip()}. {edited_text.strip()}".strip(". ") if extra_query.strip() else edited_text
                    render_analysis_result(
                        combined,
                        mode_choice,
                        pipeline,
                        top_k,
                        alpha,
                        int(rrf_k),
                        crossout_warnings=ocr_res["crossout"]["warnings"],
                    )

    with tab3:
        metrics_path = REPORTS_DIR / "eval_metrics.json"
        if metrics_path.exists():
            with open(metrics_path, "r", encoding="utf-8") as f:
                m = json.load(f)
            mc = st.columns(5)
            mc[0].metric("Accuracy", f"{m['accuracy']:.4f}")
            mc[1].metric("Macro-F1", f"{m['macro_f1']:.4f}")
            mc[2].metric("Precision", f"{m['macro_precision']:.4f}")
            mc[3].metric("Recall", f"{m['macro_recall']:.4f}")
            mc[4].metric("Tốc độ", f"{m.get('throughput_samples_per_sec', 0):.1f} m/s")
        else:
            st.info("Chưa có `reports/eval_metrics.json`. Hãy chạy `python src/evaluate.py`.")

        for fig_file in sorted(FIGURES_DIR.glob("*.png")):
            st.image(str(fig_file), caption=fig_file.name, use_container_width=True)


if __name__ == "__main__":
    main()