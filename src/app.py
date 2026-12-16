import re
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
from PIL import Image
from transformers import AutoTokenizer

from model import (
    E5_MODEL_NAME,
    LABEL_NAMES,
    PHOBERT_MODEL_NAME,
    HybridLegalRetriever,
    LegalMultimodalVerifier,
    analyze_image_cues,
    get_image_transform,
    segment_vietnamese,
)
from vietnamese_ocr import VietnameseOCREngine

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
FIGURES_DIR = BASE_DIR / "reports" / "figures"

st.set_page_config(
    page_title="Hệ thống Kiểm chứng Pháp luật Việt Nam (Multimodal AI)",
    page_icon="⚖️",
    layout="wide",
)


@st.cache_resource
def load_ocr_engine(use_gpu: bool):
    return VietnameseOCREngine(use_gpu=use_gpu)


@st.cache_resource
def load_system():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = MODELS_DIR / "best_legal_fusion.pth"
    if not ckpt_path.exists():
        fallback_ckpt = MODELS_DIR / "test" / "enhancements" / "03_gamma1.5_weighted.pth"
        if not fallback_ckpt.exists():
            return None
        ckpt_path = fallback_ckpt

    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt["config"]

    model = LegalMultimodalVerifier(
        num_classes=cfg["num_classes"],
        fusion_mode=cfg["fusion_mode"],
        vision_backbone=cfg["vision_backbone"],
        freeze_layers=cfg["freeze_layers"],
        activation_name=cfg["activation_name"],
        dropout=cfg["dropout"],
        pretrained_vision=False,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    use_e5 = cfg["fusion_mode"] in {"dual_transformer", "e5_only"}
    use_pho = cfg["fusion_mode"] in {"dual_transformer", "phobert_only"}

    e5_tok = AutoTokenizer.from_pretrained(E5_MODEL_NAME)
    pho_tok = AutoTokenizer.from_pretrained(PHOBERT_MODEL_NAME) if use_pho else None
    img_tf = get_image_transform()

    retriever = HybridLegalRetriever(MODELS_DIR, PROCESSED_DIR / "legal_kb.parquet")
    has_kb = retriever.load()

    return {
        "device": device,
        "cfg": cfg,
        "ckpt_name": ckpt_path.name,
        "model": model,
        "e5_tok": e5_tok,
        "pho_tok": pho_tok,
        "img_tf": img_tf,
        "retriever": retriever if has_kb else None,
        "best_val_f1": ckpt.get("best_val_f1", 0.0),
    }


def extract_claims_from_text(raw_text: str, max_claims: int = 5) -> List[str]:
    cleaned = re.sub(r"\s+", " ", raw_text).strip()
    if len(cleaned) <= 260:
        return [cleaned] if cleaned else []

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if len(s.strip()) >= 25]
    if not sentences:
        return [cleaned[:320]]
    legal_hints = ("được", "phải", "cấm", "phạt", "tuổi", "ngày", "tháng", "năm", "đồng", "triệu", "quyền", "luật", "nghị định")
    scored = sorted(
        sentences,
        key=lambda s: sum(1 for h in legal_hints if h in s.lower()) + (1 if re.search(r"\d", s) else 0),
        reverse=True,
    )
    return scored[:max_claims]


def sanitize_legal_excerpt(raw_text: str) -> str:
    s = str(raw_text).strip()
    s = re.sub(r"^[\{\[\s]*['\"](?:answer|content|text|context)['\"]\s*:\s*['\"]?", "", s)
    s = re.sub(r"['\"]\s*,\s*['\"](?:difficulty|question|id|source)['\"]\s*:.*$", "", s, flags=re.DOTALL)
    s = s.replace("\\r\\n", " ").replace("\\n", " ").replace("\\r", " ").replace("\\t", " ")
    s = s.replace("\\'", "'").replace('\\"', '"')
    s = re.sub(r"[\r\n\t]+", " ", s)
    return re.sub(r"\s+", " ", s).strip(" \"'")


def generate_grounded_response(claim: str, best: Dict) -> str:
    pred_id = best["pred_id"]
    conf = best["confidence"]
    law_ref = f"**{best['article']}, {best['clause']}** của **{best['law_name']}** (Số hiệu: `{best['doc_number']}`, Năm: `{best['year']}`)"
    excerpt = sanitize_legal_excerpt(best["content"])
    excerpt = excerpt[:340].strip() + ("..." if len(excerpt) > 340 else "")

    if pred_id == 1:
        return (
            f"Theo đối chiếu với kho văn bản quy phạm pháp luật, nhận định *\"{claim}\"* là **HỢP PHÁP / ĐÚNG QUY ĐỊNH** "
            f"(mức độ tin cậy **{conf:.1%}**).\n\n"
            f"Căn cứ trực tiếp tại {law_ref}, nội dung quy định nêu rõ: *\"{excerpt}\"*"
        )
    if pred_id == 0:
        return (
            f"Theo đối chiếu pháp lý, nội dung/hành vi nêu trong *\"{claim}\"* có dấu hiệu **VI PHẠM / SAI QUY ĐỊNH PHÁP LUẬT** "
            f"(mức độ tin cậy **{conf:.1%}**).\n\n"
            f"Đối chiếu với {law_ref}, quy định hiện hành nêu: *\"{excerpt}\"*"
        )
    return (
        f"Hệ thống chưa đủ cơ sở khẳng định tính hợp pháp tuyệt đối cho nhận định *\"{claim}\"* "
        f"(xác suất **Không đủ căn cứ: {conf:.1%}**).\n\n"
        f"Văn bản gần nhất tìm thấy trong kho dữ liệu là {law_ref} với nội dung: *\"{excerpt}\"*. "
        f"Bạn nên bổ sung thêm bối cảnh hoặc nạp thêm văn bản chuyên ngành vào kho FAISS để đối chiếu chính xác hơn."
    )


@torch.no_grad()
def verify_single_claim(
    sys_bundle: dict,
    claim: str,
    pil_img: Optional[Image.Image] = None,
    visual_cues_vec: Optional[np.ndarray] = None,
    top_k: int = 5,
    alpha_dense: float = 0.25,
    rrf_k: int = 20,
) -> Dict:
    device = sys_bundle["device"]
    cfg = sys_bundle["cfg"]
    model = sys_bundle["model"]
    retriever = sys_bundle["retriever"]

    if retriever is None:
        return {"claim": claim, "error": "Kho luật FAISS/BM25 chưa sẵn sàng. Hãy nhấn nút dựng lại chỉ mục ở thanh bên trái."}

    candidates = retriever.search(
        query=claim,
        model=model,
        tokenizer=sys_bundle["e5_tok"],
        device=device,
        top_k=top_k,
        alpha_dense=alpha_dense,
        max_len=cfg["max_len"],
        rrf_k=rrf_k,
    )
    if not candidates:
        return {"claim": claim, "error": "Không tìm thấy điều luật phù hợp trong kho dữ liệu."}

    use_e5 = cfg["fusion_mode"] in {"dual_transformer", "e5_only"}
    use_pho = cfg["fusion_mode"] in {"dual_transformer", "phobert_only"}

    evaluated = []
    for cand in candidates:
        inputs = {}
        if use_e5:
            c_enc = sys_bundle["e5_tok"](
                [f"query: {claim}"], padding=True, truncation=True, max_length=160, return_tensors="pt"
            )
            a_enc = sys_bundle["e5_tok"](
                [f"passage: {cand['content']}"], padding=True, truncation=True, max_length=cfg["max_len"], return_tensors="pt"
            )
            inputs["e5_claim_ids"] = c_enc["input_ids"].to(device)
            inputs["e5_claim_mask"] = c_enc["attention_mask"].to(device)
            inputs["e5_art_ids"] = a_enc["input_ids"].to(device)
            inputs["e5_art_mask"] = a_enc["attention_mask"].to(device)

        if use_pho:
            pair_txt = f"{segment_vietnamese(claim)} </s></s> {segment_vietnamese(cand['content'])}"
            p_enc = sys_bundle["pho_tok"](
                [pair_txt], padding=True, truncation=True, max_length=min(cfg["max_len"] + 64, 256), return_tensors="pt"
            )
            inputs["pho_pair_ids"] = p_enc["input_ids"].to(device)
            inputs["pho_pair_mask"] = p_enc["attention_mask"].to(device)

        if pil_img is not None and visual_cues_vec is not None:
            inputs["images"] = sys_bundle["img_tf"](pil_img.convert("RGB")).unsqueeze(0).to(device)
            inputs["visual_cues"] = torch.tensor(visual_cues_vec, dtype=torch.float32).unsqueeze(0).to(device)
            inputs["has_image"] = torch.ones((1, 1), dtype=torch.float32, device=device)

        logits = model(**inputs)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        pred_id = int(np.argmax(probs))
        decisiveness = float(max(probs[0], probs[1])) if pred_id in (0, 1) else float(probs[2]) * 0.4

        # Ưu tiên độ liên quan truy xuất (75%) để tránh NLI chọn nhầm điều luật lạc đề
        rank_score = cand["hybrid_score"] * 0.75 + decisiveness * 0.25

        evaluated.append({
            **cand,
            "pred_id": pred_id,
            "pred_label": LABEL_NAMES[pred_id],
            "confidence": float(probs[pred_id]),
            "probs": {LABEL_NAMES[i]: float(probs[i]) for i in range(3)},
            "rank_score": rank_score,
        })

    evaluated.sort(key=lambda x: x["rank_score"], reverse=True)
    best = evaluated[0]
    return {"claim": claim, "best": best, "alternatives": evaluated}


def render_verdict_card(res: Dict) -> None:
    if "error" in res:
        st.error(res["error"])
        return

    best = res["best"]
    pred_id = best["pred_id"]

    with st.chat_message("assistant"):
        st.markdown(generate_grounded_response(res["claim"], best))

    if pred_id == 1:
        st.success(f"✅ **NHÃN PHÂN LOẠI: {best['pred_label'].upper()}** ({best['confidence']:.1%})")
    elif pred_id == 0:
        st.error(f"🚫 **NHÃN PHÂN LOẠI: {best['pred_label'].upper()}** ({best['confidence']:.1%})")
    else:
        st.warning(f"⚠️ **NHÃN PHÂN LOẠI: {best['pred_label'].upper()}** ({best['confidence']:.1%})")

    col1, col2 = st.columns([1.4, 1])
    with col1:
        st.markdown(
            f"""
            **Thông tin trích dẫn cấu trúc:**
            - **Văn bản / Bộ luật:** `{best['law_name']}`
            - **Số hiệu & Năm:** `{best['doc_number']}` — Năm `{best['year']}`
            - **Vị trí quy định:** `{best['article']}`, `{best['clause']}`
            - **Điểm tương đồng truy xuất:** Hybrid `{best['hybrid_score']:.3f}` (FAISS `{best['faiss_score']:.3f}` | BM25 `{best['bm25_score']:.3f}`)
            """
        )
        with st.expander("Xem toàn văn Điều/Khoản luật gốc"):
            st.write(sanitize_legal_excerpt(best["content"]))

        if len(res.get("alternatives", [])) > 1:
            with st.expander(f"Xem các Điều/Khoản luật liên quan khác (Top-{len(res['alternatives'])})"):
                for rank_i, alt in enumerate(res["alternatives"][1:], start=2):
                    st.markdown(
                        f"**#{rank_i}. {alt['law_name']} — {alt['article']}** "
                        f"*(Hybrid: `{alt['hybrid_score']:.3f}` | FAISS: `{alt['faiss_score']:.3f}` | BM25: `{alt['bm25_score']:.3f}` | NLI: `{alt['pred_label']}` {alt['confidence']:.0%})*"
                    )
                    st.caption(sanitize_legal_excerpt(alt["content"])[:280] + "...")

    with col2:
        fig, ax = plt.subplots(figsize=(4.5, 2.3))
        labels = ["Vi phạm / Sai", "Hợp pháp / Đúng", "Không đủ căn cứ"]
        vals = [best["probs"][LABEL_NAMES[i]] for i in range(3)]
        colors = ["#e34a33", "#2ca25f", "#feb24c"]
        bars = ax.barh(labels, vals, color=colors)
        ax.set_xlim(0, 1.05)
        ax.set_title("Phân phối xác suất kiểm chứng", fontsize=10)
        ax.bar_label(bars, fmt="%.1%", fontsize=8, padding=2)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


# ================= GIAO DIỆN CHÍNH STREAMLIT =================
st.title("⚖️ Kiểm chứng Tính hợp pháp & Đối chiếu Pháp luật Việt Nam")
st.caption("Kiến trúc Multimodal Fusion (Multilingual-E5 + PhoBERT + ResNet18/Visual-Cues + Vietnamese OCR + Hybrid FAISS/BM25)")

sys_bundle = load_system()
if sys_bundle is None:
    st.error("Chưa tìm thấy checkpoint `models/best_legal_fusion.pth`. Hãy chạy `python src/train.py` trước.")
    st.stop()

ocr_engine = load_ocr_engine(use_gpu=(sys_bundle["device"].type == "cuda"))

with st.sidebar:
    st.header("Cấu hình Hệ thống")
    cfg = sys_bundle["cfg"]
    ocr_backend = "VietOCR Transformer" if ocr_engine.vietocr_predictor is not None else "Multi-Pass Vietnamese EasyOCR"
    st.success(f"Thiết bị: `{sys_bundle['device']}` | OCR: `{ocr_backend}`")
    kb_count = sys_bundle["retriever"].index.ntotal if sys_bundle["retriever"] is not None else 0
    loss_detail = cfg["loss_name"]
    if cfg["loss_name"] == "focal":
        loss_detail += f" (γ={cfg.get('gamma', 1.5)})"
    elif cfg["loss_name"] == "label_smoothing":
        loss_detail += f" (ε={cfg.get('label_smoothing', 0.08)})"
    st.markdown(
        f"""
        - **Checkpoint:** `{sys_bundle['ckpt_name']}`
        - **Kiến trúc Fusion:** `{cfg['fusion_mode']}`
        - **Vision Backbone:** `{cfg['vision_backbone']}`
        - **Hàm kích hoạt:** `{cfg['activation_name']}`
        - **Hàm Loss:** `{loss_detail}`
        - **Val Macro-F1:** `{sys_bundle['best_val_f1']:.4f}`
        - **Kho luật FAISS:** `{kb_count:,}` Điều/Khoản
        """
    )
    st.divider()
    top_k = st.slider("Số Điều/Khoản truy xuất (Top-K)", min_value=1, max_value=10, value=5)
    alpha_dense = st.slider("Trọng số FAISS Dense vs BM25", min_value=0.0, max_value=1.0, value=0.25, step=0.05)

    st.divider()
    if st.button("🔄 Dựng lại chỉ mục FAISS + BM25", use_container_width=True):
        kb_file = PROCESSED_DIR / "legal_kb.parquet"
        if not kb_file.exists():
            st.error("Chưa có `data/processed/legal_kb.parquet`. Hãy chạy `python src/preprocess_eda.py` trước.")
        else:
            with st.spinner("Đang lập chỉ mục Pretrained E5 FAISS + Segmented BM25 (không cần train lại)..."):
                ret = HybridLegalRetriever(MODELS_DIR, kb_file)
                ret.build(
                    model=sys_bundle["model"],
                    tokenizer=sys_bundle["e5_tok"],
                    device=sys_bundle["device"],
                    batch_size=64,
                    max_len=cfg["max_len"],
                )
            st.cache_resource.clear()
            st.success("Đã cập nhật chỉ mục mới! Đang tải lại giao diện...")
            st.rerun()

tab1, tab2, tab3 = st.tabs([
    "📝 Kiểm chứng Văn bản (Câu / Đoạn / Bài báo)",
    "🖼️ Kiểm chứng Hình ảnh (Ảnh chữ tiếng Việt / Infographic / Dấu X)",
    "📊 Biểu đồ Huấn luyện & Đánh giá Đồ án",
])

with tab1:
    sample_text = (
        "Người điều khiển xe mô tô hai bánh không đội mũ bảo hiểm khi tham gia giao thông đường bộ "
        "thì vẫn hợp pháp nếu đi quãng đường ngắn dưới 1 km."
    )
    user_text = st.text_area(
        "Nhập 1 câu khẳng định, 1 đoạn văn hoặc nội dung 1 bài báo cần đối chiếu pháp luật:",
        value=sample_text,
        height=140,
    )
    if st.button("Phân tích & Đối chiếu Pháp luật", type="primary", key="btn_text"):
        claims = extract_claims_from_text(user_text, max_claims=5)
        if not claims:
            st.warning("Vui lòng nhập nội dung văn bản hợp lệ.")
        else:
            st.info(f"Đã trích xuất **{len(claims)}** nhận định pháp lý trọng tâm từ văn bản đầu vào.")
            for idx, c in enumerate(claims, 1):
                st.markdown(f"### Nhận định #{idx}")
                res = verify_single_claim(sys_bundle, c, top_k=top_k, alpha_dense=alpha_dense)
                render_verdict_card(res)
                st.divider()

with tab2:
    uploaded_img = st.file_uploader(
        "Tải lên hình ảnh (ảnh chụp văn bản/bài báo tiếng Việt, infographic, hoặc ảnh có dấu X / biển cấm):",
        type=["png", "jpg", "jpeg", "webp"],
    )
    extra_caption = st.text_input(
        "Mô tả ngắn bối cảnh ảnh (tùy chọn — bổ sung nếu ảnh chỉ vẽ hình minh họa hành vi mà không có chữ):",
        placeholder="Ví dụ: Công an dắt tay trẻ em hoặc hành vi vi phạm có đánh dấu X đỏ",
    )

    if uploaded_img is not None:
        pil_img = Image.open(uploaded_img)
        col_img, col_info = st.columns([1, 1.35])
        with col_img:
            st.image(pil_img, caption="Ảnh đầu vào", use_container_width=True)

        vis_vec, vis_info = analyze_image_cues(pil_img)
        with st.spinner("Đang nhận diện tiếng Việt có dấu từ hình ảnh..."):
            ocr_out = ocr_engine.extract(pil_img)

        with col_info:
            st.subheader("Phân tích Thị giác & Trích xuất tiếng Việt (OCR)")
            c1, c2, c3 = st.columns(3)
            c1.metric("Độ tin cậy OCR", f"{ocr_out['avg_confidence']:.0%}")
            c2.metric("Điểm dấu X đỏ / Cấm", f"{vis_info['has_red_cross_x']:.0%}")
            c3.metric("Nhánh OCR", str(ocr_out["pass_used"]))

            if vis_info["has_red_cross_x"] >= 0.45:
                st.warning("Phát hiện **dấu X màu đỏ / ký hiệu cấm đoán** trên hình ảnh — sẽ kết hợp cực tính phủ định vào nhánh Multimodal Fusion.")

            with st.expander("Xem toàn bộ dòng chữ thô OCR đọc được theo từng hàng", expanded=False):
                st.text(ocr_out["raw_text"] or "(Không phát hiện chữ)")

            edited_ocr_claim = st.text_area(
                "Nội dung tiếng Việt đã làm sạch (có thể chỉnh sửa trước khi đối chiếu luật):",
                value=ocr_out["clean_claim"],
                height=115,
            )

        if st.button("Kiểm chứng Hình ảnh với Kho Luật", type="primary", key="btn_img"):
            combined_claim = " ".join([edited_ocr_claim.strip(), extra_caption.strip()]).strip()
            if vis_info["has_red_cross_x"] >= 0.45 and combined_claim:
                combined_claim = f"Hành vi bị đánh dấu X cấm đoán: {combined_claim}"

            if not combined_claim:
                st.error("Ảnh không chứa chữ OCR và bạn chưa nhập mô tả hành vi.")
            else:
                res = verify_single_claim(
                    sys_bundle,
                    claim=combined_claim,
                    pil_img=pil_img,
                    visual_cues_vec=vis_vec,
                    top_k=top_k,
                    alpha_dense=alpha_dense,
                )
                render_verdict_card(res)

with tab3:
    st.subheader("Tổng hợp biểu đồ trực quan hóa & thực nghiệm mô hình")
    if not FIGURES_DIR.exists():
        st.info("Chưa có biểu đồ trong `reports/figures/`.")
    else:
        fig_files = sorted(FIGURES_DIR.glob("*.png"))
        if not fig_files:
            st.info("Thư mục `reports/figures/` hiện đang trống.")
        else:
            cols = st.columns(2)
            for idx, fpath in enumerate(fig_files):
                with cols[idx % 2]:
                    st.image(str(fpath), caption=fpath.name, use_container_width=True)