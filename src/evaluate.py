"""Bước 3: Đánh giá tiết kiệm VRAM (nạp tuần tự từng model) & xuất 7 biểu đồ."""
import json
import time
import config
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer

from config import (
    CHECKPOINT_DIR,
    EVAL_BATCH_SIZE,
    FIGURES_DIR,
    HF_CACHE_DIR,
    HYBRID_ALPHA,
    LABEL_NAMES_VI,
    MAX_SEQ_LEN,
    NUM_LABELS,
    NUM_WORKERS,
    PIN_MEMORY,
    PROCESSED_DIR,
    REPORTS_DIR,
    RRF_K,
    SEED,
    clear_memory,
    configure_cuda_backend,
    get_device,
    get_hw_stats,
    resolve_amp_dtype,
    seed_everything,
    setup_dirs,
)
from model import HybridLegalClassifier
from retriever import HybridRetriever
from train import DynamicPairCollator, LegalPairDataset, read_jsonl

plt.rcParams["font.family"] = ["DejaVu Sans", "Noto Sans", "Liberation Sans"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_style("whitegrid")


def plot_dataset_before_after() -> None:
    with open(PROCESSED_DIR / "stats_before.json", "r", encoding="utf-8") as f:
        sb = json.load(f)
    with open(PROCESSED_DIR / "stats_after.json", "r", encoding="utf-8") as f:
        sa = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    stages = ["HF thô", "HF sau\nkhử trùng", "DOCX\nchunks", "Mẫu gốc", "Sau sinh\nmẫu khó"]
    vals = [
        sb["hf_download_total"],
        sb["hf_dedup"]["unique_out"],
        sb["docx_chunks"],
        sb["base_items_total"],
        sa["train_size"] + sa["val_size"] + sa["test_size"],
    ]
    bars = axes[0, 0].bar(stages, vals, color=["#64748b", "#3b82f6", "#0ea5e9", "#10b981", "#f59e0b"])
    axes[0, 0].set_title("Quy mô dữ liệu trước & sau tiền xử lý")
    axes[0, 0].set_ylabel("Số lượng mẫu")
    for b, v in zip(bars, vals):
        axes[0, 0].text(b.get_x() + b.get_width() / 2, v, f"{v}", ha="center", va="bottom", fontsize=9)

    lbls = [LABEL_NAMES_VI[i] for i in range(NUM_LABELS)]
    lvals = [sa["label_dist"].get(str(i), 0) for i in range(NUM_LABELS)]
    axes[0, 1].bar(lbls, lvals, color=["#ef4444", "#22c55e", "#f59e0b"])
    axes[0, 1].set_title("Phân bố 3 nhãn sau tiền xử lý")
    for i, v in enumerate(lvals):
        axes[0, 1].text(i, v, f"{v}", ha="center", va="bottom", fontsize=9)

    st_items = sorted(sa["sample_type_dist"].items(), key=lambda x: -x[1])
    axes[1, 0].barh([k for k, _ in st_items], [v for _, v in st_items], color="#6366f1")
    axes[1, 0].set_title("Phân bố loại mẫu (gốc & biến đổi khó)")
    axes[1, 0].invert_yaxis()

    axes[1, 1].hist(sb["base_word_lengths"], bins=30, alpha=0.55, label="Trước tăng cường", color="#3b82f6")
    axes[1, 1].hist(sa["word_lengths"], bins=30, alpha=0.55, label="Sau tăng cường", color="#f97316")
    axes[1, 1].set_title("Phân bố độ dài câu nhận định (số từ)")
    axes[1, 1].set_xlabel("Số từ")
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "01_dataset_before_after.png", dpi=300)
    plt.close()


def plot_learning_curves() -> None:
    with open(CHECKPOINT_DIR / "history.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    h = data["history"]
    best_ep = data["best_epoch"]
    epochs = range(1, len(h["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(epochs, h["train_loss"], marker="o", label="Train Loss")
    axes[0].plot(epochs, h["val_loss"], marker="s", label="Val Loss")
    axes[0].axvline(best_ep, color="green", linestyle="--", label=f"Best epoch ({best_ep})")
    axes[0].set_title("Đường cong Loss theo Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(epochs, h["train_acc"], marker="o", label="Train Acc")
    axes[1].plot(epochs, h["val_acc"], marker="s", label="Val Acc")
    axes[1].plot(epochs, h["val_f1"], marker="^", linestyle="-.", label="Val Macro-F1")
    axes[1].axvline(best_ep, color="green", linestyle="--", label=f"Best epoch ({best_ep})")
    axes[1].set_title("Accuracy & Macro-F1 theo Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Điểm")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "02_learning_curves.png", dpi=300)
    plt.close()


def plot_confusion_matrix(y_true, y_pred) -> None:
    names = [LABEL_NAMES_VI[i] for i in range(NUM_LABELS)]
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_LABELS)))
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=names, yticklabels=names, ax=axes[0])
    axes[0].set_title("Ma trận nhầm lẫn (Số lượng)")
    axes[0].set_xlabel("Dự đoán")
    axes[0].set_ylabel("Nhãn thật")

    sns.heatmap(cm_norm, annot=True, fmt=".2%", cmap="Greens", xticklabels=names, yticklabels=names, ax=axes[1])
    axes[1].set_title("Ma trận nhầm lẫn (Tỷ lệ theo hàng)")
    axes[1].set_xlabel("Dự đoán")
    axes[1].set_ylabel("Nhãn thật")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "03_confusion_matrix.png", dpi=300)
    plt.close()


def plot_per_class_and_slice(y_true, y_pred, slice_metrics: dict) -> None:
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=list(range(NUM_LABELS)), zero_division=0)
    names = [LABEL_NAMES_VI[i] for i in range(NUM_LABELS)]
    x = np.arange(NUM_LABELS)
    w = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].bar(x - w, p, w, label="Precision")
    axes[0].bar(x, r, w, label="Recall")
    axes[0].bar(x + w, f1, w, label="F1-score")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Chỉ số theo từng nhãn")
    axes[0].legend()

    s_keys = list(slice_metrics.keys())
    sx = np.arange(len(s_keys))
    axes[1].bar(sx - 0.18, [slice_metrics[k]["accuracy"] for k in s_keys], 0.35, label="Accuracy")
    axes[1].bar(sx + 0.18, [slice_metrics[k]["macro_f1"] for k in s_keys], 0.35, label="Macro-F1")
    axes[1].set_xticks(sx)
    axes[1].set_xticklabels(s_keys, rotation=25, ha="right")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Đánh giá theo từng loại mẫu khó")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "04_per_class_metrics.png", dpi=300)
    plt.close()


def plot_roc_curves(y_true, probs) -> float:
    y_bin = label_binarize(y_true, classes=list(range(NUM_LABELS)))
    plt.figure(figsize=(7.5, 6))
    aucs = []
    for i in range(NUM_LABELS):
        if y_bin[:, i].sum() == 0 or y_bin[:, i].sum() == len(y_true):
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
        auc = roc_auc_score(y_bin[:, i], probs[:, i])
        aucs.append(auc)
        plt.plot(fpr, tpr, lw=2, label=f"{LABEL_NAMES_VI[i]} (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Đường cong ROC (One-vs-Rest)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "05_roc_curves.png", dpi=300)
    plt.close()
    return float(np.mean(aucs)) if aucs else 0.0


def plot_embeddings_before_after(raw_embs: np.ndarray, trained_embs: np.ndarray, y_true: np.ndarray) -> None:
    n = min(len(y_true), 700)
    idx = np.random.default_rng(SEED).choice(len(y_true), size=n, replace=False) if len(y_true) > n else np.arange(len(y_true))
    y_sub = y_true[idx]

    def reduce2d(mat: np.ndarray) -> np.ndarray:
        pca_dim = min(30, mat.shape[1], mat.shape[0] - 1)
        m_pca = PCA(n_components=pca_dim, random_state=SEED).fit_transform(mat)
        perp = max(5, min(30, len(mat) // 4))
        return TSNE(n_components=2, perplexity=perp, random_state=SEED, init="pca").fit_transform(m_pca)

    z_before = reduce2d(raw_embs[idx])
    z_after = reduce2d(trained_embs[idx])
    colors = ["#ef4444", "#22c55e", "#f59e0b"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for i in range(NUM_LABELS):
        m = y_sub == i
        axes[0].scatter(z_before[m, 0], z_before[m, 1], s=14, alpha=0.65, color=colors[i], label=LABEL_NAMES_VI[i])
        axes[1].scatter(z_after[m, 0], z_after[m, 1], s=14, alpha=0.65, color=colors[i], label=LABEL_NAMES_VI[i])
    axes[0].set_title("Biểu diễn vector TRƯỚC huấn luyện (PhoBERT gốc)")
    axes[1].set_title("Biểu diễn vector SAU huấn luyện (Hybrid Fusion)")
    for ax in axes:
        ax.legend()
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "06_embedding_before_after.png", dpi=300)
    plt.close()


def evaluate_retrieval_ablation(test_rows: list, alpha: float, rrf_k: int) -> dict:
    gold = [r for r in test_rows if r.get("evidence_chunk_id") and r.get("sample_type") in {"origin", "numeric_shorthand"}]
    if not gold:
        return {}
    sample = gold[: min(len(gold), 120)]
    retriever = HybridRetriever()
    retriever.load(PROCESSED_DIR)

    metrics = {}
    for mode in ["bm25", "faiss", "hybrid"]:
        r1 = r5 = 0
        mrr = 0.0
        for row in tqdm(sample, desc=f"Retrieval ({mode})"):
            hits = retriever.search(row["claim_norm"], top_k=5, mode=mode, alpha=alpha, rrf_k=rrf_k)
            hit_ids = [h["chunk"]["chunk_id"] for h in hits]
            gid = row["evidence_chunk_id"]
            if gid in hit_ids:
                rank = hit_ids.index(gid) + 1
                if rank == 1:
                    r1 += 1
                r5 += 1
                mrr += 1.0 / rank
        n = len(sample)
        metrics[mode] = {"Recall@1": r1 / n, "Recall@5": r5 / n, "MRR@5": mrr / n}

    retriever.unload()

    modes = list(metrics.keys())
    x = np.arange(len(modes))
    w = 0.25
    plt.figure(figsize=(8.5, 5))
    plt.bar(x - w, [metrics[m]["Recall@1"] for m in modes], w, label="Recall@1")
    plt.bar(x, [metrics[m]["Recall@5"] for m in modes], w, label="Recall@5")
    plt.bar(x + w, [metrics[m]["MRR@5"] for m in modes], w, label="MRR@5")
    plt.xticks(x, [m.upper() for m in modes])
    plt.ylim(0, 1.05)
    plt.title(f"So sánh hiệu năng truy xuất (n={len(sample)})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "07_retrieval_ablation.png", dpi=300)
    plt.close()
    return metrics


@torch.inference_mode()
def _collect_raw_embeddings(cfg: dict, loader, device: str, amp_dtype) -> np.ndarray:
    raw_model = HybridLegalClassifier(
        model_name=cfg["model_name"],
        num_features=cfg["num_features"],
        hidden_dim=cfg["hidden_dim"],
        num_labels=cfg["num_labels"],
        dropout=cfg["dropout"],
        fusion_type=cfg["fusion_type"],
    ).to(device)
    raw_model.eval()
    use_amp = (amp_dtype is not None) and device == "cuda"
    embs = []
    for batch in tqdm(loader, desc="Vector trước huấn luyện"):
        ids = batch["input_ids"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)
        feats = batch["hybrid_feats"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            _, emb_r = raw_model(ids, mask, feats, return_embedding=True)
        embs.append(emb_r.float().cpu().numpy())
    del raw_model
    clear_memory(device)
    return np.vstack(embs)


@torch.inference_mode()
def _collect_trained_outputs(cfg: dict, loader, device: str, amp_dtype):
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
    use_amp = (amp_dtype is not None) and device == "cuda"

    y_true, y_pred, all_probs, embs = [], [], [], []
    t0 = time.perf_counter()
    for batch in tqdm(loader, desc="Đánh giá mô hình đã huấn luyện"):
        ids = batch["input_ids"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)
        feats = batch["hybrid_feats"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits, emb_t = model(ids, mask, feats, return_embedding=True)
            probs = torch.softmax(logits.float(), dim=-1)
        y_true.extend(batch["label"].tolist())
        y_pred.extend(probs.argmax(dim=-1).cpu().tolist())
        all_probs.append(probs.cpu().numpy())
        embs.append(emb_t.float().cpu().numpy())
    elapsed = max(time.perf_counter() - t0, 1e-6)
    del model
    clear_memory(device)
    return np.array(y_true), np.array(y_pred), np.vstack(all_probs), np.vstack(embs), len(y_true) / elapsed


def main() -> None:
    setup_dirs()
    seed_everything(SEED)
    device = get_device()
    configure_cuda_backend(device)
    amp_dtype = resolve_amp_dtype(device)

    with open(CHECKPOINT_DIR / "best_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"], cache_dir=str(HF_CACHE_DIR))
    test_rows = read_jsonl(PROCESSED_DIR / "test.jsonl")
    collator = DynamicPairCollator(tokenizer, max_len=cfg.get("max_seq_len", MAX_SEQ_LEN), pad_to_multiple_of=8 if device == "cuda" else 1)
    test_loader = DataLoader(
        LegalPairDataset(test_rows, tokenizer, max_len=cfg.get("max_seq_len", MAX_SEQ_LEN)),
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(PIN_MEMORY and device == "cuda"),
        collate_fn=collator,
    )

    # Nạp tuần tự từng model -> tiết kiệm ~1.2GB VRAM trên RTX 3050 6GB
    raw_embs_np = _collect_raw_embeddings(cfg, test_loader, device, amp_dtype)
    y_true_np, y_pred_np, probs_np, trained_embs_np, tput = _collect_trained_outputs(cfg, test_loader, device, amp_dtype)

    acc = accuracy_score(y_true_np, y_pred_np)
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(y_true_np, y_pred_np, average="macro", zero_division=0)
    p_wei, r_wei, f1_wei, _ = precision_recall_fscore_support(y_true_np, y_pred_np, average="weighted", zero_division=0)

    cls_rep = classification_report(
        y_true_np,
        y_pred_np,
        target_names=[LABEL_NAMES_VI[i] for i in range(NUM_LABELS)],
        digits=4,
        zero_division=0,
    )
    with open(REPORTS_DIR / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(cls_rep)

    slice_metrics = {}
    types = [r["sample_type"] for r in test_rows]
    for st in sorted(set(types)):
        idx = [i for i, t in enumerate(types) if t == st]
        if len(idx) < 3:
            continue
        yt, yp = y_true_np[idx], y_pred_np[idx]
        _, _, sf1, _ = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)
        slice_metrics[st] = {"count": len(idx), "accuracy": float(accuracy_score(yt, yp)), "macro_f1": float(sf1)}

    df = pd.DataFrame(
        {
            "claim": [r["claim"] for r in test_rows],
            "sample_type": types,
            "y_true": [LABEL_NAMES_VI[int(x)] for x in y_true_np],
            "y_pred": [LABEL_NAMES_VI[int(x)] for x in y_pred_np],
            "p_vi_pham": np.round(probs_np[:, 0], 4),
            "p_hop_phap": np.round(probs_np[:, 1], 4),
            "p_chua_du_can_cu": np.round(probs_np[:, 2], 4),
            "correct": (y_true_np == y_pred_np),
        }
    )
    df.to_csv(REPORTS_DIR / "predictions_test.csv", index=False, encoding="utf-8-sig")

    plot_dataset_before_after()
    plot_learning_curves()
    plot_confusion_matrix(y_true_np, y_pred_np)
    plot_per_class_and_slice(y_true_np, y_pred_np, slice_metrics)
    macro_auc = plot_roc_curves(y_true_np, probs_np)
    plot_embeddings_before_after(raw_embs_np, trained_embs_np, y_true_np)
    retrieval_ablation = evaluate_retrieval_ablation(
        test_rows,
        alpha=float(cfg.get("hybrid_alpha", HYBRID_ALPHA)),
        rrf_k=int(cfg.get("rrf_k", RRF_K)),
    )

    hw = get_hw_stats()
    summary = {
        "model_config": cfg,
        "device": device,
        "gpu_name": hw["gpu_name"],
        "amp_dtype": str(amp_dtype),
        "throughput_samples_per_sec": round(float(tput), 2),
        "test_size": len(test_rows),
        "accuracy": float(acc),
        "macro_precision": float(p_mac),
        "macro_recall": float(r_mac),
        "macro_f1": float(f1_mac),
        "weighted_precision": float(p_wei),
        "weighted_recall": float(r_wei),
        "weighted_f1": float(f1_wei),
        "macro_roc_auc": macro_auc,
        "slice_metrics": slice_metrics,
        "retrieval_ablation": retrieval_ablation,
        "test_label_dist": dict(Counter(int(x) for x in y_true_np)),
    }
    with open(REPORTS_DIR / "eval_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    with open(REPORTS_DIR / "summary_report.md", "w", encoding="utf-8") as f:
        f.write(
            f"# Báo cáo đánh giá mô hình VN Legal Hybrid\n\n"
            f"- **Phần cứng**: `{hw['gpu_name']}` | **AMP**: `{amp_dtype}` | **Tốc độ test**: {tput:.1f} mẫu/giây\n"
            f"- **Mô hình**: `{cfg['model_name']}` | **Fusion**: `{cfg['fusion_type']}` | **Loss**: `{cfg['loss_type']}`\n"
            f"- **Best Epoch**: {cfg['best_epoch']}\n"
            f"- **Accuracy**: {acc:.4f} | **Macro Precision / Recall / F1**: {p_mac:.4f} / {r_mac:.4f} / {f1_mac:.4f}\n"
            f"- **Macro ROC-AUC**: {macro_auc:.4f}\n\n"
            f"```\n{cls_rep}\n```\n"
        )

    print(cls_rep)
    print(f"[HOÀN TẤT BƯỚC 3] Tốc độ={tput:.1f} mẫu/s | Báo cáo & 7 biểu đồ lưu tại {REPORTS_DIR}")


if __name__ == "__main__":
    main()