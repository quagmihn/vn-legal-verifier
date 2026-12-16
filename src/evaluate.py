import argparse
import json
from argparse import Namespace
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer

from model import (
    E5_MODEL_NAME,
    LABEL_NAMES,
    HybridLegalRetriever,
    LegalMultimodalVerifier,
)
from train import DualTokenizerCollator, LegalVerificationDataset, train_pipeline

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
FIGURES_DIR = BASE_DIR / "reports" / "figures"

sns.set_theme(style="whitegrid", font_scale=1.05)


def resolve_checkpoint_path(ckpt_arg: Optional[str] = None) -> Path:
    """Ưu tiên `models/best_legal_fusion.pth`; fallback sang checkpoint cải tiến tốt nhất nếu chưa tồn tại."""
    if ckpt_arg:
        return Path(ckpt_arg)
    primary = MODELS_DIR / "best_legal_fusion.pth"
    if primary.exists():
        return primary
    best_enh = MODELS_DIR / "test" / "enhancements" / "03_gamma1.5_weighted.pth"
    if best_enh.exists():
        print(f"[INFO] Không thấy {primary}, dùng checkpoint tốt nhất: {best_enh}")
        return best_enh
    return primary


def evaluate_retrieval(
    test_df: pd.DataFrame,
    model: LegalMultimodalVerifier,
    retriever: HybridLegalRetriever,
    device: torch.device,
    max_queries: int = 300,
    alpha_dense: float = 0.25,
    rrf_k: int = 20,
) -> pd.DataFrame:
    valid_df = test_df[test_df["label_id"] == 1].dropna(subset=["full_citation"]).head(max_queries)
    e5_tok = AutoTokenizer.from_pretrained(E5_MODEL_NAME)

    configs = [
        ("BM25 Lexical Only", 0.0),
        ("FAISS Dense Only", 1.0),
        ("Hybrid RRF (FAISS + BM25)", alpha_dense),
    ]
    rows = []

    for method_name, alpha in configs:
        r1, r3, r5, mrr = [], [], [], []
        for _, row in tqdm(valid_df.iterrows(), total=len(valid_df), desc=f"Eval {method_name}", leave=False):
            target_cit = str(row["full_citation"])
            hits = retriever.search(
                query=str(row["claim_text"]),
                model=model,
                tokenizer=e5_tok,
                device=device,
                top_k=5,
                alpha_dense=alpha,
                rrf_k=rrf_k,
            )
            hit_cits = [h["full_citation"] for h in hits]
            r1.append(1.0 if target_cit in hit_cits[:1] else 0.0)
            r3.append(1.0 if target_cit in hit_cits[:3] else 0.0)
            r5.append(1.0 if target_cit in hit_cits[:5] else 0.0)
            if target_cit in hit_cits:
                rank = hit_cits.index(target_cit) + 1
                mrr.append(1.0 / rank)
            else:
                mrr.append(0.0)

        rows.append({
            "Phương pháp": method_name,
            "Recall@1": np.mean(r1),
            "Recall@3": np.mean(r3),
            "Recall@5": np.mean(r5),
            "MRR@5": np.mean(mrr),
        })

    res_df = pd.DataFrame(rows)
    melted = res_df.melt(id_vars="Phương pháp", var_name="Chỉ số", value_name="Điểm")
    plt.figure(figsize=(10, 5))
    ax = sns.barplot(data=melted, x="Chỉ số", y="Điểm", hue="Phương pháp", palette="viridis")
    ax.set_ylim(0, 1.08)
    ax.set_title("So sánh hiệu năng truy xuất Điều/Khoản luật (BM25 vs FAISS vs Hybrid RRF)")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eval_retrieval_comparison.png", dpi=180)
    plt.close()
    return res_df


@torch.no_grad()
def evaluate_classifier(
    test_df: pd.DataFrame, model: LegalMultimodalVerifier, cfg: dict, device: torch.device
) -> dict:
    model.eval()
    use_e5 = cfg["fusion_mode"] in {"dual_transformer", "e5_only"}
    use_pho = cfg["fusion_mode"] in {"dual_transformer", "phobert_only"}

    test_ds = LegalVerificationDataset(test_df, is_train=False)
    collator = DualTokenizerCollator(use_e5=use_e5, use_phobert=use_pho, max_len=cfg["max_len"])
    loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=2, collate_fn=collator)

    probs_all, targets_all = [], []
    use_amp = device.type == "cuda"
    for batch in tqdm(loader, desc="Đánh giá Classifier trên Test"):
        labels = batch.pop("labels")
        inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        if use_amp:
            with torch.amp.autocast("cuda"):
                logits = model(**inputs)
        else:
            logits = model(**inputs)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        probs_all.append(probs)
        targets_all.extend(labels.numpy())

    y_prob = np.vstack(probs_all)
    y_true = np.array(targets_all)
    y_pred = np.argmax(y_prob, axis=1)

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    report = classification_report(y_true, y_pred, target_names=LABEL_NAMES, digits=4)
    report_dict = classification_report(y_true, y_pred, target_names=LABEL_NAMES, output_dict=True)
    print("\n================ BÁO CÁO ĐÁNH GIÁ TRÊN TẬP TEST ================")
    print(f"Test Accuracy : {acc:.4f}")
    print(f"Test Macro-F1 : {macro_f1:.4f}\n")
    print(report)

    cm = confusion_matrix(y_true, y_pred, normalize="true")
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2%",
        cmap="Blues",
        xticklabels=["Vi phạm (0)", "Hợp pháp (1)", "Không đủ căn cứ (2)"],
        yticklabels=["Vi phạm (0)", "Hợp pháp (1)", "Không đủ căn cứ (2)"],
    )
    plt.title(f"Ma trận nhầm lẫn chuẩn hóa (Acc={acc:.2%}, Macro-F1={macro_f1:.3f})")
    plt.xlabel("Nhãn dự đoán")
    plt.ylabel("Nhãn thực tế")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eval_confusion_matrix.png", dpi=180)
    plt.close()

    y_bin = label_binarize(y_true, classes=[0, 1, 2])
    plt.figure(figsize=(8, 6))
    colors = ["#d95f02", "#1b9e77", "#7570b3"]
    roc_aucs = {}
    for i, (cls_name, color) in enumerate(zip(LABEL_NAMES, colors)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        roc_aucs[cls_name] = float(roc_auc)
        plt.plot(fpr, tpr, color=color, lw=2, label=f"{cls_name} (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.title("Đường cong ROC-AUC theo từng lớp kiểm chứng")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eval_roc_curves.png", dpi=180)
    plt.close()

    eval_df = test_df.copy()
    eval_df["correct"] = (y_true == y_pred).astype(float)
    by_mut = eval_df.groupby("mutation_type")["correct"].agg(["count", "mean"]).reset_index()
    plt.figure(figsize=(9, 4.5))
    ax = sns.barplot(data=by_mut, x="mean", y="mutation_type", palette="crest")
    ax.set_xlim(0, 1.08)
    ax.set_title("Độ chính xác phân loại theo từng dạng tình huống pháp lý")
    ax.set_xlabel("Độ chính xác (Accuracy)")
    ax.set_ylabel("Loại mẫu kiểm thử")
    for i, r in by_mut.iterrows():
        ax.text(r["mean"] + 0.015, i, f"{r['mean']:.1%} (n={int(r['count'])})", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eval_accuracy_by_mutation.png", dpi=180)
    plt.close()

    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "per_class": {name: report_dict[name] for name in LABEL_NAMES if name in report_dict},
        "roc_auc": roc_aucs,
    }


def run_ablation_study() -> None:
    experiments = [
        {
            "name": "1. Baseline (E5 + ReLU + CE)",
            "fusion_mode": "e5_only",
            "activation": "relu",
            "loss": "cross_entropy",
            "gamma": 2.0,
            "class_weight_mults": [1.0, 1.0, 1.0],
        },
        {
            "name": "2. Dual-Transformer + GELU + Weighted Focal (g=1.5)",
            "fusion_mode": "dual_transformer",
            "activation": "gelu",
            "loss": "focal",
            "gamma": 1.5,
            "class_weight_mults": [1.25, 1.0, 0.85],
        },
        {
            "name": "3. Dual-Transformer + Mish + PolyCE",
            "fusion_mode": "dual_transformer",
            "activation": "mish",
            "loss": "poly_ce",
            "gamma": 2.0,
            "class_weight_mults": [1.0, 1.0, 1.0],
        },
        {
            "name": "4. Dual-Transformer + GELU + LabelSmooth",
            "fusion_mode": "dual_transformer",
            "activation": "gelu",
            "loss": "label_smoothing",
            "gamma": 2.0,
            "class_weight_mults": [1.0, 1.0, 1.0],
        },
    ]
    results = []
    for exp in experiments:
        print(f"\n>>> ĐANG CHẠY THỰC NGHIỆM ĐỐI CHỨNG: {exp['name']} <<<")
        exp_args = Namespace(
            epochs=3,
            batch_size=16,
            grad_accum=2,
            lr=8e-4,
            transformer_lr=3e-5,
            activation=exp["activation"],
            loss=exp["loss"],
            gamma=exp["gamma"],
            label_smoothing=0.08,
            poly_epsilon=1.0,
            class_weight_mults=exp["class_weight_mults"],
            fusion_mode=exp["fusion_mode"],
            vision_backbone="resnet18",
            freeze_layers=9,
            dropout=0.25,
            patience=2,
            max_len=160,
            seed=42,
            save_checkpoint=False,
        )
        out = train_pipeline(exp_args)
        results.append({
            "Cấu hình mô hình": exp["name"],
            "Best Val Macro-F1": out["best_val_f1"],
            "Val Accuracy": out["final_val_acc"],
        })

    ab_df = pd.DataFrame(results)
    ab_df.to_csv(BASE_DIR / "reports" / "ablation_results.csv", index=False)

    plt.figure(figsize=(10, 5))
    ax = sns.barplot(data=ab_df, x="Best Val Macro-F1", y="Cấu hình mô hình", palette="magma")
    ax.set_xlim(0, 1.05)
    ax.set_title("So sánh thực nghiệm (Ablation Study): Fusion, Hàm kích hoạt & Hàm Loss")
    for i, v in enumerate(ab_df["Best Val Macro-F1"]):
        ax.text(v + 0.01, i, f"{v:.4f}", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eval_ablation_study.png", dpi=180)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Đánh giá mô hình & sinh biểu đồ báo cáo")
    parser.add_argument("--ckpt", type=str, default=None, help="Đường dẫn checkpoint .pth (mặc định: best_legal_fusion.pth)")
    parser.add_argument("--alpha_dense", type=float, default=0.25, help="Trọng số FAISS Dense trong Hybrid RRF")
    parser.add_argument("--rrf_k", type=int, default=20, help="Hằng số k cho Reciprocal Rank Fusion")
    parser.add_argument("--run_ablation", action="store_true", help="Chạy thêm so sánh đối chứng nhiều cấu hình")
    args = parser.parse_args()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = resolve_checkpoint_path(args.ckpt)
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

    test_df = pd.read_csv(PROCESSED_DIR / "test_nli.csv")
    clf_metrics = evaluate_classifier(test_df, model, cfg, device)

    retriever = HybridLegalRetriever(MODELS_DIR, PROCESSED_DIR / "legal_kb.parquet")
    ret_metrics = {}
    if retriever.load():
        ret_df = evaluate_retrieval(
            test_df,
            model,
            retriever,
            device,
            alpha_dense=args.alpha_dense,
            rrf_k=args.rrf_k,
        )
        print("\n================ KẾT QUẢ TRUY XUẤT ĐIỀU LUẬT ================")
        print(ret_df.to_string(index=False))
        ret_metrics = ret_df.to_dict(orient="records")

    summary = {"classifier": clf_metrics, "retrieval": ret_metrics}
    with open(BASE_DIR / "reports" / "eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    if args.run_ablation:
        run_ablation_study()

    print(f"\n[DONE] Toàn bộ biểu đồ đánh giá đã xuất ra: {FIGURES_DIR}")


if __name__ == "__main__":
    main()