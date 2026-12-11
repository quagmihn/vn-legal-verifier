import argparse
import gc
import math
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import evaluate as eval_mod
from model import (
    E5_MODEL_NAME,
    LABEL_NAMES,
    PHOBERT_MODEL_NAME,
    CustomEarlyStopping,
    LegalMultimodalVerifier,
    get_loss_function,
)
from train import (
    BATCH_SIZE,
    DROPOUT,
    EARLY_STOPPING_PATIENCE,
    EPOCHS,
    FOCAL_GAMMA,
    FREEZE_LAYERS,
    FUSION_MODE,
    GRAD_ACCUM_STEPS,
    LABEL_SMOOTHING,
    LEARNING_RATE,
    LOSS_NAME,
    MAX_SEQ_LEN,
    NUM_WORKERS,
    POLY_EPSILON,
    SEED,
    TRANSFORMER_LR,
    VISION_BACKBONE,
    WARMUP_RATIO,
    WEIGHT_DECAY,
    DualTokenizerCollator,
    LegalVerificationDataset,
    plot_training_curves,
    run_epoch,
)

BASE_DIR = SRC_DIR.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
TEST_MODELS_DIR = BASE_DIR / "models" / "test"
REPORT_DIR = BASE_DIR / "model" / "report"

ACTIVATIONS = ["relu", "gelu", "mish", "silu"]


def build_model_for_activation(
    act_name: str,
    fusion_mode: str,
    vision_backbone: str,
    freeze_layers: int,
    dropout: float,
    pretrained_vision: bool,
    device: torch.device,
) -> LegalMultimodalVerifier:
    model = LegalMultimodalVerifier(
        num_classes=len(LABEL_NAMES),
        fusion_mode=fusion_mode,
        vision_backbone=vision_backbone,
        freeze_layers=freeze_layers,
        activation_name=act_name,
        dropout=dropout,
        pretrained_vision=pretrained_vision,
    )
    return model.to(device)


def train_single_activation(
    act_name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    args,
    device: torch.device,
) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    use_amp = device.type == "cuda"
    use_e5 = args.fusion_mode in {"dual_transformer", "e5_only"}
    use_pho = args.fusion_mode in {"dual_transformer", "phobert_only"}

    train_ds = LegalVerificationDataset(train_df, is_train=True)
    val_ds = LegalVerificationDataset(val_df, is_train=False)
    collator = DualTokenizerCollator(use_e5=use_e5, use_phobert=use_pho, max_len=args.max_len)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=use_amp,
        collate_fn=collator,
        drop_last=(len(train_ds) > args.batch_size),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=use_amp,
        collate_fn=collator,
    )

    y_train = train_df["label_id"].to_numpy()
    unique_cls = np.unique(y_train)
    cls_w = compute_class_weight("balanced", classes=unique_cls, y=y_train)
    full_weights = np.ones(len(LABEL_NAMES), dtype=np.float32)
    for c, w in zip(unique_cls, cls_w):
        full_weights[int(c)] = w
    class_weights = torch.tensor(full_weights, dtype=torch.float32, device=device)

    model = build_model_for_activation(
        act_name=act_name,
        fusion_mode=args.fusion_mode,
        vision_backbone=args.vision_backbone,
        freeze_layers=args.freeze_layers,
        dropout=args.dropout,
        pretrained_vision=True,
        device=device,
    )

    transformer_params = [
        p for n, p in model.named_parameters()
        if ("e5_encoder" in n or "phobert_encoder" in n) and p.requires_grad
    ]
    head_params = [
        p for n, p in model.named_parameters()
        if not ("e5_encoder" in n or "phobert_encoder" in n) and p.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": head_params, "lr": args.lr},
            {"params": transformer_params, "lr": args.transformer_lr},
        ],
        weight_decay=WEIGHT_DECAY,
    )

    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    criterion = get_loss_function(
        args.loss,
        class_weights=class_weights,
        gamma=args.gamma,
        label_smoothing=args.label_smoothing,
        poly_epsilon=args.poly_epsilon,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
    early_stopper = CustomEarlyStopping(
        patience=args.patience, min_delta=1e-4, mode="max", restore_best_weights=True
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "train_f1": [],
        "val_f1": [],
        "step_lr_head": [],
    }

    t0 = time.time()
    print(f"\n================ TRAIN [{act_name.upper()}] ================")
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc, tr_f1 = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            use_amp=use_amp,
            grad_accum=args.grad_accum,
            step_lr_log=history["step_lr_head"],
            desc=f"[{act_name}] Epoch {epoch:02d}/{args.epochs} [Train]",
        )
        va_loss, va_acc, va_f1 = run_epoch(
            model,
            val_loader,
            criterion,
            device,
            optimizer=None,
            scheduler=None,
            scaler=None,
            use_amp=use_amp,
            grad_accum=1,
            desc=f"[{act_name}] Epoch {epoch:02d}/{args.epochs} [Val]",
        )

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        history["train_f1"].append(tr_f1)
        history["val_f1"].append(va_f1)

        improved = early_stopper.step(va_f1, model)
        flag = " [*BEST*]" if improved else ""
        print(
            f"[{act_name}] Epoch {epoch:02d}/{args.epochs} | "
            f"Train Loss: {tr_loss:.4f} F1: {tr_f1:.4f} | "
            f"Val Loss: {va_loss:.4f} Acc: {va_acc:.4f} F1: {va_f1:.4f}{flag}"
        )
        if early_stopper.early_stop:
            print(f"[{act_name}] Early stopping tại epoch {epoch}.")
            break

        if use_amp:
            torch.cuda.empty_cache()
        gc.collect()

    train_secs = time.time() - t0
    early_stopper.restore(model)

    TEST_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = TEST_MODELS_DIR / f"{act_name}.pth"
    cfg = {
        "num_classes": len(LABEL_NAMES),
        "label_names": LABEL_NAMES,
        "fusion_mode": args.fusion_mode,
        "e5_name": E5_MODEL_NAME,
        "phobert_name": PHOBERT_MODEL_NAME,
        "vision_backbone": args.vision_backbone,
        "freeze_layers": args.freeze_layers,
        "activation_name": act_name,
        "loss_name": args.loss,
        "dropout": args.dropout,
        "max_len": args.max_len,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "epochs": args.epochs,
        "lr": args.lr,
        "transformer_lr": args.transformer_lr,
        "warmup_ratio": args.warmup_ratio,
    }
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": cfg,
            "best_val_f1": float(early_stopper.best_score or 0.0),
        },
        ckpt_path,
    )
    print(f"[SAVE] Đã lưu trọng số '{act_name}' tại: {ckpt_path}")

    act_report_dir = REPORT_DIR / act_name
    act_report_dir.mkdir(parents=True, exist_ok=True)
    plot_training_curves(history, act_report_dir / "training_curves.png")

    del model, optimizer, scheduler, scaler
    if use_amp:
        torch.cuda.empty_cache()
    gc.collect()

    return {
        "ckpt_path": ckpt_path,
        "best_val_f1": float(early_stopper.best_score or 0.0),
        "final_val_acc": float(history["val_acc"][-1]),
        "epochs_ran": len(history["train_loss"]),
        "train_secs": train_secs,
    }


def evaluate_saved_activation(
    act_name: str,
    ckpt_path: Path,
    test_df: pd.DataFrame,
    device: torch.device,
) -> dict:
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt["config"]

    model = build_model_for_activation(
        act_name=act_name,
        fusion_mode=cfg["fusion_mode"],
        vision_backbone=cfg["vision_backbone"],
        freeze_layers=cfg["freeze_layers"],
        dropout=cfg["dropout"],
        pretrained_vision=False,
        device=device,
    )
    model.load_state_dict(ckpt["model_state_dict"])

    act_report_dir = REPORT_DIR / act_name
    act_report_dir.mkdir(parents=True, exist_ok=True)

    orig_figures_dir = eval_mod.FIGURES_DIR
    eval_mod.FIGURES_DIR = act_report_dir
    try:
        print(f"\n================ EVALUATE [{act_name.upper()}] ================")
        metrics = eval_mod.evaluate_classifier(test_df, model, cfg, device)
    finally:
        eval_mod.FIGURES_DIR = orig_figures_dir

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return metrics


def save_summary_report(results: list) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results)

    table_str = df.to_string(index=False, float_format=lambda x: f"{x:.4f}")
    txt_path = REPORT_DIR / "benchmark_results.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("BANG SO SANH CAC HAM KICH HOAT (RELU, GELU, MISH, SILU)\n")
        f.write("=" * 88 + "\n")
        f.write(table_str + "\n")
        f.write("=" * 88 + "\n")
    print(f"\n{table_str}\n")
    print(f"[REPORT] Đã lưu bảng kết quả tại: {txt_path}")

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(df))
    width = 0.35
    b1 = ax.bar(x - width / 2, df["test_accuracy"], width, label="Test Accuracy", color="#2b8cbe")
    b2 = ax.bar(x + width / 2, df["test_macro_f1"], width, label="Test Macro-F1", color="#e34a33")
    ax.set_xticks(x)
    ax.set_xticklabels([a.upper() for a in df["activation"]])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Điểm số")
    ax.set_title("So sánh Test Accuracy & Macro-F1 theo Hàm kích hoạt")
    ax.legend()
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.4f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    chart_path = REPORT_DIR / "activation_comparison.png"
    plt.savefig(chart_path, dpi=180)
    plt.close()
    print(f"[REPORT] Đã lưu biểu đồ tổng hợp tại: {chart_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train & đánh giá lần lượt relu, gelu, mish, silu (lưu weights vào models/test, báo cáo vào model/report)"
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--grad_accum", type=int, default=GRAD_ACCUM_STEPS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--transformer_lr", type=float, default=TRANSFORMER_LR)
    parser.add_argument("--warmup_ratio", type=float, default=WARMUP_RATIO)
    parser.add_argument("--loss", type=str, default=LOSS_NAME)
    parser.add_argument("--gamma", type=float, default=FOCAL_GAMMA)
    parser.add_argument("--label_smoothing", type=float, default=LABEL_SMOOTHING)
    parser.add_argument("--poly_epsilon", type=float, default=POLY_EPSILON)
    parser.add_argument("--fusion_mode", type=str, default=FUSION_MODE)
    parser.add_argument("--vision_backbone", type=str, default=VISION_BACKBONE)
    parser.add_argument("--freeze_layers", type=int, default=FREEZE_LAYERS)
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE)
    parser.add_argument("--max_len", type=int, default=MAX_SEQ_LEN)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df = pd.read_csv(PROCESSED_DIR / "train_nli.csv")
    val_df = pd.read_csv(PROCESSED_DIR / "val_nli.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test_nli.csv")

    results = []
    for act_name in ACTIVATIONS:
        tr_info = train_single_activation(act_name, train_df, val_df, args, device)
        ev_info = evaluate_saved_activation(act_name, tr_info["ckpt_path"], test_df, device)
        results.append({
            "activation": act_name,
            "best_val_f1": tr_info["best_val_f1"],
            "final_val_acc": tr_info["final_val_acc"],
            "test_accuracy": ev_info["accuracy"],
            "test_macro_f1": ev_info["macro_f1"],
            "epochs_ran": tr_info["epochs_ran"],
            "train_secs": tr_info["train_secs"],
            "weights_path": str(tr_info["ckpt_path"].relative_to(BASE_DIR)),
        })

    save_summary_report(results)


if __name__ == "__main__":
    main()
