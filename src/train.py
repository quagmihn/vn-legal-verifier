# =====================================================================
# CẢI TIẾN:
# - [Activation]: chuyển sang mish hoặc silu
# - [Loss & Gamma]: (mặc định 2.0, 0.08, 1.0). Bỏ comment dòng `full_weights = full_weights * ...`.
# - [Modality Dropout & Nhiễu visual_cues]: Bỏ comment khối xác suất 50% + nhiễu Gaussian trong LegalVerificationDataset.__getitem__.
# - [LLRD & Gradient Checkpointing]: Bật FREEZE_LAYERS = 6, bỏ comment `gradient_checkpointing_enable()` và khối `llrd_decay = 0.90` trong train_pipeline().
# - [R-Drop]: Bỏ comment khối R-Drop trong run_epoch() (cả nhánh AMP và non-AMP).
# =====================================================================

import argparse
import gc
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from model import (
    E5_MODEL_NAME,
    LABEL_NAMES,
    PHOBERT_MODEL_NAME,
    CustomEarlyStopping,
    HybridLegalRetriever,
    LegalMultimodalVerifier,
    get_loss_function,
    segment_vietnamese,
)

# =====================================================================
# 1. BIẾN TOÀN CỤC SIÊU THAM SỐ (CHỈNH SỬA TRỰC TIẾP TẠI ĐÂY)
# =====================================================================
BATCH_SIZE = 16
GRAD_ACCUM_STEPS = 2
EPOCHS = 8

LEARNING_RATE = 5e-4
TRANSFORMER_LR = 2e-5
WARMUP_RATIO = 0.10
WEIGHT_DECAY = 1e-4

ACTIVATION_NAME = "gelu"
LOSS_NAME = "label_smoothing"
FUSION_MODE = "dual_transformer"
FREEZE_LAYERS = 9
FOCAL_GAMMA = 2.0
LABEL_SMOOTHING = 0.08
POLY_EPSILON = 1.0
# ACTIVATION_NAME = "mish"   # hoặc "silu"
# LOSS_NAME = "poly_ce"      # hoặc "label_smoothing"
# FREEZE_LAYERS = 6          # mở khóa 6 tầng trên (kết hợp LLRD + Gradient Checkpointing)
# FOCAL_GAMMA = 1.5
VISION_BACKBONE = "resnet18"
DROPOUT = 0.25
EARLY_STOPPING_PATIENCE = 3
MAX_SEQ_LEN = 224
NUM_WORKERS = 2
SEED = 42

# =====================================================================
# 2. ĐƯỜNG DẪN THƯ MỤC DỰ ÁN
# =====================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
FIGURES_DIR = BASE_DIR / "reports" / "figures"


class LegalVerificationDataset(Dataset):
    def __init__(self, df: pd.DataFrame, is_train: bool = True):
        self.claims = df["claim_text"].fillna("").astype(str).tolist()
        self.articles = df["article_text"].fillna("").astype(str).tolist()
        self.labels = df["label_id"].astype(np.int64).to_numpy()
        self.mut_types = df["mutation_type"].fillna("").astype(str).tolist()
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        label = int(self.labels[idx])
        mut = self.mut_types[idx]

        has_img = 0.0
        vis_cues = np.zeros(6, dtype=np.float32)
        # [Modality Dropout] Thay đoạn trên bằng xác suất 50% + nhiễu Gaussian để tránh học thuộc hằng số:
        if self.is_train and np.random.rand() < 0.35: #0.5
            has_img = 1.0
            red_x = 0.85 if (label == 0 and mut == "negation_flip") else 0.02
            vis_cues = np.array([red_x * 0.25, red_x, 0.22, 0.18, 0.25, 0.30], dtype=np.float32)
            #vis_cues = np.clip(vis_cues + np.random.normal(0.0, 0.05, size=6).astype(np.float32), 0.0, 1.0)

        return (
            self.claims[idx],
            self.articles[idx],
            torch.tensor(vis_cues, dtype=torch.float32),
            torch.tensor(has_img, dtype=torch.float32),
            torch.tensor(label, dtype=torch.long),
        )


class DualTokenizerCollator:
    def __init__(self, use_e5: bool, use_phobert: bool, max_len: int = MAX_SEQ_LEN):
        self.use_e5 = use_e5
        self.use_phobert = use_phobert
        self.max_len = max_len
        self.e5_tok = AutoTokenizer.from_pretrained(E5_MODEL_NAME) if use_e5 else None
        self.pho_tok = AutoTokenizer.from_pretrained(PHOBERT_MODEL_NAME) if use_phobert else None

    def __call__(self, batch):
        claims, articles, vis_cues, has_imgs, labels = zip(*batch)
        out = {
            "images": torch.zeros((len(labels), 3, 224, 224), dtype=torch.float32),
            "visual_cues": torch.stack(vis_cues, dim=0),
            "has_image": torch.stack(has_imgs, dim=0).unsqueeze(1),
            "labels": torch.stack(labels, dim=0),
        }

        if self.use_e5:
            c_enc = self.e5_tok(
                [f"query: {c}" for c in claims],
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            )
            a_enc = self.e5_tok(
                [f"passage: {a}" for a in articles],
                padding=True,
                truncation=True,
                max_length=self.max_len,
                return_tensors="pt",
            )
            out["e5_claim_ids"] = c_enc["input_ids"]
            out["e5_claim_mask"] = c_enc["attention_mask"]
            out["e5_art_ids"] = a_enc["input_ids"]
            out["e5_art_mask"] = a_enc["attention_mask"]

        if self.use_phobert:
            pairs = [
                f"{segment_vietnamese(c)} </s></s> {segment_vietnamese(a)}"
                for c, a in zip(claims, articles)
            ]
            p_enc = self.pho_tok(
                pairs,
                padding=True,
                truncation=True,
                max_length=min(self.max_len + 64, 256),
                return_tensors="pt",
            )
            out["pho_pair_ids"] = p_enc["input_ids"]
            out["pho_pair_mask"] = p_enc["attention_mask"]

        return out


def plot_training_curves(history: dict, save_path: Path) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    axes[0, 0].plot(epochs, history["train_loss"], "o-", label="Train Loss")
    axes[0, 0].plot(epochs, history["val_loss"], "s-", label="Val Loss")
    axes[0, 0].set_title("Hàm mất mát (Loss)")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].legend()

    axes[0, 1].plot(epochs, history["train_acc"], "o-", label="Train Acc")
    axes[0, 1].plot(epochs, history["val_acc"], "s-", label="Val Acc")
    axes[0, 1].set_title("Độ chính xác (Accuracy)")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].legend()

    axes[1, 0].plot(epochs, history["train_f1"], "o-", label="Train Macro-F1")
    axes[1, 0].plot(epochs, history["val_f1"], "s-", label="Val Macro-F1")
    axes[1, 0].set_title("Điểm Macro-F1")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].legend()

    if history.get("step_lr_head"):
        steps = range(1, len(history["step_lr_head"]) + 1)
        axes[1, 1].plot(steps, history["step_lr_head"], color="#7570b3", label="Fusion Head LR")
        axes[1, 1].set_title("Lịch trình Learning Rate (Warm-up + Cosine Decay)")
        axes[1, 1].set_xlabel("Optimizer Step")
        axes[1, 1].set_ylabel("Learning Rate")
        axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()


def run_epoch(
    model: LegalMultimodalVerifier,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer = None,
    scheduler=None,
    scaler: torch.amp.GradScaler = None,
    use_amp: bool = False,
    grad_accum: int = 1,
    step_lr_log: list = None,
    desc: str = "Train",
):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    total_loss = 0.0
    preds_all, targets_all = [], []

    if is_train:
        optimizer.zero_grad(set_to_none=True)

    pbar = tqdm(enumerate(loader), total=len(loader), desc=desc, leave=False)
    ctx = torch.enable_grad() if is_train else torch.no_grad()

    with ctx:
        for step, batch in pbar:
            labels = batch.pop("labels").to(device, non_blocking=True)
            inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

            if use_amp and scaler is not None:
                with torch.amp.autocast("cuda"):
                    logits = model(**inputs)
                    raw_loss = criterion(logits, labels)
                    # [R-Drop] R-Drop (chạy 2 lượt forward + KL-Divergence đối xứng):
                    # if is_train:
                    #     logits2 = model(**inputs)
                    #     ce_loss = 0.5 * (raw_loss + criterion(logits2, labels))
                    #     p1 = torch.nn.functional.log_softmax(logits, dim=-1)
                    #     p2 = torch.nn.functional.log_softmax(logits2, dim=-1)
                    #     kl = 0.5 * (
                    #         torch.nn.functional.kl_div(p1, p2.exp(), reduction="batchmean")
                    #         + torch.nn.functional.kl_div(p2, p1.exp(), reduction="batchmean")
                    #     )
                    #     raw_loss = ce_loss + 0.7 * kl  # beta in [0.5, 1.0]
                    loss = raw_loss / grad_accum if is_train else raw_loss
                if is_train:
                    scaler.scale(loss).backward()
                    if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                        if scheduler is not None:
                            scheduler.step()
                        if step_lr_log is not None:
                            step_lr_log.append(optimizer.param_groups[0]["lr"])
            else:
                logits = model(**inputs)
                raw_loss = criterion(logits, labels)
                # [R-Drop] R-Drop cho nhánh không dùng AMP:
                # if is_train:
                #     logits2 = model(**inputs)
                #     ce_loss = 0.5 * (raw_loss + criterion(logits2, labels))
                #     p1 = torch.nn.functional.log_softmax(logits, dim=-1)
                #     p2 = torch.nn.functional.log_softmax(logits2, dim=-1)
                #     kl = 0.5 * (
                #         torch.nn.functional.kl_div(p1, p2.exp(), reduction="batchmean")
                #         + torch.nn.functional.kl_div(p2, p1.exp(), reduction="batchmean")
                #     )
                #     raw_loss = ce_loss + 0.7 * kl
                loss = raw_loss / grad_accum if is_train else raw_loss
                if is_train:
                    loss.backward()
                    if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        if scheduler is not None:
                            scheduler.step()
                        if step_lr_log is not None:
                            step_lr_log.append(optimizer.param_groups[0]["lr"])

            bs = labels.size(0)
            total_loss += raw_loss.item() * bs
            preds_all.extend(torch.argmax(logits, dim=1).cpu().numpy())
            targets_all.extend(labels.cpu().numpy())

            if step % 25 == 0:
                cur_lr = optimizer.param_groups[0]["lr"] if is_train else 0.0
                pbar.set_postfix(loss=f"{raw_loss.item():.4f}", lr=f"{cur_lr:.1e}")

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(targets_all, preds_all)
    f1 = f1_score(targets_all, preds_all, average="macro", zero_division=0)
    return avg_loss, acc, f1


def train_pipeline(args) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    warmup_ratio = getattr(args, "warmup_ratio", WARMUP_RATIO)

    print(
        f"[CONFIG] Device={device} | AMP={use_amp} | Batch={args.batch_size} (Accum={args.grad_accum}) | "
        f"Epochs={args.epochs} | HeadLR={args.lr} | TransLR={args.transformer_lr} | Warmup={warmup_ratio:.0%}"
    )

    train_df = pd.read_csv(PROCESSED_DIR / "train_nli.csv")
    val_df = pd.read_csv(PROCESSED_DIR / "val_nli.csv")

    train_ds = LegalVerificationDataset(train_df, is_train=True)
    val_ds = LegalVerificationDataset(val_df, is_train=False)

    use_e5 = args.fusion_mode in {"dual_transformer", "e5_only"}
    use_pho = args.fusion_mode in {"dual_transformer", "phobert_only"}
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
    # [full_weights] Điều chỉnh alpha_t ưu tiên lớp 0 (Vi phạm) và giảm nhẹ lớp 2 (NEI):
    # full_weights = full_weights * np.array([1.25, 1.0, 0.85], dtype=np.float32)
    class_weights = torch.tensor(full_weights, dtype=torch.float32, device=device)

    model = LegalMultimodalVerifier(
        num_classes=len(LABEL_NAMES),
        fusion_mode=args.fusion_mode,
        vision_backbone=args.vision_backbone,
        freeze_layers=args.freeze_layers,
        activation_name=args.activation,
        dropout=args.dropout,
        pretrained_vision=True,
    ).to(device)
    # [Layer-wise Learning Rate Decay] Bật Gradient Checkpointing nếu mở khóa nhiều tầng (vd: FREEZE_LAYERS = 6) trên GPU 6GB:
    # if model.use_e5:
    #     model.e5_encoder.gradient_checkpointing_enable()
    # if model.use_phobert:
    #     model.phobert_encoder.gradient_checkpointing_enable()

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
    # [Layer-wise Learning Rate Decay] LLRD, lambda = 0.90 thay cho 1 nhóm transformer_params:
    # llrd_decay = 0.90
    # num_layers = 12
    # opt_groups = [{"params": head_params, "lr": args.lr}]
    # assigned_ids = {id(p) for p in head_params}
    # for layer_idx in range(args.freeze_layers, num_layers):
    #     layer_lr = args.transformer_lr * (llrd_decay ** (num_layers - 1 - layer_idx))
    #     layer_tag = f"encoder.layer.{layer_idx}."
    #     layer_p = [
    #         p for n, p in model.named_parameters()
    #         if layer_tag in n and p.requires_grad and id(p) not in assigned_ids
    #     ]
    #     if layer_p:
    #         opt_groups.append({"params": layer_p, "lr": layer_lr})
    #         assigned_ids.update(id(p) for p in layer_p)
    # rem_p = [p for p in transformer_params if id(p) not in assigned_ids]
    # if rem_p:
    #     opt_groups.append({"params": rem_p, "lr": args.transformer_lr * (llrd_decay ** num_layers)})
    # optimizer = torch.optim.AdamW(opt_groups, weight_decay=WEIGHT_DECAY)

    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    print(f"[SCHEDULER] Total optimizer steps: {total_steps} | Warm-up steps: {warmup_steps}")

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
            desc=f"Epoch {epoch:02d}/{args.epochs} [Train]",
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
            desc=f"Epoch {epoch:02d}/{args.epochs} [Val]",
        )

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        history["train_f1"].append(tr_f1)
        history["val_f1"].append(va_f1)

        cur_head_lr = optimizer.param_groups[0]["lr"]
        improved = early_stopper.step(va_f1, model)
        flag = " [*BEST*]" if improved else ""
        print(
            f"Epoch {epoch:02d}/{args.epochs} | LR: {cur_head_lr:.2e} | "
            f"Train Loss: {tr_loss:.4f} F1: {tr_f1:.4f} | "
            f"Val Loss: {va_loss:.4f} Acc: {va_acc:.4f} F1: {va_f1:.4f}{flag}"
        )

        if early_stopper.early_stop:
            print(
                f"[EARLY STOPPING] Dừng sớm tại epoch {epoch} "
                f"(Val Macro-F1 tốt nhất: {early_stopper.best_score:.4f})."
            )
            break

        if use_amp:
            torch.cuda.empty_cache()
        gc.collect()

    early_stopper.restore(model)

    if args.save_checkpoint:
        ckpt_path = MODELS_DIR / "best_legal_fusion.pth"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "config": {
                    "num_classes": len(LABEL_NAMES),
                    "label_names": LABEL_NAMES,
                    "fusion_mode": args.fusion_mode,
                    "e5_name": E5_MODEL_NAME,
                    "phobert_name": PHOBERT_MODEL_NAME,
                    "vision_backbone": args.vision_backbone,
                    "freeze_layers": args.freeze_layers,
                    "activation_name": args.activation,
                    "loss_name": args.loss,
                    "dropout": args.dropout,
                    "max_len": args.max_len,
                    "batch_size": args.batch_size,
                    "grad_accum": args.grad_accum,
                    "epochs": args.epochs,
                    "lr": args.lr,
                    "transformer_lr": args.transformer_lr,
                    "warmup_ratio": warmup_ratio,
                },
                "best_val_f1": float(early_stopper.best_score or 0.0),
            },
            ckpt_path,
        )
        print(f"[SAVE] Đã lưu checkpoint tốt nhất tại: {ckpt_path}")

        plot_training_curves(history, FIGURES_DIR / "training_curves.png")
        with open(BASE_DIR / "reports" / "train_history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        e5_tok = AutoTokenizer.from_pretrained(E5_MODEL_NAME)
        retriever = HybridLegalRetriever(MODELS_DIR, PROCESSED_DIR / "legal_kb.parquet")
        retriever.build(model, e5_tok, device, batch_size=64, max_len=args.max_len)

    return {
        "best_val_f1": float(early_stopper.best_score or 0.0),
        "final_val_acc": float(history["val_acc"][-1]),
        "history": history,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình Kiểm chứng Pháp lý Việt Nam")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--grad_accum", type=int, default=GRAD_ACCUM_STEPS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--transformer_lr", type=float, default=TRANSFORMER_LR)
    parser.add_argument("--warmup_ratio", type=float, default=WARMUP_RATIO)
    parser.add_argument("--activation", type=str, default=ACTIVATION_NAME)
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
    parser.add_argument("--save_checkpoint", action="store_true", default=True)
    return parser.parse_args()


if __name__ == "__main__":
    train_pipeline(parse_args())