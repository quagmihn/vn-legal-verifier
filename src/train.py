"""Bước 2: Huấn luyện Hybrid PhoBERT (AMP bf16/fp16, Fused AdamW, Dynamic Padding, GradCkpt)."""
import os

# ===== TẮT TOÀN BỘ LOG/CẢNH BÁO CỦA TRANSFORMERS (ÁP DỤNG CHO CẢ WORKER CON) =====
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import json
import math
import time
import warnings
from collections import Counter
from typing import Dict, List

warnings.filterwarnings("ignore", category=FutureWarning, module=r"transformers.*")
warnings.filterwarnings("ignore", category=UserWarning, module=r"transformers.*")

import config  # PHẢI import sớm để gán CUDA/OMP/HF env

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()

from config import (
    BATCH_SIZE,
    CHECKPOINT_DIR,
    DROPOUT,
    EARLY_STOPPING_PATIENCE,
    EPOCHS,
    EVAL_BATCH_SIZE,
    FOCAL_GAMMA,
    FUSION_TYPE,
    GRAD_ACCUM_STEPS,
    GRAD_CLIP_NORM,
    GRADIENT_CHECKPOINTING,
    HF_CACHE_DIR,
    HIDDEN_DIM,
    HYBRID_ALPHA,
    LABEL_SMOOTHING,
    LOSS_TYPE,
    LR_BACKBONE,
    LR_HEAD,
    MAX_SEQ_LEN,
    NUM_HYBRID_FEATURES,
    NUM_LABELS,
    NUM_WORKERS,
    PHOBERT_MODEL_NAME,
    PIN_MEMORY,
    PREFETCH_FACTOR,
    PROCESSED_DIR,
    RRF_K,
    SEED,
    USE_FUSED_ADAMW,
    USE_TORCH_COMPILE,
    WARMUP_RATIO,
    WEIGHT_DECAY,
    clear_memory,
    configure_cuda_backend,
    get_device,
    get_hw_stats,
    resolve_amp_dtype,
    seed_everything,
    setup_dirs,
)
from model import HybridLegalClassifier, build_loss_fn


def _worker_init_fn(_worker_id: int) -> None:
    """Chặn transformers in log 'overflowing tokens' từ các tiến trình DataLoader worker."""
    os.environ["TRANSFORMERS_VERBOSITY"] = "error"
    os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
    warnings.filterwarnings("ignore")
    try:
        from transformers.utils import logging as _hf_log
        _hf_log.set_verbosity_error()
        _hf_log.disable_progress_bar()
    except Exception:
        pass


def read_jsonl(path) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


class LegalPairDataset(Dataset):
    """Lưu text thô nhỏ gọn, tokenize động (tiết kiệm 12GB RAM)."""

    def __init__(self, rows: List[Dict], tokenizer, max_len: int = MAX_SEQ_LEN):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict:
        r = self.rows[idx]
        enc = self.tokenizer(
            r["claim_seg"],
            r["evidence_seg"],
            truncation="longest_first",
            max_length=self.max_len,
            padding=False,
        )
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "hybrid_feats": r["hybrid_features"],
            "label": int(r["label"]),
        }


class DynamicPairCollator:
    """Đệm động theo batch và làm tròn bội số 8 cho Tensor Core RTX 3050."""

    def __init__(self, tokenizer, max_len: int = MAX_SEQ_LEN, pad_to_multiple_of: int = 8):
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1
        self.max_len = max_len
        self.pad_mult = pad_to_multiple_of

    def __call__(self, batch: List[Dict]) -> Dict:
        max_l = min(max(len(x["input_ids"]) for x in batch), self.max_len)
        if self.pad_mult and max_l % self.pad_mult != 0:
            max_l = min(((max_l + self.pad_mult - 1) // self.pad_mult) * self.pad_mult, self.max_len)

        bsz = len(batch)
        ids = torch.full((bsz, max_l), self.pad_id, dtype=torch.long)
        mask = torch.zeros((bsz, max_l), dtype=torch.long)
        feats = torch.tensor([x["hybrid_feats"] for x in batch], dtype=torch.float32)
        labels = torch.tensor([x["label"] for x in batch], dtype=torch.long)

        for i, x in enumerate(batch):
            seq_l = min(len(x["input_ids"]), max_l)
            ids[i, :seq_l] = torch.tensor(x["input_ids"][:seq_l], dtype=torch.long)
            mask[i, :seq_l] = torch.tensor(x["attention_mask"][:seq_l], dtype=torch.long)

        return {"input_ids": ids, "attention_mask": mask, "hybrid_feats": feats, "label": labels}


def compute_class_weights(rows: List[Dict], device: str) -> torch.Tensor:
    cnt = Counter(int(r["label"]) for r in rows)
    total = sum(cnt.values())
    w = [total / (NUM_LABELS * max(cnt.get(i, 1), 1)) for i in range(NUM_LABELS)]
    return torch.tensor(w, dtype=torch.float32, device=device)


@torch.inference_mode()
def evaluate_epoch(model, loader, loss_fn, device: str, amp_dtype):
    model.eval()
    total_loss = 0.0
    preds, targets = [], []
    use_amp = (amp_dtype is not None) and device == "cuda"
    for batch in loader:
        ids = batch["input_ids"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)
        feats = batch["hybrid_feats"].to(device, non_blocking=True)
        lbl = batch["label"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits = model(ids, mask, feats)
            loss = loss_fn(logits, lbl)
        total_loss += loss.item() * lbl.size(0)
        preds.extend(logits.argmax(dim=-1).cpu().tolist())
        targets.extend(lbl.cpu().tolist())
    n = max(len(targets), 1)
    return (
        total_loss / n,
        accuracy_score(targets, preds),
        f1_score(targets, preds, average="macro", zero_division=0),
    )


def main() -> None:
    setup_dirs()
    seed_everything(SEED)
    device = get_device()
    configure_cuda_backend(device)
    amp_dtype = resolve_amp_dtype(device)
    use_amp = (amp_dtype is not None) and device == "cuda"
    use_scaler = (amp_dtype == torch.float16) and use_amp

    hw = get_hw_stats()
    print(
        f"[Train] GPU={hw['gpu_name']} ({hw['vram_free_gb']:.2f}/{hw['vram_total_gb']:.2f} GB free) | "
        f"RAM free={hw['ram_avail_gb']:.2f}/{hw['ram_total_gb']:.2f} GB | "
        f"AMP={amp_dtype} (scaler={use_scaler}) | GradCkpt={GRADIENT_CHECKPOINTING}"
    )

    tokenizer = AutoTokenizer.from_pretrained(PHOBERT_MODEL_NAME, cache_dir=str(HF_CACHE_DIR))
    collator = DynamicPairCollator(tokenizer, max_len=MAX_SEQ_LEN, pad_to_multiple_of=8 if device == "cuda" else 1)

    train_rows = read_jsonl(PROCESSED_DIR / "train.jsonl")
    val_rows = read_jsonl(PROCESSED_DIR / "val.jsonl")

    loader_kw = {
        "num_workers": NUM_WORKERS,
        "pin_memory": (PIN_MEMORY and device == "cuda"),
        "persistent_workers": False,
        "collate_fn": collator,
        "worker_init_fn": _worker_init_fn,
    }
    if NUM_WORKERS > 0:
        loader_kw["prefetch_factor"] = PREFETCH_FACTOR

    train_loader = DataLoader(LegalPairDataset(train_rows, tokenizer), batch_size=BATCH_SIZE, shuffle=True, **loader_kw)
    val_loader = DataLoader(LegalPairDataset(val_rows, tokenizer), batch_size=EVAL_BATCH_SIZE, shuffle=False, **loader_kw)

    model = HybridLegalClassifier(
        model_name=PHOBERT_MODEL_NAME,
        num_features=NUM_HYBRID_FEATURES,
        hidden_dim=HIDDEN_DIM,
        num_labels=NUM_LABELS,
        dropout=DROPOUT,
        fusion_type=FUSION_TYPE,
        gradient_checkpointing=GRADIENT_CHECKPOINTING,
    ).to(device)

    # Tránh thông báo use_cache=True không tương thích với gradient checkpointing
    if hasattr(model.encoder, "config") and getattr(model.encoder.config, "use_cache", None) is True:
        model.encoder.config.use_cache = False

    if USE_TORCH_COMPILE and device == "cuda" and hasattr(torch, "compile"):
        try:
            model = torch.compile(model)
            print("[Train] Đã kích hoạt torch.compile()")
        except Exception as exc:
            print(f"[Train] Bỏ qua torch.compile: {exc}")

    class_weights = compute_class_weights(train_rows, device)
    loss_fn = build_loss_fn(class_weights=class_weights, loss_type=LOSS_TYPE)

    raw_model_ref = model._orig_mod if hasattr(model, "_orig_mod") else model
    backbone_params = list(raw_model_ref.encoder.parameters())
    head_params = [p for n, p in raw_model_ref.named_parameters() if not n.startswith("encoder.")]
    param_groups = [
        {"params": backbone_params, "lr": LR_BACKBONE},
        {"params": head_params, "lr": LR_HEAD},
    ]

    try:
        optimizer = torch.optim.AdamW(
            param_groups,
            weight_decay=WEIGHT_DECAY,
            fused=(USE_FUSED_ADAMW and device == "cuda"),
        )
        print(f"[Train] Optimizer=AdamW(fused={USE_FUSED_ADAMW and device == 'cuda'})")
    except (TypeError, RuntimeError):
        optimizer = torch.optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)
        print("[Train] Optimizer=AdamW(standard)")

    num_batches = len(train_loader)
    steps_per_epoch = math.ceil(num_batches / GRAD_ACCUM_STEPS)
    total_steps = steps_per_epoch * EPOCHS
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * WARMUP_RATIO),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "train_f1": [], "val_f1": []}
    best_f1 = -1.0
    best_epoch = 0
    patience = 0

    try:
        for epoch in range(1, EPOCHS + 1):
            t0 = time.perf_counter()
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()

            model.train()
            optimizer.zero_grad(set_to_none=True)
            running_loss = 0.0
            tr_preds, tr_targets = [], []

            pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")
            for step, batch in enumerate(pbar, start=1):
                ids = batch["input_ids"].to(device, non_blocking=True)
                mask = batch["attention_mask"].to(device, non_blocking=True)
                feats = batch["hybrid_feats"].to(device, non_blocking=True)
                lbl = batch["label"].to(device, non_blocking=True)

                win_start = ((step - 1) // GRAD_ACCUM_STEPS) * GRAD_ACCUM_STEPS
                cur_accum = min(GRAD_ACCUM_STEPS, num_batches - win_start)

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    logits = model(ids, mask, feats)
                    loss_raw = loss_fn(logits, lbl)
                    loss = loss_raw / cur_accum

                scaler.scale(loss).backward()
                running_loss += loss_raw.item() * lbl.size(0)
                tr_preds.extend(logits.detach().argmax(dim=-1).cpu().tolist())
                tr_targets.extend(lbl.cpu().tolist())

                if step % GRAD_ACCUM_STEPS == 0 or step == num_batches:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                pbar.set_postfix(loss=f"{loss_raw.item():.4f}", seq=ids.size(1))

            tr_loss = running_loss / max(len(tr_targets), 1)
            tr_acc = accuracy_score(tr_targets, tr_preds)
            tr_f1 = f1_score(tr_targets, tr_preds, average="macro", zero_division=0)
            va_loss, va_acc, va_f1 = evaluate_epoch(model, val_loader, loss_fn, device, amp_dtype)
            elapsed = time.perf_counter() - t0
            hw_ep = get_hw_stats()

            history["train_loss"].append(round(float(tr_loss), 5))
            history["val_loss"].append(round(float(va_loss), 5))
            history["train_acc"].append(round(float(tr_acc), 5))
            history["val_acc"].append(round(float(va_acc), 5))
            history["train_f1"].append(round(float(tr_f1), 5))
            history["val_f1"].append(round(float(va_f1), 5))

            print(
                f"[Epoch {epoch:02d}] {elapsed:.1f}s | peakVRAM={hw_ep['vram_peak_alloc_gb']:.2f}GB | "
                f"RAM={hw_ep['ram_used_gb']:.1f}/{hw_ep['ram_total_gb']:.1f}GB | "
                f"tr_loss={tr_loss:.4f} f1={tr_f1:.4f} | va_loss={va_loss:.4f} acc={va_acc:.4f} f1={va_f1:.4f}"
            )

            if va_f1 > best_f1:
                best_f1 = va_f1
                best_epoch = epoch
                patience = 0
                raw_state = (model._orig_mod if hasattr(model, "_orig_mod") else model).state_dict()
                torch.save(raw_state, CHECKPOINT_DIR / "best_model.pt")
                meta = {
                    "model_name": PHOBERT_MODEL_NAME,
                    "num_features": NUM_HYBRID_FEATURES,
                    "hidden_dim": HIDDEN_DIM,
                    "num_labels": NUM_LABELS,
                    "dropout": DROPOUT,
                    "fusion_type": FUSION_TYPE,
                    "loss_type": LOSS_TYPE,
                    "focal_gamma": FOCAL_GAMMA,
                    "label_smoothing": LABEL_SMOOTHING,
                    "hybrid_alpha": HYBRID_ALPHA,
                    "rrf_k": RRF_K,
                    "max_seq_len": MAX_SEQ_LEN,
                    "amp_dtype": str(amp_dtype),
                    "gpu_name": hw["gpu_name"],
                    "best_epoch": best_epoch,
                    "best_val_f1": round(float(best_f1), 5),
                }
                with open(CHECKPOINT_DIR / "best_config.json", "w", encoding="utf-8") as f:
                    json.dump(meta, f, ensure_ascii=False, indent=2)
            else:
                patience += 1
                if patience >= EARLY_STOPPING_PATIENCE:
                    print(f"[EarlyStopping] Dừng sớm ở epoch {epoch}. Best epoch={best_epoch} (val_f1={best_f1:.4f}).")
                    break
    except torch.cuda.OutOfMemoryError:
        clear_memory(device)
        print(
            "[LỖI CUDA OOM] Hết VRAM 6GB! Hãy giảm BATCH_SIZE=8, tăng GRAD_ACCUM_STEPS=4 "
            "trong src/config.py, hoặc đóng bớt tab trình duyệt dùng GPU trên Hyprland."
        )
        raise

    with open(CHECKPOINT_DIR / "history.json", "w", encoding="utf-8") as f:
        json.dump({"best_epoch": best_epoch, "history": history}, f, ensure_ascii=False, indent=2)
    del model, optimizer, scaler
    clear_memory(device)
    print(f"[HOÀN TẤT BƯỚC 2] Đã lưu trọng số tại {CHECKPOINT_DIR / 'best_model.pt'}")


if __name__ == "__main__":
    main()