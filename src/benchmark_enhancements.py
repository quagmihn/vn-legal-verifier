import argparse
import gc
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import evaluate as eval_mod
from model import (
    E5_MODEL_NAME,
    LABEL_NAMES,
    PHOBERT_MODEL_NAME,
    CustomEarlyStopping,
    HybridLegalRetriever,
    LegalMultimodalVerifier,
    SwiGLU,
    _mean_pooling,
    get_activation,
    get_loss_function,
)
from train import (
    BATCH_SIZE,
    DROPOUT,
    EARLY_STOPPING_PATIENCE,
    EPOCHS,
    FREEZE_LAYERS,
    FUSION_MODE,
    GRAD_ACCUM_STEPS,
    LEARNING_RATE,
    MAX_SEQ_LEN,
    NUM_WORKERS,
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
MODELS_DIR = BASE_DIR / "models"
TEST_ENH_DIR = MODELS_DIR / "test" / "enhancements"
REPORT_ENH_DIR = BASE_DIR / "model" / "report" / "enhancements"


class NoisyCuesDataset(LegalVerificationDataset):
    """Mở rộng LegalVerificationDataset với xác suất có ảnh 50% và nhiễu Gaussian cho visual_cues."""

    def __getitem__(self, idx: int):
        if not self.is_train:
            return super().__getitem__(idx)

        label = int(self.labels[idx])
        mut = self.mut_types[idx]
        has_img = 0.0
        vis_cues = np.zeros(6, dtype=np.float32)
        if np.random.rand() < 0.50:
            has_img = 1.0
            red_x = 0.85 if (label == 0 and mut == "negation_flip") else 0.02
            vis_cues = np.array([red_x * 0.25, red_x, 0.22, 0.18, 0.25, 0.30], dtype=np.float32)
            vis_cues = np.clip(vis_cues + np.random.normal(0.0, 0.05, size=6).astype(np.float32), 0.0, 1.0)

        return (
            self.claims[idx],
            self.articles[idx],
            torch.tensor(vis_cues, dtype=torch.float32),
            torch.tensor(has_img, dtype=torch.float32),
            torch.tensor(label, dtype=torch.long),
        )


class EnhancedMultimodalVerifier(LegalMultimodalVerifier):
    """Mở rộng LegalMultimodalVerifier hỗ trợ SwiGLU, Cross-Modal Attention và Modality Dropout."""

    def __init__(
        self,
        *args,
        use_swiglu: bool = False,
        use_cross_attn: bool = False,
        modality_dropout: float = 0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.use_cross_attn = use_cross_attn
        self.modality_dropout = modality_dropout
        dropout = kwargs.get("dropout", 0.25)
        activation_name = kwargs.get("activation_name", "gelu")

        text_fused_dim = (256 if self.use_e5 else 0) + (256 if self.use_phobert else 0)
        if use_cross_attn:
            cnn_dim = 512 if self.vision_backbone_name == "resnet18" else 576
            self.cnn_spatial = (
                nn.Sequential(*list(self.cnn.children())[:-2])
                if self.vision_backbone_name == "resnet18"
                else self.cnn.features
            )
            self.vis_token_proj = nn.Linear(cnn_dim, 256)
            self.cue_token_proj = nn.Linear(6, 256)
            self.text_q_proj = nn.Linear(text_fused_dim, 256)
            self.cross_attn = nn.MultiheadAttention(embed_dim=256, num_heads=4, dropout=dropout, batch_first=True)
            self.vis_attn_out = nn.Sequential(
                nn.Linear(256, 128),
                nn.LayerNorm(128),
                get_activation(activation_name),
                nn.Dropout(dropout),
            )

        if use_swiglu:
            total_in = self.classifier[0].in_features
            self.classifier = nn.Sequential(
                SwiGLU(total_in, 256, dropout=dropout),
                SwiGLU(256, 128, dropout=dropout * 0.5),
                nn.Linear(128, kwargs.get("num_classes", 3)),
            )

    def forward(
        self,
        e5_claim_ids: Optional[torch.Tensor] = None,
        e5_claim_mask: Optional[torch.Tensor] = None,
        e5_art_ids: Optional[torch.Tensor] = None,
        e5_art_mask: Optional[torch.Tensor] = None,
        pho_pair_ids: Optional[torch.Tensor] = None,
        pho_pair_mask: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        visual_cues: Optional[torch.Tensor] = None,
        has_image: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        text_parts = []
        batch_size = e5_claim_ids.size(0) if e5_claim_ids is not None else pho_pair_ids.size(0)
        device = e5_claim_ids.device if e5_claim_ids is not None else pho_pair_ids.device

        if self.use_e5:
            c_out = self.e5_encoder(input_ids=e5_claim_ids, attention_mask=e5_claim_mask)
            a_out = self.e5_encoder(input_ids=e5_art_ids, attention_mask=e5_art_mask)
            c_emb = _mean_pooling(c_out.last_hidden_state, e5_claim_mask)
            a_emb = _mean_pooling(a_out.last_hidden_state, e5_art_mask)
            pair_inter = torch.cat([c_emb, a_emb, torch.abs(c_emb - a_emb), c_emb * a_emb], dim=1)
            text_parts.append(self.e5_pair_proj(pair_inter.to(c_out.last_hidden_state.dtype)))

        if self.use_phobert:
            p_out = self.phobert_encoder(input_ids=pho_pair_ids, attention_mask=pho_pair_mask)
            p_emb = _mean_pooling(p_out.last_hidden_state, pho_pair_mask)
            text_parts.append(self.pho_proj(p_emb.to(p_out.last_hidden_state.dtype)))

        text_feat = torch.cat(text_parts, dim=1)
        dtype = text_feat.dtype

        if images is not None and visual_cues is not None:
            img_flag = (
                has_image.to(device=device, dtype=dtype)
                if has_image is not None
                else torch.ones((batch_size, 1), device=device, dtype=dtype)
            )
            if self.use_cross_attn:
                spatial_map = self.cnn_spatial(images).flatten(2).transpose(1, 2)
                vis_tokens = torch.cat(
                    [self.vis_token_proj(spatial_map), self.cue_token_proj(visual_cues).unsqueeze(1)], dim=1
                )
                q_text = self.text_q_proj(text_feat).unsqueeze(1)
                vis_aligned, _ = self.cross_attn(q_text, vis_tokens, vis_tokens)
                vis_feat = self.vis_attn_out(vis_aligned.squeeze(1)) * img_flag
            else:
                cnn_feat = self.cnn(images)
                vis_feat = self.vision_proj(torch.cat([cnn_feat, visual_cues], dim=1)) * img_flag

            if self.training and self.modality_dropout > 0.0:
                keep_vis = (torch.rand((batch_size, 1), device=device) >= self.modality_dropout).to(dtype)
                vis_feat = vis_feat * keep_vis
                img_flag = img_flag * keep_vis
        else:
            vis_feat = torch.zeros((batch_size, 128), device=device, dtype=dtype)
            img_flag = torch.zeros((batch_size, 1), device=device, dtype=dtype)

        fused = torch.cat([text_feat, vis_feat, img_flag], dim=1)
        gated = fused * self.fusion_gate(fused)
        return self.classifier(gated)


def run_epoch_rdrop(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: Optional[torch.amp.GradScaler],
    use_amp: bool,
    grad_accum: int,
    rdrop_beta: float,
    step_lr_log: list,
    desc: str,
):
    from sklearn.metrics import accuracy_score, f1_score

    model.train()
    total_loss = 0.0
    preds_all, targets_all = [], []
    optimizer.zero_grad(set_to_none=True)
    pbar = tqdm(enumerate(loader), total=len(loader), desc=desc, leave=False)

    for step, batch in pbar:
        labels = batch.pop("labels").to(device, non_blocking=True)
        inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

        if use_amp and scaler is not None:
            with torch.amp.autocast("cuda"):
                logits1 = model(**inputs)
                logits2 = model(**inputs)
                ce_loss = 0.5 * (criterion(logits1, labels) + criterion(logits2, labels))
                p1 = F.log_softmax(logits1, dim=-1)
                p2 = F.log_softmax(logits2, dim=-1)
                kl = 0.5 * (
                    F.kl_div(p1, p2.exp(), reduction="batchmean")
                    + F.kl_div(p2, p1.exp(), reduction="batchmean")
                )
                raw_loss = ce_loss + rdrop_beta * kl
                loss = raw_loss / grad_accum
            scaler.scale(loss).backward()
            if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scheduler is not None:
                    scheduler.step()
                step_lr_log.append(optimizer.param_groups[0]["lr"])
        else:
            logits1 = model(**inputs)
            logits2 = model(**inputs)
            ce_loss = 0.5 * (criterion(logits1, labels) + criterion(logits2, labels))
            p1 = F.log_softmax(logits1, dim=-1)
            p2 = F.log_softmax(logits2, dim=-1)
            kl = 0.5 * (
                F.kl_div(p1, p2.exp(), reduction="batchmean")
                + F.kl_div(p2, p1.exp(), reduction="batchmean")
            )
            raw_loss = ce_loss + rdrop_beta * kl
            loss = raw_loss / grad_accum
            loss.backward()
            if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if scheduler is not None:
                    scheduler.step()
                step_lr_log.append(optimizer.param_groups[0]["lr"])

        bs = labels.size(0)
        total_loss += raw_loss.item() * bs
        preds_all.extend(torch.argmax(logits1, dim=1).cpu().numpy())
        targets_all.extend(labels.cpu().numpy())

    return (
        total_loss / len(loader.dataset),
        accuracy_score(targets_all, preds_all),
        f1_score(targets_all, preds_all, average="macro", zero_division=0),
    )


def build_optimizer(model: nn.Module, lr: float, transformer_lr: float, freeze_layers: int, use_llrd: bool):
    transformer_params = [
        p for n, p in model.named_parameters()
        if ("e5_encoder" in n or "phobert_encoder" in n) and p.requires_grad
    ]
    head_params = [
        p for n, p in model.named_parameters()
        if not ("e5_encoder" in n or "phobert_encoder" in n) and p.requires_grad
    ]
    if not use_llrd:
        return torch.optim.AdamW(
            [{"params": head_params, "lr": lr}, {"params": transformer_params, "lr": transformer_lr}],
            weight_decay=WEIGHT_DECAY,
        )

    llrd_decay = 0.90
    num_layers = 12
    opt_groups = [{"params": head_params, "lr": lr}]
    assigned_ids = {id(p) for p in head_params}
    for layer_idx in range(freeze_layers, num_layers):
        layer_lr = transformer_lr * (llrd_decay ** (num_layers - 1 - layer_idx))
        layer_tag = f"encoder.layer.{layer_idx}."
        layer_p = [
            p for n, p in model.named_parameters()
            if layer_tag in n and p.requires_grad and id(p) not in assigned_ids
        ]
        if layer_p:
            opt_groups.append({"params": layer_p, "lr": layer_lr})
            assigned_ids.update(id(p) for p in layer_p)
    rem_p = [p for p in transformer_params if id(p) not in assigned_ids]
    if rem_p:
        opt_groups.append({"params": rem_p, "lr": transformer_lr * (llrd_decay ** num_layers)})
    return torch.optim.AdamW(opt_groups, weight_decay=WEIGHT_DECAY)


def get_enhancement_experiments() -> List[Dict]:
    return [
        {
            "name": "01_baseline",
            "desc": "Baseline (GELU, Focal gamma=2.0, Freeze=9)",
            "activation": "gelu",
            "loss": "focal",
            "gamma": 2.0,
            "class_mult": [1.0, 1.0, 1.0],
            "freeze_layers": 9,
            "use_swiglu": False,
            "use_cross_attn": False,
            "use_llrd": False,
            "use_grad_ckpt": False,
            "rdrop_beta": 0.0,
            "modality_dropout": 0.0,
            "noisy_cues": False,
        },
        {
            "name": "02_swiglu_head",
            "desc": "Classifier SwiGLU (Gated MLP)",
            "activation": "silu",
            "loss": "focal",
            "gamma": 2.0,
            "class_mult": [1.0, 1.0, 1.0],
            "freeze_layers": 9,
            "use_swiglu": True,
            "use_cross_attn": False,
            "use_llrd": False,
            "use_grad_ckpt": False,
            "rdrop_beta": 0.0,
            "modality_dropout": 0.0,
            "noisy_cues": False,
        },
        {
            "name": "03_gamma1.5_weighted",
            "desc": "Focal gamma=1.5 + class_weights [1.25, 1.0, 0.85]",
            "activation": "gelu",
            "loss": "focal",
            "gamma": 1.5,
            "class_mult": [1.25, 1.0, 0.85],
            "freeze_layers": 9,
            "use_swiglu": False,
            "use_cross_attn": False,
            "use_llrd": False,
            "use_grad_ckpt": False,
            "rdrop_beta": 0.0,
            "modality_dropout": 0.0,
            "noisy_cues": False,
        },
        {
            "name": "04_poly_ce",
            "desc": "Poly1CrossEntropyLoss (epsilon=1.0)",
            "activation": "gelu",
            "loss": "poly_ce",
            "gamma": 2.0,
            "class_mult": [1.0, 1.0, 1.0],
            "freeze_layers": 9,
            "use_swiglu": False,
            "use_cross_attn": False,
            "use_llrd": False,
            "use_grad_ckpt": False,
            "rdrop_beta": 0.0,
            "modality_dropout": 0.0,
            "noisy_cues": False,
        },
        {
            "name": "05_label_smoothing",
            "desc": "CrossEntropy + Label Smoothing (0.08)",
            "activation": "gelu",
            "loss": "label_smoothing",
            "gamma": 2.0,
            "class_mult": [1.0, 1.0, 1.0],
            "freeze_layers": 9,
            "use_swiglu": False,
            "use_cross_attn": False,
            "use_llrd": False,
            "use_grad_ckpt": False,
            "rdrop_beta": 0.0,
            "modality_dropout": 0.0,
            "noisy_cues": False,
        },
        {
            "name": "06_llrd_freeze6",
            "desc": "Freeze=6 + LLRD (0.90) + Grad Checkpointing",
            "activation": "gelu",
            "loss": "focal",
            "gamma": 2.0,
            "class_mult": [1.0, 1.0, 1.0],
            "freeze_layers": 6,
            "use_swiglu": False,
            "use_cross_attn": False,
            "use_llrd": True,
            "use_grad_ckpt": True,
            "rdrop_beta": 0.0,
            "modality_dropout": 0.0,
            "noisy_cues": False,
        },
        {
            "name": "07_rdrop_mod_dropout",
            "desc": "R-Drop (beta=0.7) + Modality Dropout (0.5) + Noisy Cues",
            "activation": "gelu",
            "loss": "focal",
            "gamma": 2.0,
            "class_mult": [1.0, 1.0, 1.0],
            "freeze_layers": 9,
            "use_swiglu": False,
            "use_cross_attn": False,
            "use_llrd": False,
            "use_grad_ckpt": False,
            "rdrop_beta": 0.7,
            "modality_dropout": 0.5,
            "noisy_cues": True,
        },
        {
            "name": "08_cross_modal_attn",
            "desc": "Cross-Modal Attention Fusion (Spatial ResNet18 + Text Q)",
            "activation": "gelu",
            "loss": "focal",
            "gamma": 2.0,
            "class_mult": [1.0, 1.0, 1.0],
            "freeze_layers": 9,
            "use_swiglu": False,
            "use_cross_attn": True,
            "use_llrd": False,
            "use_grad_ckpt": False,
            "rdrop_beta": 0.0,
            "modality_dropout": 0.0,
            "noisy_cues": False,
        },
    ]


def run_single_enhancement(
    exp: Dict,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    args,
    device: torch.device,
) -> Dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    use_amp = device.type == "cuda"
    use_e5 = args.fusion_mode in {"dual_transformer", "e5_only"}
    use_pho = args.fusion_mode in {"dual_transformer", "phobert_only"}

    ds_cls = NoisyCuesDataset if exp["noisy_cues"] else LegalVerificationDataset
    train_ds = ds_cls(train_df, is_train=True)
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
    full_weights = full_weights * np.array(exp["class_mult"], dtype=np.float32)
    class_weights = torch.tensor(full_weights, dtype=torch.float32, device=device)

    model = EnhancedMultimodalVerifier(
        num_classes=len(LABEL_NAMES),
        fusion_mode=args.fusion_mode,
        vision_backbone=args.vision_backbone,
        freeze_layers=exp["freeze_layers"],
        activation_name=exp["activation"],
        dropout=args.dropout,
        pretrained_vision=True,
        use_swiglu=exp["use_swiglu"],
        use_cross_attn=exp["use_cross_attn"],
        modality_dropout=exp["modality_dropout"],
    ).to(device)

    if exp["use_grad_ckpt"]:
        if model.use_e5:
            model.e5_encoder.gradient_checkpointing_enable()
        if model.use_phobert:
            model.phobert_encoder.gradient_checkpointing_enable()

    optimizer = build_optimizer(
        model,
        lr=args.lr,
        transformer_lr=args.transformer_lr,
        freeze_layers=exp["freeze_layers"],
        use_llrd=exp["use_llrd"],
    )
    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * args.warmup_ratio),
        num_training_steps=total_steps,
    )
    criterion = get_loss_function(
        exp["loss"],
        class_weights=class_weights,
        gamma=exp["gamma"],
        label_smoothing=0.08,
        poly_epsilon=1.0,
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
    print(f"\n================ ENHANCEMENT [{exp['name']}] ================")
    for epoch in range(1, args.epochs + 1):
        if exp["rdrop_beta"] > 0.0:
            tr_loss, tr_acc, tr_f1 = run_epoch_rdrop(
                model, train_loader, criterion, device, optimizer, scheduler, scaler,
                use_amp, args.grad_accum, exp["rdrop_beta"], history["step_lr_head"],
                desc=f"[{exp['name']}] Epoch {epoch:02d}/{args.epochs} [R-Drop]",
            )
        else:
            tr_loss, tr_acc, tr_f1 = run_epoch(
                model, train_loader, criterion, device, optimizer=optimizer, scheduler=scheduler,
                scaler=scaler, use_amp=use_amp, grad_accum=args.grad_accum,
                step_lr_log=history["step_lr_head"],
                desc=f"[{exp['name']}] Epoch {epoch:02d}/{args.epochs} [Train]",
            )
        va_loss, va_acc, va_f1 = run_epoch(
            model, val_loader, criterion, device, optimizer=None, scheduler=None,
            scaler=None, use_amp=use_amp, grad_accum=1,
            desc=f"[{exp['name']}] Epoch {epoch:02d}/{args.epochs} [Val]",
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
            f"[{exp['name']}] Epoch {epoch:02d}/{args.epochs} | "
            f"Train Loss: {tr_loss:.4f} F1: {tr_f1:.4f} | "
            f"Val Loss: {va_loss:.4f} Acc: {va_acc:.4f} F1: {va_f1:.4f}{flag}"
        )
        if early_stopper.early_stop:
            break
        if use_amp:
            torch.cuda.empty_cache()
        gc.collect()

    train_secs = time.time() - t0
    early_stopper.restore(model)

    TEST_ENH_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = TEST_ENH_DIR / f"{exp['name']}.pth"
    cfg = {
        "num_classes": len(LABEL_NAMES),
        "label_names": LABEL_NAMES,
        "fusion_mode": args.fusion_mode,
        "e5_name": E5_MODEL_NAME,
        "phobert_name": PHOBERT_MODEL_NAME,
        "vision_backbone": args.vision_backbone,
        "freeze_layers": exp["freeze_layers"],
        "activation_name": exp["activation"],
        "loss_name": exp["loss"],
        "dropout": args.dropout,
        "max_len": args.max_len,
    }
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": cfg,
            "enhancement": exp,
            "best_val_f1": float(early_stopper.best_score or 0.0),
        },
        ckpt_path,
    )

    exp_report_dir = REPORT_ENH_DIR / exp["name"]
    exp_report_dir.mkdir(parents=True, exist_ok=True)
    plot_training_curves(history, exp_report_dir / "training_curves.png")

    orig_figures_dir = eval_mod.FIGURES_DIR
    eval_mod.FIGURES_DIR = exp_report_dir
    try:
        metrics = eval_mod.evaluate_classifier(test_df, model, cfg, device)
    finally:
        eval_mod.FIGURES_DIR = orig_figures_dir

    del model, optimizer, scheduler, scaler
    if use_amp:
        torch.cuda.empty_cache()
    gc.collect()

    return {
        "experiment": exp["name"],
        "description": exp["desc"],
        "best_val_f1": float(early_stopper.best_score or 0.0),
        "test_accuracy": metrics["accuracy"],
        "test_macro_f1": metrics["macro_f1"],
        "epochs_ran": len(history["train_loss"]),
        "train_secs": train_secs,
        "weights_path": str(ckpt_path.relative_to(BASE_DIR)),
    }


def benchmark_retrieval_weights(test_df: pd.DataFrame, device: torch.device, max_queries: int = 300) -> None:
    retriever = HybridLegalRetriever(MODELS_DIR, PROCESSED_DIR / "legal_kb.parquet")
    if not retriever.load():
        print("[SKIP] Chưa có legal_faiss.index / legal_bm25.pkl trong models/, bỏ qua benchmark trọng số retrieval.")
        return

    e5_tok = AutoTokenizer.from_pretrained(E5_MODEL_NAME)
    valid_df = test_df[test_df["label_id"] == 1].dropna(subset=["full_citation"]).head(max_queries)

    alphas = [0.0, 0.25, 0.35, 0.40, 0.50, 0.65, 1.0]
    rrf_ks = [20, 25, 30, 45]
    rows = []

    for rrf_k in rrf_ks:
        for alpha in alphas:
            r1, r3, r5, mrr = [], [], [], []
            for _, row in tqdm(
                valid_df.iterrows(),
                total=len(valid_df),
                desc=f"Retrieval alpha={alpha:.2f}, rrf_k={rrf_k}",
                leave=False,
            ):
                target_cit = str(row["full_citation"])
                hits = retriever.search(
                    query=str(row["claim_text"]),
                    model=None,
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
                mrr.append(1.0 / (hit_cits.index(target_cit) + 1) if target_cit in hit_cits else 0.0)

            rows.append({
                "alpha_dense": alpha,
                "rrf_k": rrf_k,
                "Recall@1": float(np.mean(r1)),
                "Recall@3": float(np.mean(r3)),
                "Recall@5": float(np.mean(r5)),
                "MRR@5": float(np.mean(mrr)),
            })

    REPORT_ENH_DIR.mkdir(parents=True, exist_ok=True)
    ret_df = pd.DataFrame(rows)
    txt_path = REPORT_ENH_DIR / "retrieval_sensitivity.txt"
    table_str = ret_df.to_string(index=False, float_format=lambda x: f"{x:.4f}")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("ANH HUONG CUA TRONG SO alpha_dense VA HANG SO rrf_k TRONG HYBRID RETRIEVAL\n")
        f.write("=" * 80 + "\n")
        f.write(table_str + "\n")
        f.write("=" * 80 + "\n")
    print(f"\n{table_str}\n")
    print(f"[REPORT] Đã lưu bảng nhạy cảm retrieval tại: {txt_path}")

    piv = ret_df.pivot(index="rrf_k", columns="alpha_dense", values="Recall@5")
    plt.figure(figsize=(9, 4.8))
    sns.heatmap(piv, annot=True, fmt=".4f", cmap="YlGnBu")
    plt.title("Recall@5 theo cặp trọng số (alpha_dense, rrf_k)")
    plt.xlabel("alpha_dense (0.0 = BM25 Only, 1.0 = FAISS Only)")
    plt.ylabel("rrf_k")
    plt.tight_layout()
    plt.savefig(REPORT_ENH_DIR / "retrieval_alpha_rrf_heatmap.png", dpi=180)
    plt.close()


def save_enhancement_summary(results: List[Dict]) -> None:
    REPORT_ENH_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results)
    table_str = df.to_string(index=False, float_format=lambda x: f"{x:.4f}")
    txt_path = REPORT_ENH_DIR / "enhancement_results.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("BANG SO SANH CAC CAI TIEN CAU TRUC, LUONG THUC THI VA TRONG SO LOSS\n")
        f.write("=" * 110 + "\n")
        f.write(table_str + "\n")
        f.write("=" * 110 + "\n")
    print(f"\n{table_str}\n")
    print(f"[REPORT] Đã lưu bảng kết quả cải tiến tại: {txt_path}")

    fig, ax = plt.subplots(figsize=(11, 5.5))
    y = np.arange(len(df))
    h = 0.36
    b1 = ax.barh(y - h / 2, df["test_accuracy"], h, label="Test Accuracy", color="#2b8cbe")
    b2 = ax.barh(y + h / 2, df["test_macro_f1"], h, label="Test Macro-F1", color="#e34a33")
    ax.set_yticks(y)
    ax.set_yticklabels(df["experiment"])
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Điểm số")
    ax.set_title("So sánh hiệu năng các cải tiến cấu trúc & luồng huấn luyện")
    ax.legend(loc="lower right")
    for bar in list(b1) + list(b2):
        w = bar.get_width()
        ax.text(w + 0.008, bar.get_y() + bar.get_height() / 2, f"{w:.4f}", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(REPORT_ENH_DIR / "enhancement_comparison.png", dpi=180)
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark các cải tiến cấu trúc, luồng thực thi và trọng số (alpha_dense, rrf_k, gamma, class_weights)"
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--grad_accum", type=int, default=GRAD_ACCUM_STEPS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--transformer_lr", type=float, default=TRANSFORMER_LR)
    parser.add_argument("--warmup_ratio", type=float, default=WARMUP_RATIO)
    parser.add_argument("--fusion_mode", type=str, default=FUSION_MODE)
    parser.add_argument("--vision_backbone", type=str, default=VISION_BACKBONE)
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE)
    parser.add_argument("--max_len", type=int, default=MAX_SEQ_LEN)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max_ret_queries", type=int, default=300)
    parser.add_argument("--only_model", action="store_true", help="Chỉ chạy benchmark các cải tiến mô hình")
    parser.add_argument("--only_retrieval", action="store_true", help="Chỉ chạy benchmark trọng số alpha_dense & rrf_k")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df = pd.read_csv(PROCESSED_DIR / "train_nli.csv")
    val_df = pd.read_csv(PROCESSED_DIR / "val_nli.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test_nli.csv")

    if not args.only_retrieval:
        results = []
        for exp in get_enhancement_experiments():
            results.append(run_single_enhancement(exp, train_df, val_df, test_df, args, device))
        save_enhancement_summary(results)

    if not args.only_model:
        benchmark_retrieval_weights(test_df, device, max_queries=args.max_ret_queries)


if __name__ == "__main__":
    main()
