"""Kiến trúc Hybrid PhoBERT + BM25/FAISS (SDPA, Gradient Checkpointing, GELU, FocalLoss)."""
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from config import (
    DROPOUT,
    FOCAL_GAMMA,
    FUSION_TYPE,
    GRADIENT_CHECKPOINTING,
    HF_CACHE_DIR,
    HIDDEN_DIM,
    LABEL_SMOOTHING,
    LOSS_TYPE,
    NUM_HYBRID_FEATURES,
    NUM_LABELS,
    PHOBERT_MODEL_NAME,
    USE_SDPA,
)


def load_backbone(model_name: str = PHOBERT_MODEL_NAME, cache_dir: str = str(HF_CACHE_DIR)) -> AutoModel:
    """Nạp PhoBERT ưu tiên PyTorch 2.x SDPA (Flash/Mem-Efficient Attention)."""
    if USE_SDPA:
        try:
            return AutoModel.from_pretrained(model_name, cache_dir=cache_dir, attn_implementation="sdpa")
        except (ValueError, TypeError):
            pass
    return AutoModel.from_pretrained(model_name, cache_dir=cache_dir)


class HybridLegalClassifier(nn.Module):
    def __init__(
        self,
        model_name: str = PHOBERT_MODEL_NAME,
        num_features: int = NUM_HYBRID_FEATURES,
        hidden_dim: int = HIDDEN_DIM,
        num_labels: int = NUM_LABELS,
        dropout: float = DROPOUT,
        fusion_type: str = FUSION_TYPE,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.fusion_type = fusion_type
        self.encoder = load_backbone(model_name, str(HF_CACHE_DIR))
        enc_dim = self.encoder.config.hidden_size

        if gradient_checkpointing and hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

        self.text_proj = nn.Sequential(
            nn.Linear(enc_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.tab_proj = nn.Sequential(
            nn.Linear(num_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        if fusion_type == "gated":
            self.gate = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.Sigmoid(),
            )
            self.fusion_norm = nn.LayerNorm(hidden_dim)
        else:
            self.concat_proj = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_labels),
        )

    def pool_encoder(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        seq = out.last_hidden_state
        cls_emb = seq[:, 0, :]
        mask = attention_mask.unsqueeze(-1).to(seq.dtype)
        mean_emb = (seq * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        return torch.cat([cls_emb, mean_emb], dim=-1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        hybrid_feats: torch.Tensor,
        return_embedding: bool = False,
    ):
        text_raw = self.pool_encoder(input_ids, attention_mask)
        h_text = self.text_proj(text_raw)
        h_tab = self.tab_proj(hybrid_feats.to(h_text.dtype))

        if self.fusion_type == "gated":
            g = self.gate(torch.cat([h_text, h_tab], dim=-1))
            fused = self.fusion_norm(g * h_text + (1.0 - g) * h_tab)
        else:
            fused = self.concat_proj(torch.cat([h_text, h_tab], dim=-1))

        logits = self.classifier(fused)
        if return_embedding:
            return logits, fused
        return logits


class FocalLoss(nn.Module):
    """Focal Loss luôn tính ở FP32 để ổn định số học dưới AMP bf16/fp16."""

    def __init__(
        self,
        gamma: float = FOCAL_GAMMA,
        weight: Optional[torch.Tensor] = None,
        label_smoothing: float = LABEL_SMOOTHING,
    ):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        log_probs = F.log_softmax(logits_f, dim=-1)
        probs = log_probs.exp()
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(min=1e-6, max=1.0)
        ce = F.cross_entropy(
            logits_f,
            targets,
            weight=self.weight,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        return (((1.0 - pt) ** self.gamma) * ce).mean()


def build_loss_fn(class_weights: Optional[torch.Tensor] = None, loss_type: str = LOSS_TYPE) -> nn.Module:
    if loss_type == "focal":
        return FocalLoss(gamma=FOCAL_GAMMA, weight=class_weights, label_smoothing=LABEL_SMOOTHING)
    return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTHING)