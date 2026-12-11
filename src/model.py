# =====================================================================
# CẢI TIẾN:
# [SwiGLU]: Đã bật sẵn class SwiGLU. Để áp dụng, bỏ comment khối `self.classifier = nn.Sequential(SwiGLU(...), ...)` trong LegalMultimodalVerifier.__init__.
# [Hàm Loss]: Đã bật sẵn `poly_epsilon`, `gamma`, `label_smoothing` trong get_loss_function().
#   Truyền qua CLI ở src/train.py (--gamma, --label_smoothing, --poly_epsilon).
# [Cross-Modal Attention]: Bỏ comment `self.cnn_spatial`, `self.vis_token_proj`,
#   `self.cue_token_proj`, `self.text_q_proj`, `self.cross_attn`, `self.vis_attn_out` trong __init__
#   và khối `spatial_map` trong forward() (cần train lại model).
# - [Modality Dropout]: Bỏ comment khối `if self.training:` trong forward().
# - [Hybrid Retrieval]: Bỏ comment `alpha_dense = 0.35` và `rrf_k = 25` trong search().
# =====================================================================

import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import faiss
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFile
from rank_bm25 import BM25Okapi
from torchvision import models, transforms
from transformers import AutoModel, AutoTokenizer

try:
    from pyvi import ViTokenizer

    HAS_PYVI = True
except Exception:
    HAS_PYVI = False

os.environ["TOKENIZERS_PARALLELISM"] = "false"
ImageFile.LOAD_TRUNCATED_IMAGES = True

IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

E5_MODEL_NAME = "intfloat/multilingual-e5-small"
PHOBERT_MODEL_NAME = "vinai/phobert-base-v2"

LABEL_NAMES = [
    "Vi phạm / Sai quy định",
    "Hợp pháp / Đúng quy định",
    "Không đủ căn cứ",
]


def segment_vietnamese(text: str) -> str:
    cleaned = " ".join(str(text).strip().split())
    if not cleaned:
        return "rỗng"
    if HAS_PYVI:
        return ViTokenizer.tokenize(cleaned)
    return cleaned


def get_image_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# ================= 1. PHÂN TÍCH ĐẶC TRƯNG THỊ GIÁC & DẤU X / BIỂN CẤM =================
def analyze_image_cues(pil_img: Image.Image) -> Tuple[np.ndarray, Dict[str, float]]:
    rgb = np.array(pil_img.convert("RGB"))
    h, w, _ = rgb.shape
    resized = cv2.resize(rgb, (256, 256))
    hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)

    mask_red1 = cv2.inRange(hsv, np.array([0, 90, 70]), np.array([12, 255, 255]))
    mask_red2 = cv2.inRange(hsv, np.array([168, 90, 70]), np.array([180, 255, 255]))
    red_mask = cv2.bitwise_or(mask_red1, mask_red2)
    red_ratio = float(np.mean(red_mask > 0))

    k_diag1 = np.eye(15, dtype=np.uint8)
    k_diag2 = np.fliplr(k_diag1)
    hit1 = cv2.erode(red_mask, k_diag1)
    hit2 = cv2.erode(red_mask, k_diag2)
    cross_overlap = cv2.bitwise_and(
        cv2.dilate(hit1, np.ones((7, 7), np.uint8)),
        cv2.dilate(hit2, np.ones((7, 7), np.uint8)),
    )
    cross_score = float(np.clip(np.sum(cross_overlap > 0) / 180.0, 0.0, 1.0))

    bin_inv = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 10
    )
    dark_text_density = float(np.mean(bin_inv > 0))

    edges = cv2.Canny(gray, 80, 180)
    edge_density = float(np.mean(edges > 0))
    aspect_ratio = float(np.clip(w / max(h, 1), 0.2, 5.0) / 5.0)
    saturation_mean = float(np.mean(hsv[:, :, 1]) / 255.0)

    vec = np.array(
        [red_ratio, cross_score, dark_text_density, edge_density, aspect_ratio, saturation_mean],
        dtype=np.float32,
    )
    info = {
        "red_ratio": red_ratio,
        "has_red_cross_x": cross_score,
        "dark_text_density": dark_text_density,
        "edge_density": edge_density,
        "is_document_like": float(dark_text_density > 0.14 and saturation_mean < 0.25),
    }
    return vec, info


# ================= 2. HÀM KÍCH HOẠT, HÀM LOSS & EARLY STOPPING =================
def get_activation(name: str) -> nn.Module:
    name = name.lower().strip()
    activations = {
        "relu": nn.ReLU(inplace=True),
        "leaky_relu": nn.LeakyReLU(negative_slope=0.1, inplace=True),
        "gelu": nn.GELU(),
        "silu": nn.SiLU(inplace=True),
        "swish": nn.SiLU(inplace=True),
        "mish": nn.Mish(inplace=True),
        "elu": nn.ELU(inplace=True),
        "tanh": nn.Tanh(),
    }
    if name not in activations:
        raise ValueError(f"Hàm kích hoạt '{name}' chưa hỗ trợ: {list(activations.keys())}")
    return activations[name]


# Khối SwiGLU thay thế Linear -> LayerNorm -> GELU trong self.classifier
class SwiGLU(nn.Module):
    def __init__(self, in_features: int, hidden_features: int, dropout: float = 0.25):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_features)
        self.w1 = nn.Linear(in_features, hidden_features)
        self.w2 = nn.Linear(in_features, hidden_features)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.norm(F.silu(self.w1(x)) * self.w2(x)))


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        return (((1.0 - pt) ** self.gamma) * ce).mean()


class Poly1CrossEntropyLoss(nn.Module):
    def __init__(self, epsilon: float = 1.0, weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.epsilon = epsilon
        self.weight = weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        poly1 = ce + self.epsilon * (1.0 - pt)
        return poly1.mean()


def get_loss_function(
    name: str,
    class_weights: Optional[torch.Tensor] = None,
    gamma: float = 2.0,
    label_smoothing: float = 0.08,
    poly_epsilon: float = 1.0,
) -> nn.Module:
    name = name.lower().strip()
    if name == "cross_entropy":
        return nn.CrossEntropyLoss(weight=class_weights)
    if name == "focal":
        return FocalLoss(gamma=gamma, weight=class_weights)
    if name == "label_smoothing":
        return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    if name == "poly_ce":
        return Poly1CrossEntropyLoss(epsilon=poly_epsilon, weight=class_weights)
    raise ValueError(f"Hàm loss '{name}' chưa hỗ trợ: cross_entropy, focal, label_smoothing, poly_ce")


class CustomEarlyStopping:
    def __init__(
        self,
        patience: int = 3,
        min_delta: float = 1e-4,
        mode: str = "min",
        restore_best_weights: bool = True,
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.restore_best_weights = restore_best_weights
        self.best_score: Optional[float] = None
        self.counter = 0
        self.early_stop = False
        self.best_state: Optional[Dict[str, torch.Tensor]] = None

    def _is_improvement(self, score: float) -> bool:
        if self.best_score is None:
            return True
        if self.mode == "min":
            return score < (self.best_score - self.min_delta)
        return score > (self.best_score + self.min_delta)

    def step(self, score: float, model: nn.Module) -> bool:
        if self._is_improvement(score):
            self.best_score = score
            self.counter = 0
            if self.restore_best_weights:
                self.best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            return True

        self.counter += 1
        if self.counter >= self.patience:
            self.early_stop = True
        return False

    def restore(self, model: nn.Module) -> None:
        if self.restore_best_weights and self.best_state is not None:
            model.load_state_dict(self.best_state)


# ================= 3. KIẾN TRÚC FUSION ĐA MÔ HÌNH (TRANSFORMERS + VISION) =================
def _freeze_transformer_layers(backbone: nn.Module, freeze_layers: int) -> None:
    if freeze_layers <= 0:
        return
    if hasattr(backbone, "embeddings"):
        for p in backbone.embeddings.parameters():
            p.requires_grad = False
    if hasattr(backbone, "encoder") and hasattr(backbone.encoder, "layer"):
        for layer in backbone.encoder.layer[:freeze_layers]:
            for p in layer.parameters():
                p.requires_grad = False


def _mean_pooling(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
    summed = torch.sum(last_hidden.float() * mask, dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-6)
    return F.normalize(summed / counts, p=2, dim=1)


class LegalMultimodalVerifier(nn.Module):
    def __init__(
        self,
        num_classes: int = 3,
        fusion_mode: str = "dual_transformer",
        e5_name: str = E5_MODEL_NAME,
        phobert_name: str = PHOBERT_MODEL_NAME,
        vision_backbone: str = "resnet18",
        freeze_layers: int = 9,
        activation_name: str = "gelu",
        dropout: float = 0.25,
        pretrained_vision: bool = True,
    ):
        super().__init__()
        self.fusion_mode = fusion_mode
        self.e5_name = e5_name
        self.phobert_name = phobert_name
        self.vision_backbone_name = vision_backbone

        self.use_e5 = fusion_mode in {"dual_transformer", "e5_only"}
        self.use_phobert = fusion_mode in {"dual_transformer", "phobert_only"}

        if self.use_e5:
            self.e5_encoder = AutoModel.from_pretrained(e5_name)
            _freeze_transformer_layers(self.e5_encoder, freeze_layers)
            e5_dim = self.e5_encoder.config.hidden_size
            self.e5_pair_proj = nn.Sequential(
                nn.Linear(e5_dim * 4, 256),
                nn.LayerNorm(256),
                get_activation(activation_name),
                nn.Dropout(dropout),
            )
        else:
            self.e5_pair_proj = None

        if self.use_phobert:
            self.phobert_encoder = AutoModel.from_pretrained(phobert_name)
            _freeze_transformer_layers(self.phobert_encoder, freeze_layers)
            pho_dim = self.phobert_encoder.config.hidden_size
            self.pho_proj = nn.Sequential(
                nn.Linear(pho_dim, 256),
                nn.LayerNorm(256),
                get_activation(activation_name),
                nn.Dropout(dropout),
            )
        else:
            self.pho_proj = None

        text_fused_dim = (256 if self.use_e5 else 0) + (256 if self.use_phobert else 0)

        if vision_backbone == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained_vision else None
            self.cnn = models.resnet18(weights=weights)
            cnn_dim = self.cnn.fc.in_features
            self.cnn.fc = nn.Identity()
        else:
            weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained_vision else None
            self.cnn = models.mobilenet_v3_small(weights=weights)
            cnn_dim = self.cnn.classifier[0].in_features
            self.cnn.classifier = nn.Identity()

        for p in self.cnn.parameters():
            p.requires_grad = False

        self.vision_proj = nn.Sequential(
            nn.Linear(cnn_dim + 6, 128),
            nn.LayerNorm(128),
            get_activation(activation_name),
            nn.Dropout(dropout),
        )

        # [Cross-Modal Attention Fusion] thay thế Global Average Pooling + Concatenation:
        self.cnn_spatial = (
            nn.Sequential(*list(self.cnn.children())[:-2])
            if vision_backbone == "resnet18"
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

        total_in = text_fused_dim + 128 + 1
        self.fusion_gate = nn.Sequential(
            nn.Linear(total_in, total_in),
            nn.Sigmoid(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(total_in, 256),
            nn.LayerNorm(256),
            get_activation(activation_name),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            get_activation(activation_name),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, num_classes),
        )
        # Thay 2 khối ẩn của self.classifier bằng SwiGLU:
        # self.classifier = nn.Sequential(
        #     SwiGLU(total_in, 256, dropout=dropout),
        #     SwiGLU(256, 128, dropout=dropout * 0.5),
        #     nn.Linear(128, num_classes),
        # )

    @torch.no_grad()
    def encode_for_faiss(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        if not self.use_e5:
            raise RuntimeError("Cần bật e5_encoder cho FAISS.")
        out = self.e5_encoder(input_ids=input_ids, attention_mask=attention_mask)
        return _mean_pooling(out.last_hidden_state, attention_mask)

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
        batch_size = (
            e5_claim_ids.size(0) if e5_claim_ids is not None else pho_pair_ids.size(0)
        )
        device = e5_claim_ids.device if e5_claim_ids is not None else pho_pair_ids.device

        if self.use_e5:
            c_out = self.e5_encoder(input_ids=e5_claim_ids, attention_mask=e5_claim_mask)
            a_out = self.e5_encoder(input_ids=e5_art_ids, attention_mask=e5_art_mask)
            c_emb = _mean_pooling(c_out.last_hidden_state, e5_claim_mask)
            a_emb = _mean_pooling(a_out.last_hidden_state, e5_art_mask)
            pair_inter = torch.cat(
                [c_emb, a_emb, torch.abs(c_emb - a_emb), c_emb * a_emb], dim=1
            )
            text_parts.append(self.e5_pair_proj(pair_inter.to(c_out.last_hidden_state.dtype)))

        if self.use_phobert:
            p_out = self.phobert_encoder(input_ids=pho_pair_ids, attention_mask=pho_pair_mask)
            p_emb = _mean_pooling(p_out.last_hidden_state, pho_pair_mask)
            text_parts.append(self.pho_proj(p_emb.to(p_out.last_hidden_state.dtype)))

        text_feat = torch.cat(text_parts, dim=1)
        dtype = text_feat.dtype

        if images is not None and visual_cues is not None:
            cnn_feat = self.cnn(images)
            vis_feat = self.vision_proj(torch.cat([cnn_feat, visual_cues], dim=1))
            img_flag = (
                has_image.to(device=device, dtype=dtype)
                if has_image is not None
                else torch.ones((batch_size, 1), device=device, dtype=dtype)
            )
            vis_feat = vis_feat * img_flag
            # [Modality Dropout] dùng khi huấn luyện để tránh ỷ lại vào visual_cues/img_flag:
            # if self.training:
            #     keep_vis = (torch.rand((batch_size, 1), device=device) >= 0.5).to(dtype)
            #     vis_feat = vis_feat * keep_vis
            #     img_flag = img_flag * keep_vis
            # [Cross-Modal Attention] Cross-Modal Attention thay cho vis_feat gộp phẳng:
            spatial_map = self.cnn_spatial(images).flatten(2).transpose(1, 2)  # (B, H*W, cnn_dim)
            vis_tokens = torch.cat(
                [self.vis_token_proj(spatial_map), self.cue_token_proj(visual_cues).unsqueeze(1)], dim=1
            )
            q_text = self.text_q_proj(text_feat).unsqueeze(1)  # (B, 1, 256)
            vis_aligned, _ = self.cross_attn(q_text, vis_tokens, vis_tokens)
            vis_feat = self.vis_attn_out(vis_aligned.squeeze(1)) * img_flag
        else:
            vis_feat = torch.zeros((batch_size, 128), device=device, dtype=dtype)
            img_flag = torch.zeros((batch_size, 1), device=device, dtype=dtype)

        fused = torch.cat([text_feat, vis_feat, img_flag], dim=1)
        gated = fused * self.fusion_gate(fused)
        return self.classifier(gated)


# ================= 4. HỆ THỐNG TRUY XUẤT LAI (HYBRID FAISS + BM25 GHÉP TỪ & RRF) =================
VI_LEGAL_STOPWORDS = {
    "là", "của", "và", "các", "những", "được", "trong", "với", "cho", "theo",
    "tại", "về", "đến", "từ", "khi", "này", "đó", "có", "không", "người", "việc",
    "số", "năm", "tháng", "ngày", "đồng", "quy", "định", "pháp", "luật",
}


def _normalize_legal_numbers(text: str) -> str:
    """
    Chuẩn hóa tương đương số tiền/thời hạn giữa ngôn ngữ báo chí và văn bản luật:
      - '30 triệu' <-> '30000000'
      - '30.000.000' <-> '30000000' và '30 triệu'
    """
    s = str(text).lower()

    def _million_to_digits(m):
        num = m.group(1).replace(",", ".")
        try:
            val = int(float(num) * 1_000_000)
            return f"{m.group(0)} {val}"
        except Exception:
            return m.group(0)

    s = re.sub(r"\b(\d+(?:[.,]\d+)?)\s*triệu\b", _million_to_digits, s)

    def _dots_to_plain(m):
        raw = m.group(0)
        plain = raw.replace(".", "")
        if plain.isdigit():
            v = int(plain)
            if v >= 1_000_000 and v % 1_000_000 == 0:
                return f"{raw} {plain} {v // 1_000_000} triệu"
            return f"{raw} {plain}"
        return raw

    s = re.sub(r"\b\d{1,3}(?:\.\d{3})+\b", _dots_to_plain, s)
    return s


def _bm25_tokenize(text: str) -> List[str]:
    """Tách từ ghép tiếng Việt (pyvi) + chuẩn hóa số tiền để BM25 bắt trúng cụm từ khóa pháp lý."""
    norm = _normalize_legal_numbers(text)
    seg = segment_vietnamese(norm) if HAS_PYVI else norm
    raw_tokens = re.findall(r"[\w_]+", seg.lower())
    tokens = []
    for tok in raw_tokens:
        if len(tok) <= 1:
            continue
        if tok in VI_LEGAL_STOPWORDS:
            continue
        tokens.append(tok)
        # Giữ thêm cả âm tiết thành phần cho từ ghép dài để tăng độ phủ
        if "_" in tok:
            for sub in tok.split("_"):
                if len(sub) >= 2 and sub not in VI_LEGAL_STOPWORDS:
                    tokens.append(sub)
    return tokens if tokens else ["rỗng"]


class HybridLegalRetriever:
    """
    Kết hợp:
      1. Frozen Pretrained Multilingual-E5-Small (FAISS Inner Product) - không bị lệch vector do NLI.
      2. BM25Okapi trên từ ghép tiếng Việt + chuẩn hóa số tiền (triệu <-> .000.000).
      3. Reciprocal Rank Fusion (RRF) + tính điểm thật cho cả 2 nhánh (không gán 0.0).
    """

    def __init__(self, models_dir: Path, kb_path: Path):
        self.models_dir = Path(models_dir)
        self.kb_path = Path(kb_path)
        self.faiss_path = self.models_dir / "legal_faiss.index"
        self.bm25_path = self.models_dir / "legal_bm25.pkl"

        self.index: Optional[faiss.Index] = None
        self.bm25: Optional[BM25Okapi] = None
        self.kb_df: Optional[pd.DataFrame] = None
        self._dense_encoder: Optional[AutoModel] = None
        self._dense_device: Optional[torch.device] = None

    def _get_pretrained_dense_encoder(self, device: torch.device) -> AutoModel:
        if self._dense_encoder is None or self._dense_device != device:
            e5_ckpt = self.models_dir / "e5_legal_retriever"
            model_src = str(e5_ckpt) if e5_ckpt.exists() else E5_MODEL_NAME
            enc = AutoModel.from_pretrained(model_src).to(device)
            enc.eval()
            for p in enc.parameters():
                p.requires_grad = False
            self._dense_encoder = enc
            self._dense_device = device
        return self._dense_encoder

    @torch.no_grad()
    def _encode_texts(
        self, texts: List[str], tokenizer: AutoTokenizer, device: torch.device, max_len: int
    ) -> np.ndarray:
        encoder = self._get_pretrained_dense_encoder(device)
        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        ).to(device)
        out = encoder(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
        emb = _mean_pooling(out.last_hidden_state, enc["attention_mask"])
        return emb.cpu().numpy().astype(np.float32)

    def build(
        self,
        model: Optional[LegalMultimodalVerifier],
        tokenizer: AutoTokenizer,
        device: torch.device,
        batch_size: int = 64,
        max_len: int = 224,
    ) -> None:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        kb_df = pd.read_parquet(self.kb_path)
        passages = [
            f"passage: {row['full_citation']} | {row['content']}"
            for _, row in kb_df.iterrows()
        ]

        all_embs = []
        for i in range(0, len(passages), batch_size):
            batch_txt = passages[i : i + batch_size]
            emb_np = self._encode_texts(batch_txt, tokenizer, device, max_len=max_len)
            all_embs.append(emb_np)

        emb_matrix = np.vstack(all_embs)
        index = faiss.IndexFlatIP(emb_matrix.shape[1])
        index.add(emb_matrix)
        faiss.write_index(index, str(self.faiss_path))

        tokenized_corpus = [_bm25_tokenize(f"{row['full_citation']} {row['content']}") for _, row in kb_df.iterrows()]
        bm25 = BM25Okapi(tokenized_corpus)
        joblib.dump(bm25, self.bm25_path)

        self.kb_df = kb_df
        self.index = index
        self.bm25 = bm25
        print(f"[FAISS+BM25] Đã lập chỉ mục {index.ntotal:,} Điều/Khoản luật (Pretrained E5 + Segmented BM25).")

    def load(self) -> bool:
        if not (self.faiss_path.exists() and self.bm25_path.exists() and self.kb_path.exists()):
            return False
        self.kb_df = pd.read_parquet(self.kb_path)
        self.index = faiss.read_index(str(self.faiss_path))
        self.bm25 = joblib.load(self.bm25_path)
        return True

    @torch.no_grad()
    def search(
        self,
        query: str,
        model: Optional[LegalMultimodalVerifier],
        tokenizer: AutoTokenizer,
        device: torch.device,
        top_k: int = 5,
        alpha_dense: float = 0.25,
        max_len: int = 224,
        rrf_k: int = 20,
    ) -> List[Dict]:

        if self.index is None or self.bm25 is None or self.kb_df is None:
            return []

        q_emb = self._encode_texts([f"query: {query}"], tokenizer, device, max_len=max_len)

        candidate_k = min(max(top_k * 16, 80), self.index.ntotal)
        dense_scores, dense_ids = self.index.search(q_emb, candidate_k)
        dense_rank = {int(idx): r + 1 for r, idx in enumerate(dense_ids[0]) if idx >= 0}
        dense_map = {int(idx): float(sc) for idx, sc in zip(dense_ids[0], dense_scores[0]) if idx >= 0}

        q_tokens = _bm25_tokenize(query)
        bm25_raw = self.bm25.get_scores(q_tokens)
        top_bm25_ids = np.argsort(bm25_raw)[::-1][:candidate_k]
        max_bm25 = float(bm25_raw[top_bm25_ids[0]]) if len(top_bm25_ids) > 0 and bm25_raw[top_bm25_ids[0]] > 0 else 1.0
        bm25_rank = {int(idx): r + 1 for r, idx in enumerate(top_bm25_ids) if bm25_raw[idx] > 0}

        all_candidates = set(dense_map.keys()) | set(bm25_rank.keys())
        default_rank = candidate_k + 60
        max_rrf = 1.0 / (rrf_k + 1)

        scored = []
        for idx in all_candidates:
            if idx in dense_map:
                d_sc = dense_map[idx]
            else:
                doc_vec = self.index.reconstruct(int(idx))
                d_sc = float(np.dot(q_emb[0], doc_vec))

            b_sc = float(bm25_raw[idx]) / max_bm25 if max_bm25 > 0 else 0.0

            r_d = dense_rank.get(idx, default_rank)
            r_b = bm25_rank.get(idx, default_rank)
            rrf_val = alpha_dense * (1.0 / (rrf_k + r_d)) + (1.0 - alpha_dense) * (1.0 / (rrf_k + r_b))
            rrf_norm = rrf_val / max_rrf

            # Kết hợp RRF (chống lệch thang đo) + điểm thô đã hiệu chỉnh
            hybrid = 0.65 * rrf_norm + 0.35 * (alpha_dense * max(d_sc, 0.0) + (1.0 - alpha_dense) * b_sc)
            scored.append((hybrid, d_sc, b_sc, idx))

        scored.sort(key=lambda x: x[0], reverse=True)
        results = []
        for hybrid, d_sc, b_sc, idx in scored[:top_k]:
            row = self.kb_df.iloc[idx]
            results.append({
                "kb_id": int(row["kb_id"]),
                "hybrid_score": round(hybrid, 4),
                "faiss_score": round(d_sc, 4),
                "bm25_score": round(b_sc, 4),
                "law_name": str(row["law_name"]),
                "doc_number": str(row["doc_number"]),
                "year": str(row["year"]),
                "article": str(row["article"]),
                "clause": str(row["clause"]),
                "full_citation": str(row["full_citation"]),
                "content": str(row["content"]),
            })
        return results