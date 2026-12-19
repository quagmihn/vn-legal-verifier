"""Cấu hình trung tâm tối ưu cho Arch Hyprland + RTX 3050 6GB VRAM + 12GB RAM."""
import gc
import os
import random
from pathlib import Path
from typing import Dict, Optional

import numpy as np

# ===== BIẾN MÔI TRƯỜNG ĐẶT TRƯỚC KHI IMPORT TORCH / TRANSFORMERS / DATASETS =====
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

# ===================== 1. ĐƯỜNG DẪN THƯ MỤC (TỰ DÒ THEO VỊ TRÍ FILE) =====================
_AUTO_ROOT = Path(__file__).resolve().parent.parent
ROOT_DIR = Path(os.environ.get("VN_LEGAL_ROOT", _AUTO_ROOT)).expanduser().resolve()
DATA_DIR = ROOT_DIR / "data"
LAW_DOCX_DIR = DATA_DIR / "Luat"
RAW_HF_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

MODELS_DIR = ROOT_DIR / "models"
HF_CACHE_DIR = MODELS_DIR / "hf_cache"
HF_HUB_CACHE_DIR = HF_CACHE_DIR / "hub"
OCR_CACHE_DIR = MODELS_DIR / "ocr"
CHECKPOINT_DIR = MODELS_DIR / "checkpoints"

_DEFAULT_HF_TOKEN = Path.home() / ".cache" / "huggingface" / "token"
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("HF_HUB_CACHE", str(HF_HUB_CACHE_DIR))
os.environ.setdefault("HF_DATASETS_CACHE", str(RAW_HF_DIR))
if _DEFAULT_HF_TOKEN.exists():
    os.environ.setdefault("HF_TOKEN_PATH", str(_DEFAULT_HF_TOKEN))

# ===================== 2. SEED & NHÃN BÀI TOÁN =====================
SEED = 42
LABEL2ID = {
    "VI_PHAM": 0,
    "HOP_PHAP": 1,
    "CHUA_DU_CAN_CU": 2,
}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
LABEL_NAMES_VI = {
    0: "Vi phạm",
    1: "Hợp pháp",
    2: "Chưa đủ căn cứ",
}
NUM_LABELS = len(LABEL2ID)

# ===================== 3. DATASET HUGGING FACE =====================
HF_DATASETS = [
    "th1nhng0/vietnamese-legal-documents",
    "undertheseanlp/UTS_VLC",
    "GreenNode/zalo-ai-legal-text-retrieval-vn",
    "YuITC/Vietnamese-Legal-Documents",
    "thangvip/vietnamese-legal-qa",
    "nguyenlab/ALQAC",
]
MAX_HF_RAW_FILE_MB = 300

# ===================== 4. CẤU HÌNH PHẦN CỨNG PYTCH-CUDA =====================
REQUIRE_CUDA = False
USE_AMP = True
AMP_DTYPE = "auto"             # "auto" -> bf16 trên RTX 3050 Ampere; hoặc "fp16"
USE_TF32 = True
CUDNN_BENCHMARK = True
USE_SDPA = True
USE_FUSED_ADAMW = True
USE_TORCH_COMPILE = False
GRADIENT_CHECKPOINTING = True
USE_GPU_RETRIEVAL = True
GPU_RETRIEVAL_MAX_CHUNKS = 100_000

# ===================== 5. MÔ HÌNH & TIỀN XỬ LÝ =====================
PHOBERT_MODEL_NAME = "vinai/phobert-base-v2"
EMBEDDING_MODEL_NAME = "bkai-foundation-models/vietnamese-bi-encoder"
EMBEDDING_FALLBACK_NAME = "keepitreal/vietnamese-sbert"

MAX_SEQ_LEN = 256
CHUNK_MAX_WORDS = 140
CHUNK_OVERLAP_WORDS = 25

HF_STREAMING = True
MAX_HF_RECORDS_PER_DATASET = 10000
MAX_HF_BASE_ITEMS = 2500
DEDUP_JACCARD_THRESHOLD = 0.85

HARD_NEG_PER_RULE = 2
MULTI_CLAUSE_RATIO = 0.35
UNANSWERABLE_RATIO = 0.30

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# ===================== 6. HYBRID RETRIEVAL (BM25 + BI-ENCODER/FAISS) =====================
BM25_K1 = 1.5
BM25_B = 0.75
BM25_NORM_SCALE = 40.0
RRF_K = 60
HYBRID_ALPHA = 0.35
TOP_K_RETRIEVE = 5
EMBED_BATCH_SIZE = 32          # Giảm từ 64 -> 32 để hết cảnh báo expandable_segments OOM
NUM_HYBRID_FEATURES = 10

# ===================== 7. SIÊU THAM SỐ HUẤN LUYỆN =====================
FUSION_TYPE = "gated"
HIDDEN_DIM = 256
DROPOUT = 0.25

LOSS_TYPE = "focal"
FOCAL_GAMMA = 1.5
LABEL_SMOOTHING = 0.05

EPOCHS = 12
BATCH_SIZE = 16
EVAL_BATCH_SIZE = 32
GRAD_ACCUM_STEPS = 2
LR_BACKBONE = 2e-5
LR_HEAD = 2e-4
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10
GRAD_CLIP_NORM = 1.0
EARLY_STOPPING_PATIENCE = 3

NUM_WORKERS = 2
PIN_MEMORY = True
PREFETCH_FACTOR = 2

# ===================== 8. SUY LUẬN & OCR =====================
CONF_THRESHOLD_UNCERTAIN = 0.48
RETRIEVAL_MIN_SCORE_UNCERTAIN = 0.18

OCR_BACKEND = "easyocr"
OCR_USE_GPU = True
RELEASE_OCR_AFTER_RUN = True
MAX_OCR_SIDE = 1600


def setup_dirs() -> None:
    for d in [
        LAW_DOCX_DIR, RAW_HF_DIR, PROCESSED_DIR,
        REPORTS_DIR, FIGURES_DIR,
        HF_CACHE_DIR, HF_HUB_CACHE_DIR, OCR_CACHE_DIR, CHECKPOINT_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)


def get_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if REQUIRE_CUDA:
        raise RuntimeError(
            "REQUIRE_CUDA=True nhưng PyTorch không nhận CUDA. "
            "Hãy kiểm tra driver NVIDIA và cài wheel pytorch-cuda."
        )
    return "cpu"


def resolve_amp_dtype(device: str):
    import torch
    if not USE_AMP or device != "cuda":
        return None
    if AMP_DTYPE == "fp16":
        return torch.float16
    if AMP_DTYPE in ("auto", "bf16"):
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return None


def configure_cuda_backend(device: str) -> None:
    import torch
    if device != "cuda":
        return
    if USE_TF32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = CUDNN_BENCHMARK
    if USE_SDPA and hasattr(torch.backends.cuda, "enable_flash_sdp"):
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def clear_memory(device: Optional[str] = None) -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available() and (device is None or device == "cuda"):
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except ImportError:
        pass


def get_hw_stats() -> Dict[str, float]:
    stats: Dict[str, float] = {
        "ram_total_gb": 0.0,
        "ram_used_gb": 0.0,
        "ram_avail_gb": 0.0,
        "vram_total_gb": 0.0,
        "vram_used_gb": 0.0,
        "vram_free_gb": 0.0,
        "vram_peak_alloc_gb": 0.0,
        "gpu_name": "CPU",
    }
    try:
        meminfo = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for ln in f:
                parts = ln.split(":")
                if len(parts) == 2:
                    meminfo[parts[0].strip()] = int(parts[1].strip().split()[0]) / (1024 * 1024)
        total = meminfo.get("MemTotal", 0.0)
        avail = meminfo.get("MemAvailable", 0.0)
        stats["ram_total_gb"] = round(total, 2)
        stats["ram_avail_gb"] = round(avail, 2)
        stats["ram_used_gb"] = round(max(total - avail, 0.0), 2)
    except Exception:
        pass

    try:
        import torch
        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info()
            stats["gpu_name"] = torch.cuda.get_device_name(0)
            stats["vram_total_gb"] = round(total_b / (1024 ** 3), 2)
            stats["vram_free_gb"] = round(free_b / (1024 ** 3), 2)
            stats["vram_used_gb"] = round((total_b - free_b) / (1024 ** 3), 2)
            stats["vram_peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    except Exception:
        pass
    return stats