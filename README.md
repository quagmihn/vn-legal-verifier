# VN Legal AI — Phân loại Nhận định & Tra cứu Pháp luật Việt Nam

Hệ thống Deep Learning tiếng Việt thực hiện **phân loại nhận định/tình huống pháp luật** thành 3 nhãn (`Vi phạm`, `Hợp pháp`, `Chưa đủ căn cứ`), **tra cứu câu hỏi** trả về danh sách Điều/Khoản/Điểm liên quan sát nhất từ tệp `.docx` gốc, hỗ trợ **chuẩn hóa văn phong đời thường sang thuật ngữ pháp luật bằng LLM cục bộ (Ollama)** và **nhánh truy vấn bằng hình ảnh (OCR tiếng Việt + phát hiện dấu X/gạch bỏ)**.

Dự án được tối ưu chuyên biệt cho **Arch Linux (Hyprland)** với **GPU NVIDIA RTX 3050 6GB VRAM** và **12GB RAM** sử dụng **PyTorch-CUDA**.

---

## Mục lục

1. [Kết quả thực nghiệm nổi bật](#1-kết-quả-thực-nghiệm-nổi-bật)
2. [Các cải tiến chính trong phiên bản hiện tại](#2-các-cải-tiến-chính-trong-phiên-bản-hiện-tại)
3. [Kiến trúc tổng thể & luồng dữ liệu](#3-kiến-trúc-tổng-thể--luồng-dữ-liệu)
4. [Cấu trúc thư mục](#4-cấu-trúc-thư-mục)
5. [Nguồn dữ liệu & thống kê](#5-nguồn-dữ-liệu--thống-kê)
6. [Chi tiết mô hình & kỹ thuật sử dụng](#6-chi-tiết-mô-hình--kỹ-thuật-sử-dụng)
7. [Tối ưu phần cứng (Arch Hyprland · RTX 3050 6GB · 12GB RAM)](#7-tối-ưu-phần-cứng-arch-hyprland--rtx-3050-6gb--12gb-ram)
8. [Cài đặt môi trường](#8-cài-đặt-môi-trường)
9. [Thứ tự thực thi các file](#9-thứ-tự-thực-thi-các-file)
10. [Bảng tham số chính trong `src/config.py`](#10-bảng-tham-số-chính-trong-srcconfigpy)
11. [Biểu đồ đánh giá](#11-biểu-đồ-đánh-giá)
12. [Xử lý sự cố thường gặp](#12-xử-lý-sự-cố-thường-gặp)

---

## 1. Kết quả thực nghiệm nổi bật

Đánh giá trên tập kiểm thử độc lập **`11.357` mẫu** (chia theo `group_id` từng điều luật để chống rò rỉ dữ liệu):

- **Phần cứng**: `NVIDIA GeForce RTX 3050 6GB Laptop GPU` | **AMP**: `torch.bfloat16` | **Peak VRAM (train)**: `2.39 GB`
- **Mô hình**: `vinai/phobert-base-v2` | **Fusion**: `gated` | **Loss**: `focal` (`gamma=1.5`, `label_smoothing=0.05`)
- **Best Epoch**: `5` (Early Stopping dừng ở epoch `8`, **Val Macro-F1**: `0.9984`)
- **Accuracy**: **`0.9945`** | **Macro ROC-AUC**: **`0.9996`** | **Tốc độ đánh giá**: **`275.2` mẫu/giây**

### Chỉ số phân loại theo từng nhãn (`reports/classification_report.txt`)

| Nhãn | Precision | Recall | F1-score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Vi phạm** | `0.9851` | `0.9943` | `0.9897` | `2.790` |
| **Hợp pháp** | `0.9975` | `0.9951` | `0.9963` | `6.936` |
| **Chưa đủ căn cứ** | `0.9982` | `0.9926` | `0.9954` | `1.631` |
| **Accuracy** | — | — | **`0.9945`** | **`11.357`** |
| **Macro Avg** | **`0.9936`** | **`0.9940`** | **`0.9938`** | **`11.357`** |
| **Weighted Avg** | **`0.9946`** | **`0.9945`** | **`0.9945`** | **`11.357`** |

### Ma trận nhầm lẫn trên tập Test (`11.357` mẫu)

| Nhãn thật \ Dự đoán | Vi phạm | Hợp pháp | Chưa đủ căn cứ | Tỷ lệ đúng |
| :--- | :---: | :---: | :---: | :---: |
| **Vi phạm** | **2.774** | 16 | 0 | `99.43%` |
| **Hợp pháp** | 31 | **6.902** | 3 | `99.51%` |
| **Chưa đủ căn cứ** | 11 | 1 | **1.619** | `99.26%` |

- Tổng số mẫu dự đoán đúng: **`11.295 / 11.357`** (chỉ sai `62` mẫu trên toàn bộ tập kiểm thử).
- Biểu đồ ROC (`One-vs-Rest`): cả 3 nhãn đều đạt `AUC = 1.000` (làm tròn 3 chữ số thập phân; **Macro ROC-AUC = `0.9996`**).
- So sánh truy xuất (`n = 120` truy vấn): **BM25** và **Hybrid (RRF)** đạt Recall@5 ~`0.77–0.80`, cao hơn rõ rệt so với chỉ dùng Dense (`FAISS` ~`0.62`).

---

## 2. Các cải tiến chính trong phiên bản hiện tại

| Cải tiến | File liên quan | Vấn đề giải quyết |
| :--- | :--- | :--- |
| **Query Rewriting & Decomposition bằng Ollama (`gemma4:e4b`)** | `src/query_rewriter.py`, `src/app.py` | Chuyển đổi văn phong đời thường (*"xe máy"*, *"vượt đèn đỏ"*, *"bằng lái"*) sang thuật ngữ pháp luật chuẩn và tự khôi phục chủ ngữ bị khuyết ở các vế sau. Tự động fallback về `split_clauses()` nếu Ollama chưa bật. |
| **Tăng tốc BM25 bằng `GPUBM25Index` (Sparse CSR trên CUDA)** | `src/retriever.py` | Rút ngắn thời gian tính đặc trưng BM25 cho ~50K mẫu từ >30 phút trên CPU xuống còn **~4 giây** (`2.465 it/s`), chỉ tốn ~20MB VRAM. |
| **Nâng cấp Dense Retriever lên `vietnamese-bi-encoder`** | `src/config.py`, `src/retriever.py` | Dùng `bkai-foundation-models/vietnamese-bi-encoder` thay cho PhoBERT thô khi tạo embedding truy xuất, cải thiện độ chính xác ngữ nghĩa tiếng Việt. |
| **Lọc căn cứ thông minh cho câu nhiều vế (`logic AND`)** | `src/app.py` | Khi câu có ít nhất 1 vế `VI_PHAM`, hệ thống kết luận cả câu `VI_PHAM` và **chỉ trích dẫn điều luật của vế vi phạm** (ẩn các vế đã đúng). |
| **Hiển thị trọn vẹn nội dung đúng Khoản/Điểm liên quan** | `src/app.py` | Hàm `get_full_provision_text()` ghép các chunk liền kề của đúng `(doc_file, article_num, clause_num, point_label)` và khử phần trùng lặp overlap — vừa đủ ý, vừa không bị tràn lan cả Điều. |
| **Sửa tương thích OpenCV cho OCR `HoughLinesP()`** | `src/ocr_module.py` | Dùng `np.asarray(lines).reshape(-1, 4)` tránh lỗi `IndexError` khi OpenCV mới trả về mảng 2D `(N, 4)` thay vì 3D `(N, 1, 4)`. |
| **Đồng bộ khóa đặc trưng `retriever` ↔ `app.py`** | `src/app.py`, `src/retriever.py` | Sử dụng thống nhất `bm25_norm`, `rrf_norm`, `claim_norm`, `evidence_norm` loại bỏ lỗi `KeyError` khi chạy suy luận. |

---

## 3. Kiến trúc tổng thể & luồng dữ liệu

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│                       NHÁNH BỔ SUNG: HÌNH ẢNH (ocr_module.py)                │
│  Ảnh tiếng Việt ─► Giới hạn <=1600px ─► CLAHE + Bilateral Filter             │
│                  ├─► HSV + Canny + HoughLinesP (phát hiện dấu X / gạch bỏ)   │
│                  └─► EasyOCR ["vi","en"] (hoặc Tesseract vie+eng) ─► Text    │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│       TẦNG 1: CHUẨN HÓA & TÁCH MỆNH ĐỀ (query_rewriter.py + text_norm.py)    │
│  Ollama (gemma4:e4b, JSON output, fallback split_clauses)                    │
│     ─► Khôi phục chủ ngữ bị khuyết + Đổi văn nói -> thuật ngữ luật           │
│     ─► Unicode NFC + Quy đổi tiền/số + Mở rộng viết tắt + Tách từ tiếng Việt │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│       TẦNG 2: TRUY XUẤT LAI — HYBRID RETRIEVAL (retriever.py)                │
│  Kho 22 tệp .docx (legal_docx.py) ─► 24.554 chunk Điều / Khoản / Điểm        │
│     ├─► BM25Okapi + GPUBM25Index (Sparse-CSR trên CUDA)    [alpha = 0.35]    │
│     └─► vietnamese-bi-encoder + FAISS IndexFlatIP / GPU    [1-alpha = 0.65]  │
│         ─► Reciprocal Rank Fusion (RRF_K = 60) ─► Top-K Điều/Khoản/Điểm      │
└───────────────────┬───────────────────────────────────────┬──────────────────┘
                    │ (Nếu là câu hỏi)                      │ (Nếu là nhận định)
                    ▼                                       ▼
      Ghép đầy đủ Khoản/Điểm                  Trích 10 đặc trưng lai thật
      liên quan nhất từ .docx                 cho từng mệnh đề độc lập
                                                            │
                                                            ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│       TẦNG 3: PHÂN LOẠI LAI — HybridLegalClassifier (model.py)               │
│  [claim_seg, evidence_seg] ─► PhoBERT-base-v2 (SDPA) ─► [CLS; MeanPool]      │
│                                  └─► Linear(1536→256) + LayerNorm + GELU     │
│  10 đặc trưng lai          ─► Linear(10→256) + LayerNorm + GELU              │
│                                  └─► Gated Fusion (sigmoid học cổng động)    │
│                                  └─► MLP Classifier (256→128→3, GELU)        │
│                                  └─► FocalLoss (gamma=1.5, smoothing=0.05)   │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        ▼
      Tổng hợp đa mệnh đề theo logic AND + Ngưỡng an toàn độ tin cậy
      ─► Nhãn cuối: VI_PHAM (0) | HOP_PHAP (1) | CHUA_DU_CAN_CU (2)
      ─► Chỉ trích dẫn trọn vẹn Khoản/Điểm của vế Vi phạm (nếu có)
```

### Ý nghĩa 3 nhãn phân loại

| ID | Nhãn mã nguồn | Nhãn tiếng Việt | Tiêu chí |
| :---: | :--- | :--- | :--- |
| `0` | `VI_PHAM` | Vi phạm | Trái điều luật, đảo phủ định (`được phép` ↔ `không được phép`/`nghiêm cấm`), sai con số/thời hạn/mức phạt, hoặc câu ghép có ít nhất 1 mệnh đề sai (logic **`AND`**). |
| `1` | `HOP_PHAP` | Hợp pháp | Đúng nội dung quy định, khớp điều kiện phủ định/quyền hạn và khớp con số sau quy đổi. |
| `2` | `CHUA_DU_CAN_CU` | Chưa đủ căn cứ | Câu mơ hồ thiếu chủ thể/số liệu bắt buộc, bằng chứng không khớp, điểm truy xuất `< 0.18` hoặc xác suất dự đoán `< 0.48`. |

---

## 4. Cấu trúc thư mục

```text
~/Projects/vn_legal/
├── .gitignore                       # Bỏ qua .venv, models, data/raw, data/processed, reports
├── requirements.txt                 # Danh sách thư viện Python (trừ PyTorch CUDA)
├── README.md                        # Tài liệu dự án (tệp này)
├── data/
│   ├── Luat/                        # 22 tệp .docx văn bản pháp luật Việt Nam (nguồn gốc)
│   ├── raw/                         # [Sinh khi chạy] Cache streaming 6 bộ dataset Hugging Face
│   └── processed/                   # [Sinh khi chạy] Dữ liệu sạch & chỉ mục sau preprocess.py
│       ├── law_chunks.jsonl         # 24.554 chunk Điều / Khoản / Điểm có tiêu đề văn bản
│       ├── bm25_index.pkl           # Chỉ mục BM25Okapi
│       ├── faiss.index              # Chỉ mục FAISS IndexFlatIP
│       ├── corpus_embeddings.npy    # Ma trận embedding Bi-Encoder đã chuẩn hóa L2
│       ├── retriever_meta.json      # Metadata mô hình embedding đã dùng
│       ├── train.jsonl              # 31.619 mẫu huấn luyện (chia theo group_id)
│       ├── val.jsonl                # 7.507 mẫu xác thực
│       ├── test.jsonl               # 11.357 mẫu kiểm thử độc lập
│       ├── stats_before.json        # Thống kê trước tăng cường dữ liệu
│       └── stats_after.json         # Thống kê sau tăng cường dữ liệu
├── models/                          # [Sinh khi chạy] Trọng số & cache
│   ├── hf_cache/                    # Trọng số tải từ Hugging Face (HF_HOME)
│   ├── ocr/                         # Trọng số EasyOCR tiếng Việt/Anh
│   └── checkpoints/                 # Sản phẩm sau train.py
│       ├── best_model.pt            # Trọng số tốt nhất tại epoch 5 (val_f1=0.9984)
│       ├── best_config.json         # Metadata kiến trúc, fusion, loss, alpha, rrf_k
│       └── history.json             # Lịch sử train/val loss, accuracy, macro-F1 theo epoch
├── reports/                         # [Sinh khi chạy] Báo cáo & biểu đồ sau evaluate.py
│   ├── dataset_download_log.json    # Trạng thái tải từng bộ dataset Hugging Face
│   ├── classification_report.txt    # Precision / Recall / F1 theo từng nhãn
│   ├── predictions_test.csv         # Chi tiết dự đoán và xác suất 3 nhãn trên tập test
│   ├── eval_metrics.json            # Chỉ số tổng hợp, slice metrics, retrieval ablation
│   ├── summary_report.md            # Báo cáo tóm tắt Markdown
│   └── figures/                     # 7 biểu đồ PNG độ phân giải 300 DPI
│       ├── 01_dataset_before_after.png
│       ├── 02_learning_curves.png
│       ├── 03_confusion_matrix.png
│       ├── 04_per_class_metrics.png
│       ├── 05_roc_curves.png
│       ├── 06_embedding_before_after.png
│       └── 07_retrieval_ablation.png
└── src/
    ├── config.py                    # Cấu hình trung tâm, env CUDA/RAM, seed, đo VRAM/RAM
    ├── text_norm.py                 # Chuẩn hóa Unicode, tiền tệ/số, viết tắt, tách từ
    ├── legal_docx.py                # Bóc tách văn bản & bảng biểu .docx theo Chương/Điều/Khoản/Điểm
    ├── model.py                     # HybridLegalClassifier (GELU, Gated/Concat) & FocalLoss/CE
    ├── retriever.py                 # HybridRetriever (GPUBM25Index CSR + Bi-Encoder/FAISS + RRF)
    ├── query_rewriter.py            # Chuẩn hóa văn phong đời thường -> văn luật qua Ollama
    ├── ocr_module.py                # Nhánh ảnh: CLAHE, phát hiện dấu X/gạch bỏ, EasyOCR/Tesseract
    ├── preprocess.py                # Bước 1: tải HF, khử trùng, index, sinh mẫu khó, chia tập
    ├── train.py                     # Bước 2: huấn luyện AMP bf16/fp16, Fused AdamW, Early Stopping
    ├── evaluate.py                  # Bước 3: đánh giá tuần tự tiết kiệm VRAM & vẽ 7 biểu đồ
    └── app.py                       # Bước 4: giao diện Streamlit kiểm thử trực tuyến
```

---

## 5. Nguồn dữ liệu & thống kê

### 5.1. Kho văn bản pháp luật cục bộ (`data/Luat/*.docx`)
- **22 tệp `.docx`** được `legal_docx.py` đọc cả đoạn văn (`paragraphs`) lẫn bảng biểu (`tables`), tự suy ra số hiệu và tiêu đề (hỗ trợ cả dạng gạch dưới như `168_2024_ND-CP_m_619502.docx`, `91_2015_QH13_296215.docx`).
- Phân tách được **`24.554` chunk Điều/Khoản/Điểm** (`CHUNK_MAX_WORDS = 140`, `CHUNK_OVERLAP_WORDS = 25`).

### 5.2. Các bộ dataset Hugging Face (`src/config.py`)

| Bộ dữ liệu | Số dòng thu thập | Trạng thái |
| :--- | :---: | :--- |
| `th1nhng0/vietnamese-legal-documents` | `485` | `ok_raw_fallback` |
| `undertheseanlp/UTS_VLC` | `942` | `ok` |
| `GreenNode/zalo-ai-legal-text-retrieval-vn` | `9.999` | `ok_raw_fallback` |
| `YuITC/Vietnamese-Legal-Documents` | `9.961` | `ok` |
| `thangvip/vietnamese-legal-qa` | `9.715` | `ok` |
| `nguyenlab/ALQAC` | `507` | `ok` |
| **Tổng HF thô** | **`31.609`** | **Khử trùng → `30.827` mẫu** (700 trùng chính xác, 82 trùng gần) |

### 5.3. Quy mô sau tiền xử lý & tăng cường mẫu khó

- **Mẫu gốc (`base_items`)**: `26.190`
- **Tổng sau sinh mẫu khó**: **`50.483`** mẫu (`Train`: **`31.619`**, `Val`: **`7.507`**, `Test`: **`11.357`**)
- **Phân bố 3 nhãn**:
  - `Hợp pháp`: **`30.977`**
  - `Vi phạm`: **`11.716`**
  - `Chưa đủ căn cứ`: **`7.790`**

---

## 6. Chi tiết mô hình & kỹ thuật sử dụng

- **Tiền xử lý & tạo mẫu khó (`text_norm.py`, `preprocess.py`)**:
  - Quy đổi tiền tệ/số (`1 triệu`, `1tr5`, `100k`, `200.000đ` → `<số nguyên> VND`), mở rộng viết tắt pháp lý (`NĐ-CP`, `UBND`, `GPLX`, `BLHS`...), tách từ tiếng Việt (`underthesea` → fallback `pyvi`).
  - Khử trùng lặp 2 tầng: `SHA-256` + `Jaccard 3-gram shingle` (`0.85`).
  - Chia tập `train/val/test` (**70% / 15% / 15%**) theo **`group_id`** (`doc_id__D<số điều>`) trước khi sinh mẫu khó (`numeric_shorthand`, `negation`, `numeric`, `multi_clause` logic `AND`, `unanswerable`).
- **Truy xuất lai (`retriever.py`)**:
  - **BM25 (`BM25Okapi`)**: `k1 = 1.5`, `b = 0.75`, chuẩn hóa `tanh(raw / 40.0)`, tính song song bằng `GPUBM25Index` (`torch.sparse_csr_tensor` trên CUDA).
  - **Dense Retrieval (`bkai-foundation-models/vietnamese-bi-encoder`)**: lưu `faiss.index` (`IndexFlatIP`) và nhân ma trận cosine trực tiếp trên GPU Tensor Core.
  - **Hybrid Fusion**: `RRF_K = 60`, `HYBRID_ALPHA = 0.35` (`0.35 * bm25_norm + 0.65 * faiss_sim`).
  - **10 đặc trưng lai**: `bm25_norm`, `bm25_gap`, `faiss_sim`, `faiss_gap`, `rrf_norm`, `hybrid_score`, `numeric_match_ratio`, `numeric_mismatch`, `neg_xor`, `lex_f1`.
- **Mô hình phân loại (`model.py`)**:
  - Backbone `vinai/phobert-base-v2` (`MAX_SEQ_LEN = 256`, `attn_implementation="sdpa"`), Pooling `[CLS; MeanPool]` (`1536` chiều).
  - Gated Fusion (`HIDDEN_DIM = 256`, `GELU`, `Dropout = 0.25`) kết hợp nhánh văn bản và nhánh 10 đặc trưng lai.
  - `FocalLoss` (`gamma = 1.5`, `label_smoothing = 0.05`) tính ở **`FP32`** để ổn định số học dưới AMP `bfloat16`.
- **Nhánh hình ảnh OCR (`ocr_module.py`)**:
  - Giới hạn cạnh ảnh `MAX_OCR_SIDE = 1600`, `CLAHE` + `bilateralFilter`, phát hiện dấu X / gạch bỏ bằng `HSV + Canny + HoughLinesP` (dùng `.reshape(-1, 4)`).
  - Engine chính `EasyOCR` (`["vi", "en"]`, CUDA), dự phòng `Tesseract` (`vie+eng`), tự xả VRAM sau khi chạy.

---

## 7. Tối ưu phần cứng (Arch Hyprland · RTX 3050 6GB · 12GB RAM)

| Hạng mục | Cấu hình áp dụng | Lợi ích thực tế |
| :--- | :--- | :--- |
| **GPU Sparse BM25** | `GPUBM25Index` (`torch.sparse_csr_tensor`) + `ThreadPoolExecutor(4)` | Tăng tốc tính đặc trưng BM25 gấp hàng trăm lần (~`2.465 it/s`). |
| **Tensor Cores & Attention** | `TF32` + `cuDNN benchmark` + PyTorch 2.x `SDPA` | Tăng tốc nhân ma trận & self-attention trên Ampere. |
| **Mixed Precision** | `AMP_DTYPE = "auto"` → **`torch.bfloat16`** | Không tràn số, giảm ~40–50% VRAM, đỉnh VRAM train chỉ `2.39 GB`. |
| **Optimizer** | `AdamW(fused=True)` | Gộp cập nhật tham số trong 1 CUDA kernel. |
| **An toàn VRAM 6GB** | `GRADIENT_CHECKPOINTING = True`, `EMBED_BATCH_SIZE = 32` | Chạy ổn định trên RTX 3050 6GB mà không bị OOM. |
| **Đánh giá không OOM** | Nạp tuần tự `raw_model` → xả → `trained_model` → xả → `retriever` | Đạt `275.2 mẫu/s` với mức VRAM thấp. |
| **Bảo vệ 12GB RAM** | `HF_STREAMING = True`, `OMP_NUM_THREADS = 4`, `NUM_WORKERS = 2`, `gc.collect()` | Tránh bị `systemd-oomd` kill trên Arch Linux. |
| **An toàn VRAM OCR & LLM** | `RELEASE_OCR_AFTER_RUN = True`, Ollama `keep_alive: "30s"` | Tránh tranh chấp VRAM giữa EasyOCR, Ollama và PhoBERT. |

---

## 8. Cài đặt môi trường

### 8.1. Tạo môi trường ảo & cài thư viện Python

```bash
cd ~/Projects/vn_legal
python -m venv .venv
source .venv/bin/activate

# Cài PyTorch-CUDA khớp driver (ví dụ CUDA 12.6)
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
uv pip install -r requirements.txt
```

*(Nếu chưa cài `uv`, thay `uv pip install` bằng `pip install`.)*

### 8.2. (Tùy chọn) Cài Tesseract fallback & Ollama cho Query Rewriting

```bash
# Tesseract tiếng Việt làm OCR dự phòng trên Arch Linux
sudo pacman -S tesseract tesseract-data-vie

# Kéo mô hình LLM cục bộ cho query_rewriter.py (tự fallback nếu không chạy)
ollama pull gemma4:e4b
```

### 8.3. Kiểm tra GPU

```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, '| bf16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"
```

---

## 9. Thứ tự thực thi các file

Đảm bảo đứng tại `~/Projects/vn_legal` và đã kích hoạt `source .venv/bin/activate`.

### Chạy trọn bộ pipeline

```bash
python src/preprocess.py && python src/train.py && python src/evaluate.py && streamlit run src/app.py
```

### Ý nghĩa từng bước

| Thứ tự | Lệnh thực thi | Chức năng & đầu ra chính |
| :---: | :--- | :--- |
| **1** | `python src/preprocess.py` | Tải 6 bộ HF streaming, khử trùng 2 tầng, bóc tách 22 `.docx`, xây chỉ mục BM25/FAISS, sinh mẫu khó, chia tập theo `group_id` và tính 10 đặc trưng lai bằng GPU. Xuất `data/processed/*` và `reports/dataset_download_log.json`. |
| **2** | `python src/train.py` | Huấn luyện `HybridLegalClassifier` với AMP `bfloat16`, Dynamic Padding, Fused AdamW, Early Stopping theo Val Macro-F1. Xuất `models/checkpoints/{best_model.pt, best_config.json, history.json}`. |
| **3** | `python src/evaluate.py` | Đánh giá tuần tự trên `11.357` mẫu test, tính Accuracy/F1/ROC-AUC, retrieval ablation và vẽ 7 biểu đồ 300 DPI. Xuất `reports/*` và `reports/figures/*.png`. |
| **4** | `streamlit run src/app.py` | Khởi chạy giao diện web tại `http://localhost:8501` gồm 3 tab: **Kiểm thử văn bản**, **Truy vấn bằng hình ảnh (OCR)** và **Báo cáo & Biểu đồ**. |

*(Các file `config.py`, `text_norm.py`, `legal_docx.py`, `model.py`, `retriever.py`, `query_rewriter.py`, `ocr_module.py` là module thư viện được import tự động.)*

---

## 10. Bảng tham số chính trong `src/config.py`

| Nhóm | Biến | Giá trị hiện tại | Ghi chú |
| :--- | :--- | :--- | :--- |
| **Backbone** | `PHOBERT_MODEL_NAME` | `"vinai/phobert-base-v2"` | Encoder phân loại (`MAX_SEQ_LEN = 256`) |
| **Retriever** | `EMBEDDING_MODEL_NAME` | `"bkai-foundation-models/vietnamese-bi-encoder"` | Bi-Encoder tiếng Việt |
| **Chunking** | `CHUNK_MAX_WORDS` / `OVERLAP` | `140` / `25` | 22 `.docx` → `24.554` chunks |
| **HF Streaming** | `HF_STREAMING` / `MAX_HF_RECORDS_PER_DATASET` | `True` / `10000` | `MAX_HF_BASE_ITEMS = 2500` |
| **Hybrid** | `BM25_K1` / `BM25_B` / `BM25_NORM_SCALE` | `1.5` / `0.75` / `40.0` | Chuẩn hóa BM25 bằng `tanh` |
| **Fusion** | `RRF_K` / `HYBRID_ALPHA` | `60` / `0.35` | `0.35` BM25 · `0.65` Dense |
| **Batch Embed** | `EMBED_BATCH_SIZE` | `32` | Tối ưu cho RTX 3050 6GB |
| **Kiến trúc** | `FUSION_TYPE` / `HIDDEN_DIM` / `DROPOUT` | `"gated"` / `256` / `0.25` | Hoặc `"concat"` |
| **Loss** | `LOSS_TYPE` / `FOCAL_GAMMA` / `LABEL_SMOOTHING` | `"focal"` / `1.5` / `0.05` | Hoặc `"ce"` |
| **Training** | `EPOCHS` / `BATCH_SIZE` / `GRAD_ACCUM_STEPS` | `12` / `16` / `2` | Effective batch = `32`, `EVAL_BATCH_SIZE = 32` |
| **Optimizer** | `LR_BACKBONE` / `LR_HEAD` / `WEIGHT_DECAY` | `2e-5` / `2e-4` / `0.01` | Warmup `0.10`, clip `1.0`, patience `3` |
| **Ngưỡng** | `CONF_THRESHOLD_UNCERTAIN` / `RETRIEVAL_MIN_SCORE_UNCERTAIN` | `0.48` / `0.18` | Tự gắn `CHUA_DU_CAN_CU` khi thiếu căn cứ |
| **OCR** | `OCR_BACKEND` / `MAX_OCR_SIDE` / `RELEASE_OCR_AFTER_RUN` | `"easyocr"` / `1600` / `True` | Hoặc `"tesseract"` |

---

## 11. Biểu đồ đánh giá

| Tệp biểu đồ (`reports/figures/`) | Nội dung trực quan hóa |
| :--- | :--- |
| `01_dataset_before_after.png` | Quy mô trước/sau xử lý (`31.609` → `30.827` HF, `24.554` chunks, `50.483` mẫu sau tăng cường), phân bố 3 nhãn, loại mẫu khó, độ dài câu. |
| `02_learning_curves.png` | Train/Val Loss, Accuracy và Val Macro-F1 qua 8 epoch (mốc `Best epoch = 5`, dừng sớm ở epoch 8). |
| `03_confusion_matrix.png` | Ma trận nhầm lẫn số lượng và tỷ lệ trên `11.357` mẫu test (`99.43%` / `99.51%` / `99.26%`). |
| `04_per_class_metrics.png` | Precision/Recall/F1 theo từng nhãn và Accuracy/Macro-F1 theo từng loại mẫu khó. |
| `05_roc_curves.png` | Đường cong ROC (One-vs-Rest), cả 3 nhãn đạt `AUC = 1.000` (Macro ROC-AUC = `0.9996`). |
| `06_embedding_before_after.png` | Chiếu 2D (PCA + t-SNE) không gian vector trước huấn luyện vs sau huấn luyện (3 cụm nhãn tách biệt rõ ràng). |
| `07_retrieval_ablation.png` | So sánh Recall@1, Recall@5 và MRR@5 giữa BM25, FAISS và Hybrid (RRF) trên `n = 120` truy vấn. |

---

## 12. Xử lý sự cố thường gặp

- **Cảnh báo `Fontconfig warning` hoặc `UserWarning: Sparse CSR tensor...`**: Là cảnh báo hệ thống trên Arch Linux và thông báo tính năng beta của PyTorch, không ảnh hưởng kết quả.
- **Lỗi `IndexError` ở `cv2.HoughLinesP()` trong `ocr_module.py`**: Do OpenCV mới trả về mảng `(N, 4)`; luôn dùng `np.asarray(lines).reshape(-1, 4)` trước khi duyệt.
- **Lỗi `KeyError: 'bm25_raw'` hoặc `'rrf_score'` ở `app.py`**: Dùng đúng key mới từ `retriever.py` là `bm25_norm`, `rrf_norm`, `claim_norm`, `evidence_norm`.
- **Nén mã nguồn siêu nhẹ (bỏ `.venv`, cache, trọng số, dữ liệu sinh ra)**:
  ```bash
  cd ~/Projects && zip -r vn_legal_src.zip vn_legal -x \
    "vn_legal/.venv/*" "*/__pycache__/*" "*.pyc" "vn_legal/.git/*" \
    "vn_legal/models/*" "vn_legal/data/raw/*" "vn_legal/data/processed/*" "vn_legal/reports/*"
  ```
- **Lưu ý bảo mật khi đẩy GitHub**: Đảm bảo `.gitignore` đã chặn `models/` (trong đó có `models/hf_cache/token`).