# ⚖️ vn-legal-verifier — Hệ thống Kiểm chứng Tính Pháp lý Đa phương thức cho Pháp luật Việt Nam

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B%20(CUDA%2012.6)-ee4c2c.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/HuggingFace-PhoBERT%20%2B%20E5-yellow.svg)](https://huggingface.co/)
[![FAISS](https://img.shields.io/badge/Retrieval-FAISS%20%2B%20BM25%20(RRF)-00add8.svg)](https://github.com/facebookresearch/faiss)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-ff4b4b.svg)](https://streamlit.io/)

Hệ thống **Kiểm chứng Tính Pháp lý Đa phương thức (Multimodal Legal Fact-Checking / NLI)** cho Pháp luật Việt Nam. Dự án kết hợp **Truy xuất thông tin lai (Hybrid Dense + Lexical RRF)**, **Suy luận ngôn ngữ tự nhiên (Dual-Transformer)** và **Nhận diện chữ tiếng Việt chuyên sâu (Vietnamese OCR + Visual Cues)** để đối chiếu các nhận định dạng văn bản, bài báo hoặc ảnh infographic trên mạng xã hội với kho văn bản quy phạm pháp luật Việt Nam.

---

## 🎯 Bài toán & Nhãn phân loại

Hệ thống giải quyết bài toán kiểm chứng pháp lý 3 lớp kèm trích dẫn điều khoản luật gốc:
* **Lớp 0 — Vi phạm / Sai quy định (`Refuted`):** Nhận định mâu thuẫn với quy định pháp luật (sai mức phạt, sai độ tuổi/thời hạn, đảo ngược quyền hoặc nghĩa vụ).
* **Lớp 1 — Hợp pháp / Đúng quy định (`Supported`):** Nhận định chính xác, được hậu thuẫn trực tiếp bởi điều khoản luật hiện hành.
* **Lớp 2 — Không đủ căn cứ (`Not Enough Information`):** Điều khoản truy xuất được không liên quan hoặc thiếu dữ kiện để kết luận.

---

## 🏗️ Kiến trúc Hệ thống

```text
                        ┌──────────────────────────────────────────────┐
                        │        ĐẦU VÀO ĐA PHƯƠNG THỨC (USER)         │
                        │  • Văn bản / Bài báo   • Ảnh / Infographic   │
                        └───────────────┬──────────────┬───────────────┘
                                        │              │
                                        │     ┌────────▼────────────────────────┐
                                        │     │  VietnameseOCREngine + CV Cues  │
                                        │     │  • VietOCR / 3-Pass EasyOCR     │
                                        │     │  • Tách cột & Phục hồi dấu NFC  │
                                        │     │  • Dò dấu X đỏ / Biển cấm       │
                                        │     └────────┬──────────────┬─────────┘
                                        ▼              ▼              │
                        ┌───────────────────────────────┐             │
                        │   HYBRID LEGAL RETRIEVER      │             │
                        │  • Pretrained E5 + FAISS IP   │             │
                        │  • Segmented BM25 (pyvi) +    │             │
                        │    Chuẩn hóa số tiền (triệu)  │             │
                        │  • Hybrid RRF (α=0.25, k=20)  │             │
                        └───────────────┬───────────────┘             │
                                        │ Top-K Điều/Khoản luật       │
                                        ▼                             ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                  GATED MULTIMODAL FUSION CLASSIFIER (NLI)                       │
│  [Multilingual-E5 Bi-Encoder] ⊕ [PhoBERT-base-v2 Cross-Encoder] ⊕ [ResNet18]  │
│        ──► Sigmoid Fusion Gate ──► Label Smoothing CE / Focal Loss (3 Classes)  │
└───────────────────────────────────────┬─────────────────────────────────────────┘
                                        ▼
        Kết luận (Vi phạm / Hợp pháp / Không đủ căn cứ) + Trích dẫn Điều/Khoản
```

---

## 📚 Bộ dữ liệu & Phân tích Khám phá (EDA)

Kho tri thức pháp lý gồm **30.000 Điều/Khoản luật** được tổng hợp, làm sạch và ưu tiên từ 5 bộ dữ liệu mở trên HuggingFace:
* `th1nhng0/vietnamese-legal-documents`: **14.753** điều/văn bản
* `thangvip/vietnamese-legal-qa`: **7.276** điều/văn bản
* `GreenNode/zalo-ai-legal-text-retrieval-vn`: **4.896** điều/văn bản
* `YuITC/Vietnamese-Legal-Documents`: **2.268** điều/văn bản
* `undertheseanlp/UTS_VLC`: **807** điều/văn bản

Từ kho tri thức này, pipeline `src/preprocess_eda.py` sinh **24.000 mẫu NLI** cân bằng tuyệt đối 3 lớp (**8.000 mẫu/lớp**, chia phân tầng `80% Train / 10% Val / 10% Test` tương ứng `19.200 / 2.400 / 2.400` mẫu) gồm 4 nhóm tình huống: `original_match` (8.000 mẫu), `hard_negative_retrieval` (8.000 mẫu), `number_mutation` (~6.860 mẫu) và `negation_flip` (~1.140 mẫu).

| Phân bố Nguồn Kho tri thức (30.000 điều) | Phân bố Lớp NLI & Kỹ thuật Tạo mẫu (24.000 mẫu) |
| :---: | :---: |
| ![KB Sources](reports/figures/01_eda_kb_sources.png) | ![NLI Distribution](reports/figures/02_eda_nli_distribution.png) |

| Phân phối Độ dài Claim & Điều khoản Luật |
| :---: |
| ![Length Distributions](reports/figures/03_eda_length_distributions.png) |

---

## 📊 Kết quả Thực nghiệm & Đánh giá Mô hình Chính

Hệ thống được huấn luyện và đánh giá trên **NVIDIA RTX 3050 (6GB VRAM, CUDA 12.6)** với cấu hình mặc định trong `src/train.py`: **Dual-Transformer (`E5-Small` + `PhoBERT-base-v2`) + `ResNet18`**, hàm kích hoạt **`GELU`**, hàm mất mát **`CrossEntropy + Label Smoothing (0.08)`**, `FREEZE_LAYERS = 9`, huấn luyện **8 epochs** (`Best Val Macro-F1 = 0.9716`, `Best Val Accuracy = 0.9717` tại epoch 7).

### 1. Hiệu năng Phân loại Kiểm chứng trên Tập Test (2.400 mẫu)
* **Test Accuracy:** **`96.63%`** (`0.96625` — hiển thị `96.62%` trên biểu đồ chuẩn hóa)
* **Test Macro-F1:** **`0.9662`** (`0.96617`)

| Lớp kiểm chứng | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Vi phạm / Sai quy định (Lớp 0)** | 0.9637 | 0.9625 | 0.9631 | 800 |
| **Hợp pháp / Đúng quy định (Lớp 1)** | 0.9582 | 0.9450 | 0.9515 | 800 |
| **Không đủ căn cứ (Lớp 2)** | 0.9766 | 0.9912 | 0.9839 | 800 |
| **Macro Average** | **0.9662** | **0.9662** | **0.9662** | **2.400** |
| **Weighted Average** | **0.9662** | **0.9663** | **0.9662** | **2.400** |

* **Độ chính xác theo từng dạng tình huống pháp lý (`eval_accuracy_by_mutation.png`):**
  * `hard_negative_retrieval` (`n=800`): **`99.1%`**
  * `negation_flip` (`n=126`): **`96.8%`**
  * `number_mutation` (`n=674`): **`96.1%`**
  * `original_match` (`n=800`): **`94.5%`**
* **ROC-AUC từng lớp (`eval_roc_curves.png`):** Lớp 0 = **`0.996`**, Lớp 1 = **`0.997`**, Lớp 2 = **`0.999`**.

### 2. Hiệu năng Truy xuất Điều/Khoản luật (Retrieval Evaluation trên 300 truy vấn)

| Phương pháp truy xuất | Recall@1 | Recall@3 | Recall@5 | MRR@5 |
| :--- | :---: | :---: | :---: | :---: |
| **BM25 Lexical Only** *($`\alpha_{\text{dense}} = 0.0`$, Segmented + Chuẩn hóa tiền tệ)* | **0.9100** | **0.9567** | **0.9733** | **0.9359** |
| **FAISS Dense Only** *($`\alpha_{\text{dense}} = 1.0`$, Pretrained Multilingual-E5-Small)* | 0.7300 | 0.7933 | 0.8133 | 0.7636 |
| **Hybrid RRF (FAISS + BM25, $`\alpha_{\text{dense}} = 0.25, k = 20`$)** | **0.8567** | **0.9433** | **0.9667** | **0.9026** |

> **Nhận xét kỹ thuật:** Khi tinh chỉnh trọng số từ cấu hình cũ ($`\alpha = 0.50`$: Recall@5 `0.8900`, MRR@5 `0.8466`) sang **$`\alpha_{\text{dense}} = 0.25, \text{rrf\_k} = 20`$** kết hợp công thức lai chuẩn hóa (`0.65 * rrf_norm + 0.35 * raw_weighted`), hiệu năng **Hybrid RRF tăng +7.67% Recall@5 (`0.9667`)** và **+0.0560 MRR@5 (`0.9026`)**, tiệm cận sát BM25 ở khả năng bắt chính xác số tiền/điều luật mà vẫn giữ nhánh ngữ nghĩa FAISS cho truy vấn đời thường hoặc văn bản OCR.

### 3. Biểu đồ Trực quan hóa Kết quả Mô hình Chính

| Quá trình Huấn luyện (8 Epochs) | Ma trận Nhầm lẫn (Test Set) |
| :---: | :---: |
| ![Training Curves](reports/figures/training_curves.png) | ![Confusion Matrix](reports/figures/eval_confusion_matrix.png) |

| Đường cong ROC-AUC theo Lớp | Độ chính xác theo Tình huống Đột biến |
| :---: | :---: |
| ![ROC Curves](reports/figures/eval_roc_curves.png) | ![Accuracy by Mutation](reports/figures/eval_accuracy_by_mutation.png) |

| So sánh Hiệu năng Truy xuất (BM25 vs FAISS vs Hybrid RRF) |
| :---: |
| ![Retrieval Comparison](reports/figures/eval_retrieval_comparison.png) |

---

## 🧪 Benchmark Thực nghiệm & Các Cải tiến

Dự án thực hiện hai chuỗi thực nghiệm đối chứng độc lập (`src/benchmark_activations.py` và `src/benchmark_enhancements.py`) để đánh giá ảnh hưởng của hàm kích hoạt, hàm mất mát, trọng số lớp, kiến trúc head và kỹ thuật tối ưu hóa.

### 1. So sánh Hàm Kích hoạt (`ReLU`, `GELU`, `Mish`, `SiLU`)

Thử nghiệm trên cùng cấu hình cơ sở (`Focal Loss`, $`\gamma = 2.0`$, `Freeze = 9`, `EarlyStopping`):

| Hàm kích hoạt | Best Val F1 | Final Val Acc | Test Accuracy | Test Macro-F1 | Epochs chạy | Thời gian (giây) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`RELU`** | 0.9712 | 0.9708 | **0.9667** | **0.9666** | 8 | 2442.99 |
| **`MISH`** | 0.9725 | **0.9721** | 0.9663 | 0.9661 | 8 | 2446.13 |
| **`SILU`** | **0.9729** | 0.9700 | 0.9629 | 0.9629 | 6 | 1836.95 |
| **`GELU`** | 0.9708 | 0.9683 | 0.9608 | 0.9607 | 6 | **1833.21** |

* **Phân tích:** Dưới chế độ `Focal Loss` ($`\gamma = 2.0`$), **`ReLU`** đạt kết quả tổng quát hóa trên Test cao nhất (`96.67%`), theo sát bởi **`Mish`** (`96.63%`, Val Acc cao nhất `97.21%`). **`SiLU`** đạt `Best Val F1` cao nhất (`0.9729`) và hội tụ nhanh hơn (dừng sớm ở epoch 6). **`GELU`** khi đi cùng `Focal Loss` ($`\gamma = 2.0`$) dừng sớm ở epoch 6 (`96.08%`), nhưng khi chuyển sang `Label Smoothing (0.08)` ở bảng cải tiến bên dưới lại đạt `96.67%`.

| So sánh Thực nghiệm Hàm Kích hoạt | Đường cong Giá trị & Đạo hàm Hàm Kích hoạt |
| :---: | :---: |
| ![Benchmark Activations](reports/figures/benchmark_activation_comparison.png) | ![Activation Curves](reports/figures/04_activation_comparison.png) |

### 2. Benchmark 8 Cải tiến Kiến trúc, Hàm Loss & Luồng Huấn luyện

| Thử nghiệm | Mô tả cấu hình | Best Val F1 | Test Accuracy | Test Macro-F1 | Epochs | Thời gian (giây) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `01_baseline` | Baseline (`GELU`, `Focal` $`\gamma=2.0`$, `Freeze=9`) | 0.9724 | 0.9658 | 0.9658 | 8 | 2311.88 |
| `02_swiglu_head` | Classifier **SwiGLU** (Gated MLP) | 0.9746 | 0.9658 | 0.9658 | 8 | 2311.34 |
| **`03_gamma1.5_weighted`** | **`Focal` $`\gamma=1.5`$ + `class_weights [1.25, 1.0, 0.85]`** | 0.9704 | **0.9679** 🏆 | **0.9679** 🏆 | 8 | **2309.84** |
| `04_poly_ce` | `Poly1CrossEntropyLoss` ($`\epsilon=1.0`$) | 0.9687 | 0.9587 | 0.9586 | 5 | 1442.74 |
| **`05_label_smoothing`** | **`CrossEntropy` + `Label Smoothing (0.08)`** *(Mặc định)* | 0.9738 | **0.9667** | **0.9667** | 8 | 2321.11 |
| `06_llrd_freeze6` | `Freeze=6` + `LLRD (0.90)` + `Grad Checkpointing` | 0.9733 | 0.9663 | 0.9662 | 8 | 4983.87 |
| `07_rdrop_mod_dropout` | `R-Drop` ($`\beta=0.7`$) + `Modality Dropout (0.5)` + `Noisy Cues` | 0.9733 | 0.9646 | 0.9645 | 8 | 4112.05 |
| `08_cross_modal_attn` | `Cross-Modal Attention Fusion` (Spatial ResNet18 + Text Q) | **0.9750** 🏆 | 0.9646 | 0.9645 | 8 | 2310.02 |

* **Phân tích các cải tiến nổi bật:**
  * **🏆 `03_gamma1.5_weighted` đạt Test Accuracy & Macro-F1 cao nhất (`96.79%` / `0.9679`):** Việc giảm $`\gamma`$ từ `2.0` xuống `1.5` giúp giảm phạt quá gắt lên mẫu biên nhiễu, đồng thời nhân trọng số `[1.25, 1.0, 0.85]` ưu tiên phát hiện lớp **Vi phạm (0)**. Kết quả chi tiết cho thấy độ chính xác lớp **Vi phạm (0)** đạt **`97.50%`**, nhóm `number_mutation` tăng lên **`97.5%`** và `negation_flip` đạt **`97.6%`** trong khi thời gian train vẫn tương đương baseline (~38.5 phút).
  * **🥈 `05_label_smoothing` (`96.67%` / `0.9667`):** Là cấu hình cân bằng và ổn định nhất không cần chỉnh trọng số lớp thủ công (lớp Hợp pháp đạt `94.88%`, Vi phạm `96.50%`, Không đủ căn cứ `98.62%`), nên được chọn làm cấu hình mặc định của `src/train.py`.
  * **Kiến trúc & Tối ưu hóa (`08_cross_modal_attn`, `02_swiglu_head`, `06_llrd_freeze6`):** `Cross-Modal Attention` đạt đỉnh Validation F1 (`0.9750`) và `SwiGLU` đạt `0.9746`, nhưng trên tập Test văn bản thuần chưa có dữ liệu ảnh thực nên lợi thế không gian chưa phát huy hết (`96.46%–96.58%`). `LLRD + Freeze=6` tốn gấp **2.15x** thời gian (`4983.87s` ~ 83 phút) do bật Gradient Checkpointing cho hiệu năng tương đương (`96.63%`).

| So sánh 8 Thử nghiệm Cải tiến | Ma trận Nhầm lẫn Mô hình Tốt nhất (`03_gamma1.5_weighted` — 96.79%) |
| :---: | :---: |
| ![Enhancement Comparison](reports/figures/benchmark_enhancement_comparison.png) | ![Best Enhancement CM](reports/figures/benchmark_best_enhancement_cm.png) |

### 3. Cơ sở Lý thuyết Huấn luyện & Truy xuất

| So sánh Focal Loss ($`\gamma`$) & Cross-Entropy | Lịch trình Differential LR (Warm-up + Cosine) | Cân bằng Truy xuất FAISS ($`\alpha`$) & BM25 ($`1-\alpha`$) |
| :---: | :---: | :---: |
| ![Focal Loss Comparison](reports/figures/05_focal_loss_comparison.png) | ![LR Schedule](reports/figures/06_lr_schedule.png) | ![Hybrid Retrieval Fusion](reports/figures/07_hybrid_retrieval_fusion.png) |

> *Lưu ý biểu đồ `07_hybrid_retrieval_fusion.png`:* Đường lý thuyết minh họa sự đánh đổi giữa Semantic Recall và Lexical Recall (đường đánh dấu cấu hình tham chiếu trước khi tinh chỉnh); qua thực nghiệm đo trên `evaluate.py`, hệ thống sử dụng **`alpha_dense = 0.25`** và **`rrf_k = 20`** để đạt **Recall@5 = 96.67%**.

---

## 📁 Cấu trúc Thư mục

```text
vn-legal-verifier/
├── data/
│   └── processed/                  # Chứa legal_kb.parquet (30k điều) & train/val/test_nli.csv (ignored trên Git)
├── models/                         # Chứa best_legal_fusion.pth, legal_faiss.index, legal_bm25.pkl (ignored trên Git)
├── reports/
│   ├── figures/                    # Biểu đồ EDA, Training Curves, Confusion Matrix, ROC-AUC, Benchmark & Lý thuyết
│   ├── train_history.json          # Lịch sử huấn luyện từng epoch
│   └── eval_summary.json           # Tổng hợp chỉ số đánh giá Classifier & Retrieval
├── src/
│   ├── preprocess_eda.py           # Tải dữ liệu HuggingFace, làm sạch, ưu tiên luật trọng điểm & vẽ biểu đồ EDA
│   ├── model.py                    # Kiến trúc Dual-Transformer + Gated Vision Fusion + Hybrid RRF Retriever
│   ├── vietnamese_ocr.py           # OCR lai VietOCR/3-Pass EasyOCR, tách cột infographic & phục hồi dấu tiếng Việt
│   ├── train.py                    # Huấn luyện FP16 AMP, Early Stopping & tự động xây dựng chỉ mục FAISS/BM25
│   ├── evaluate.py                 # Đánh giá tập Test, so sánh BM25 vs FAISS vs Hybrid RRF & Ablation Study
│   ├── benchmark_activations.py    # Benchmark đối chứng 4 hàm kích hoạt (ReLU, GELU, Mish, SiLU)
│   ├── benchmark_enhancements.py   # Benchmark 8 cải tiến cấu trúc, loss & chiến lược huấn luyện
│   ├── app.py                      # Ứng dụng Web Streamlit kiểm chứng đa phương thức
│   └── generate_academic_plots.py  # Xuất biểu đồ lý thuyết hàm kích hoạt, Focal Loss, LR Schedule & RRF (300 DPI)
├── requirements.txt                # Danh sách thư viện chuẩn hóa cho PyTorch CUDA 12.6
├── .gitignore                      # Loại trừ file checkpoint, index & dữ liệu lớn khỏi Git
└── README.md
```

---

## 🚀 Hướng dẫn Cài đặt & Chạy Dự án

> **Lưu ý:** Các file trọng số mô hình (`models/*.pth`), chỉ mục tìm kiếm (`models/*.index`, `models/*.pkl`) và dữ liệu đã xử lý (`data/processed/*`) có dung lượng lớn nên được loại trừ qua `.gitignore`. Bạn có thể tái tạo toàn bộ chỉ với các bước dưới đây.

### 1. Clone repository & Cài đặt môi trường
```bash
git clone https://github.com/quagmihn/vn-legal-verifier.git
cd vn-legal-verifier

python -m venv .venv
source .venv/bin/activate        # Trên Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Tải dữ liệu HuggingFace & Tiền xử lý
Tải và làm sạch 5 nguồn dữ liệu pháp lý tiếng Việt, tạo 30.000 Điều/Khoản luật chuẩn hóa, sinh tập NLI 3 lớp và xuất biểu đồ EDA vào `reports/figures/`:
```bash
python src/preprocess_eda.py
```

### 3. Huấn luyện Mô hình & Xây dựng Chỉ mục FAISS + BM25
Huấn luyện kiến trúc Dual-Transformer + Vision Fusion và tự động lập chỉ mục tìm kiếm lai:
```bash
python src/train.py
```

### 4. Đánh giá Mô hình, Benchmark & Xuất Biểu đồ Báo cáo
```bash
python src/evaluate.py
python src/generate_academic_plots.py
```
*(Tùy chọn chạy thêm benchmark đối chứng: `python src/benchmark_activations.py`, `python src/benchmark_enhancements.py`, hoặc `python src/evaluate.py --run_ablation`)*

### 5. Khởi chạy Ứng dụng Web (Streamlit)
```bash
streamlit run src/app.py
```
Ứng dụng hỗ trợ 3 phân hệ chính:
1. **Kiểm chứng Văn bản:** Nhập câu khẳng định, đoạn văn hoặc bài báo để trích xuất nhận định và đối chiếu luật.
2. **Kiểm chứng Hình ảnh:** Tải lên ảnh chụp văn bản hoặc infographic nhiều cột; hệ thống tự động nhận diện tiếng Việt có dấu (`VietOCR` / `3-Pass EasyOCR`), phát hiện dấu X đỏ cấm đoán và đối chiếu kho luật.
3. **Biểu đồ Huấn luyện & Đánh giá:** Xem trực tiếp toàn bộ biểu đồ phân tích dữ liệu và hiệu năng mô hình.

---

## 🔬 Điểm nổi bật về Kỹ thuật

* **Truy xuất lai chống lệch miền (Domain-Aligned Hybrid RRF):** Tách biệt hoàn toàn encoder truy xuất (`Pretrained multilingual-e5-small` đóng băng) khỏi encoder phân loại NLI để bảo toàn không gian Cosine; kết hợp `Segmented BM25` (`pyvi`) có chuẩn hóa tương đương đơn vị tiền tệ (`"30 triệu"` $`\leftrightarrow`$ `"30.000.000"`) và hợp nhất thứ hạng bằng **Reciprocal Rank Fusion (`alpha_dense = 0.25`, `rrf_k = 20`)**.
* **OCR Tiếng Việt Tối ưu cho Infographic Pháp luật ([`src/vietnamese_ocr.py`](src/vietnamese_ocr.py)):** Kết hợp `EasyOCR Detector` + `VietOCR Transformer` (cùng fallback 3 nhánh tiền xử lý tương phản `clean_rgb`, `clahe_lab`, `inverted_banner`), adaptive scale vùng `[1280px, 1920px]`, tách cột trái/phải (`x_max < 0.48W` vs `x_min > 0.52W`), chuẩn hóa Unicode `NFC` và 35+ quy tắc Regex phục hồi dấu thanh từ vựng pháp lý.
* **Sinh mẫu đối nghịch khó (Hard Negative Synthesis) & Tối ưu Loss:** Tự động tạo mẫu vi phạm bằng đột biến số liệu định lượng (mức phạt, độ tuổi, thời hạn) và đảo nghĩa từ khóa quy phạm (*nghiêm cấm* $`\leftrightarrow`$ *được phép*, *phải* $`\leftrightarrow`$ *không bắt buộc phải*), hỗ trợ **Cross-Entropy + Label Smoothing (`0.08`)** mặc định và **Weighted Focal Loss ($`\gamma = 1.5`$)** cho bài toán ưu tiên phát hiện vi phạm.

---

## 📚 Nguồn Dữ liệu Mở
1. `th1nhng0/vietnamese-legal-documents`
2. `undertheseanlp/UTS_VLC`
3. `GreenNode/zalo-ai-legal-text-retrieval-vn`
4. `YuITC/Vietnamese-Legal-Documents`
5. `thangvip/vietnamese-legal-qa`
