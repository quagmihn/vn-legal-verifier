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
                        │  • Reciprocal Rank Fusion     │             │
                        └───────────────┬───────────────┘             │
                                        │ Top-K Điều/Khoản luật       │
                                        ▼                             ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                  GATED MULTIMODAL FUSION CLASSIFIER (NLI)                       │
│  [Multilingual-E5 Bi-Encoder] ⊕ [PhoBERT-base-v2 Cross-Encoder] ⊕ [ResNet18]  │
│                ──► Sigmoid Fusion Gate ──► Focal Loss (3 Classes)               │
└───────────────────────────────────────┬─────────────────────────────────────────┘
                                        ▼
        Kết luận (Vi phạm / Hợp pháp / Không đủ căn cứ) + Trích dẫn Điều/Khoản
```

---

## 📊 Kết quả Thực nghiệm & Đánh giá

Hệ thống được huấn luyện và đánh giá trên phần cứng **NVIDIA RTX 3050 (6GB VRAM, CUDA 12.6)** với kho tri thức **30.000 Điều/Khoản luật** (tổng hợp và ưu tiên từ 5 bộ dữ liệu pháp lý tiếng Việt trên HuggingFace) và **24.000 mẫu NLI** cân bằng 3 lớp (chia phân tầng `80% Train / 10% Val / 10% Test`).

### 1. Hiệu năng Phân loại Kiểm chứng trên Tập Test (2.400 mẫu)
* **Test Accuracy:** **`96.71%`** (`0.9671`)
* **Test Macro-F1:** **`0.9670`**

| Lớp kiểm chứng | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Vi phạm / Sai quy định (Lớp 0)** | 0.9684 | 0.9563 | 0.9623 | 800 |
| **Hợp pháp / Đúng quy định (Lớp 1)** | 0.9584 | 0.9513 | 0.9548 | 800 |
| **Không đủ căn cứ (Lớp 2)** | 0.9743 | 0.9938 | 0.9839 | 800 |
| **Macro Average** | **0.9670** | **0.9671** | **0.9670** | **2.400** |
| **Weighted Average** | **0.9670** | **0.9671** | **0.9670** | **2.400** |

### 2. Hiệu năng Truy xuất Điều/Khoản luật (Retrieval Evaluation)

| Phương pháp truy xuất | Recall@1 | Recall@3 | Recall@5 | MRR@5 |
| :--- | :---: | :---: | :---: | :---: |
| **BM25 Lexical Only** *(Segmented + Chuẩn hóa số tiền)* | **0.9100** | **0.9567** | **0.9733** | **0.9359** |
| **FAISS Dense Only** *(Pretrained Multilingual-E5-Small)* | 0.7300 | 0.7933 | 0.8133 | 0.7636 |
| **Hybrid RRF (FAISS + BM25, $\alpha = 0.50$)** | **0.8200** | **0.8633** | **0.8900** | **0.8466** |

> **Nhận xét kỹ thuật:** Nhờ bộ tách từ ghép tiếng Việt (`pyvi`) kết hợp chuẩn hóa tương đương đơn vị tiền tệ (`"30 triệu"` $\leftrightarrow$ `"30.000.000"`), nhánh **Segmented BM25** đạt **Recall@5 = 97.33%** khi đối chiếu các câu chứa thuật ngữ/số liệu luật chính xác. Khi kết hợp với **FAISS Dense** qua **Reciprocal Rank Fusion (RRF)**, hệ thống giữ vững độ chính xác cao (**Recall@5 = 89.00%, MRR@5 = 0.8466**) đồng thời mở rộng khả năng hiểu ngữ nghĩa đồng nghĩa cho các câu hỏi đời thường hoặc văn bản trích xuất từ infographic.

### 3. Biểu đồ Trực quan hóa Thực nghiệm
| Quá trình Huấn luyện | Ma trận Nhầm lẫn (Test Set) |
| :---: | :---: |
| ![Training Curves](reports/figures/training_curves.png) | ![Confusion Matrix](reports/figures/eval_confusion_matrix.png) |

| Đường cong ROC-AUC | So sánh Hiệu năng Truy xuất |
| :---: | :---: |
| ![ROC Curves](reports/figures/eval_roc_curves.png) | ![Retrieval Comparison](reports/figures/eval_retrieval_comparison.png) |

---

## 📁 Cấu trúc Thư mục

```text
vn-legal-verifier/
├── data/
│   └── processed/                  # Chứa legal_kb.parquet (30k điều) & train/val/test_nli.csv (ignored trên Git)
├── models/                         # Chứa best_legal_fusion.pth, legal_faiss.index, legal_bm25.pkl (ignored trên Git)
├── reports/
│   ├── figures/                    # Biểu đồ EDA, Training Curves, Confusion Matrix, ROC-AUC & Lý thuyết
│   ├── train_history.json          # Lịch sử huấn luyện từng epoch
│   └── eval_summary.json           # Tổng hợp chỉ số đánh giá Classifier & Retrieval
├── src/
│   ├── preprocess_eda.py           # Tải dữ liệu HuggingFace, làm sạch, ưu tiên luật trọng điểm & vẽ biểu đồ EDA
│   ├── model.py                    # Kiến trúc Dual-Transformer + Gated Vision Fusion + Hybrid RRF Retriever
│   ├── vietnamese_ocr.py           # OCR lai VietOCR/3-Pass EasyOCR, tách cột infographic & phục hồi dấu tiếng Việt
│   ├── train.py                    # Huấn luyện FP16 AMP, Early Stopping & tự động xây dựng chỉ mục FAISS/BM25
│   ├── evaluate.py                 # Đánh giá tập Test, so sánh BM25 vs FAISS vs Hybrid RRF & Ablation Study
│   ├── app.py                      # Ứng dụng Web Streamlit kiểm chứng đa phương thức
│   └── generate_academic_plots.py  # Xuất biểu đồ lý thuyết hàm kích hoạt, Focal Loss, LR Schedule & RRF (300 DPI)
├── requirements.txt                # Danh sách thư viện chuẩn hóa cho PyTorch CUDA 12.6
├── report_enhance_ocr.md           # Báo cáo kỹ thuật chi tiết mô-đun OCR tiếng Việt
├── .gitignore                      # Loại trừ file checkpoint, index & dữ liệu lớn khỏi Git
└── README.md
```

---

## 🚀 Hướng dẫn Cài đặt & Chạy Dự án

> **Lưu ý:** Các file trọng số mô hình (`models/*.pth`), chỉ mục tìm kiếm (`models/*.index`, `models/*.pkl`) và dữ liệu đã xử lý (`data/processed/*`) có dung lượng lớn nên được loại trừ qua `.gitignore`. Bạn có thể tái tạo toàn bộ chỉ với các bước dưới đây.

### 1. Clone repository & Cài đặt môi trường
```bash
git clone [https://github.com/](https://github.com/)<username>/vn-legal-verifier.git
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

### 4. Đánh giá Mô hình & Xuất Biểu đồ Báo cáo
```bash
python src/evaluate.py
python src/generate_academic_plots.py
```
*(Tùy chọn chạy thêm thực nghiệm đối chứng nhiều hàm kích hoạt & hàm loss: `python src/evaluate.py --run_ablation`)*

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

* **Truy xuất lai chống lệch miền (Domain-Aligned Hybrid RRF):** Tách biệt hoàn toàn encoder truy xuất (`Pretrained multilingual-e5-small` đóng băng) khỏi encoder phân loại NLI để bảo toàn không gian Cosine; kết hợp `Segmented BM25` (`pyvi`) có chuẩn hóa tương đương đơn vị tiền tệ (`"30 triệu"` $\leftrightarrow$ `"30.000.000"`) và hợp nhất thứ hạng bằng **Reciprocal Rank Fusion (RRF)**.
* **OCR Tiếng Việt Tối ưu cho Infographic Pháp luật:** Kết hợp `EasyOCR Detector` + `VietOCR Transformer` (cùng cơ chế fallback 3 nhánh tiền xử lý tương phản `clean_rgb`, `clahe_lab`, `inverted_banner`), tự động tách cột trái/phải và áp dụng bộ quy tắc phục hồi dấu thanh từ vựng pháp lý. Xem chi tiết tại [`report_enhance_ocr.md`](report_enhance_ocr.md).
* **Sinh mẫu đối nghịch khó (Hard Negative Synthesis):** Tự động tạo mẫu vi phạm bằng đột biến số liệu định lượng (mức phạt, độ tuổi, thời hạn) và đảo nghĩa từ khóa quy phạm (*nghiêm cấm* $\leftrightarrow$ *được phép*, *phải* $\leftrightarrow$ *không bắt buộc phải*), kết hợp **Focal Loss** ($\gamma = 2.0$) để tập trung học các ranh giới pháp lý tinh vi.

---

## 📚 Nguồn Dữ liệu Mở
1. `th1nhng0/vietnamese-legal-documents`
2. `undertheseanlp/UTS_VLC`
3. `GreenNode/zalo-ai-legal-text-retrieval-vn`
4. `YuITC/Vietnamese-Legal-Documents`
5. `thangvip/vietnamese-legal-qa`