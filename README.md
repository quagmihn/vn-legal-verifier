# VN Legal AI — Phân loại Nhận định & Tra cứu Pháp luật Việt Nam

Hệ thống Deep Learning tiếng Việt thực hiện **phân loại nhận định/tình huống pháp luật** thành 3 nhãn (`Vi phạm`, `Hợp pháp`, `Chưa đủ căn cứ`), **tra cứu câu hỏi** trả về danh sách Điều/Khoản/Điểm tham khảo, và hỗ trợ **nhánh truy vấn bằng hình ảnh (OCR tiếng Việt + phát hiện dấu X/gạch bỏ)**.

Dự án được tối ưu cho **Arch Linux (Hyprland)** với **GPU NVIDIA RTX 3050 6GB VRAM** và **12GB RAM** sử dụng **PyTorch-CUDA**[cite: 34].

---

## Mục lục

1. [Kết quả thực nghiệm nổi bật](#1-kết-quả-thực-nghiệm-nổi-bật)
2. [Kiến trúc tổng thể & luồng dữ liệu](#2-kiến-trúc-tổng-thể--luồng-dữ-liệu)
3. [Cấu trúc thư mục](#3-cấu-trúc-thư-mục)
4. [Nguồn dữ liệu & thống kê](#4-nguồn-dữ-liệu--thống-kê)
5. [Mô hình & kỹ thuật sử dụng](#5-mô-hình--kỹ-thuật-sử-dụng)
6. [Tối ưu phần cứng (Arch Hyprland · RTX 3050 6GB · 12GB RAM)](#6-tối-ưu-phần-cứng-arch-hyprland--rtx-3050-6gb--12gb-ram)
7. [Cài đặt môi trường](#7-cài-đặt-môi-trường)
8. [Quy trình chạy lần lượt các file](#8-quy-trình-chạy-lần-lượt-các-file)
9. [Tham số chính trong `src/config.py`](#9-tham-số-chính-trong-srcconfigpy)
10. [Biểu đồ đánh giá](#10-biểu-đồ-đánh-giá)
11. [Xử lý sự cố thường gặp](#11-xử-lý-sự-cố-thường-gặp)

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
- Trên biểu đồ ROC (`One-vs-Rest`), cả 3 nhãn đều đạt `AUC = 1.000` (làm tròn 3 chữ số thập phân; **Macro ROC-AUC = `0.9996`**).
- Trên biểu đồ so sánh truy xuất (`n = 120` truy vấn), **BM25** và **Hybrid (RRF)** đều đạt Recall@5 ~`0.77–0.80`, cao hơn rõ rệt so với chỉ dùng Dense (`FAISS` ~`0.62`).

---

## 2. Kiến trúc tổng thể & luồng dữ liệu

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│                       NHÁNH BỔ SUNG: HÌNH ẢNH (ocr_module.py)                │
│  Ảnh tiếng Việt ─► Giới hạn <=1600px ─► CLAHE + Bilateral Filter             │
│                  ├─► HSV + Canny + HoughLinesP (phát hiện dấu X / gạch bỏ)   │
│                  └─► EasyOCR ["vi","en"] (hoặc Tesseract vie+eng) ─► Text    │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                   TIỀN XỬ LÝ CHUẨN HÓA (text_norm.py)                        │
│  Unicode NFC ─► Quy đổi tiền tệ/số 1:1 -> nhân x (tr, triệu, k, tỷ, rưỡi...) │
│              ─► Mở rộng viết tắt (NĐ-CP, UBND, GPLX, BLHS...)                │
│              ─► Tách từ tiếng Việt (underthesea / pyvi)                      │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│           TRUY XUẤT LAI — HYBRID RETRIEVAL (retriever.py)                    │
│  Kho 22 tệp .docx (legal_docx.py) ─► 24.554 chunk Điều / Khoản / Điểm        │
│     ├─► BM25Okapi + GPUBM25Index (Sparse-CSR trên CUDA)    [alpha = 0.35]    │
│     └─► vietnamese-bi-encoder + FAISS IndexFlatIP / GPU    [1-alpha = 0.65]  │
│         ─► Reciprocal Rank Fusion (RRF_K = 60) ─► Top-K Điều/Khoản/Điểm      │
└───────────────────┬───────────────────────────────────────┬──────────────────┘
                    │ (Nếu là câu hỏi)                      │ (Nếu là nhận định)
                    ▼                                       ▼
      Trả về danh sách Điều /                  Tách mệnh đề con (split_clauses)
      Khoản / Điểm tham khảo                   Trích 10 đặc trưng lai thật
                                                            │
                                                            ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│           MÔ HÌNH PHÂN LOẠI LAI — HybridLegalClassifier (model.py)           │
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