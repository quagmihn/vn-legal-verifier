# Báo cáo đánh giá mô hình VN Legal Hybrid

- **Phần cứng**: `NVIDIA GeForce RTX 3050 6GB Laptop GPU` | **AMP**: `torch.bfloat16` | **Tốc độ test**: 275.2 mẫu/giây
- **Mô hình**: `vinai/phobert-base-v2` | **Fusion**: `gated` | **Loss**: `focal`
- **Best Epoch**: 5
- **Accuracy**: 0.9945 | **Macro Precision / Recall / F1**: 0.9936 / 0.9940 / 0.9938
- **Macro ROC-AUC**: 0.9996

```
                precision    recall  f1-score   support

       Vi phạm     0.9851    0.9943    0.9897      2790
      Hợp pháp     0.9975    0.9951    0.9963      6936
Chưa đủ căn cứ     0.9982    0.9926    0.9954      1631

      accuracy                         0.9945     11357
     macro avg     0.9936    0.9940    0.9938     11357
  weighted avg     0.9946    0.9945    0.9945     11357

```
