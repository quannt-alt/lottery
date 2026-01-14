# Kế Hoạch Chi Tiết: Dự Đoán Chẵn/Lẻ Giải Đặc Biệt

## 1. Tổng Quan

### 1.1. Mục Tiêu
Xây dựng mô hình phân loại nhị phân để dự đoán chữ số cuối của giải Đặc biệt là chẵn (0, 2, 4, 6, 8) hay lẻ (1, 3, 5, 7, 9).

### 1.2. Đặc Điểm Bài Toán
- **Loại**: Binary Classification
- **Input**: Lịch sử giải Đặc biệt
- **Output**: Xác suất chẵn/lẻ
- **Classes**: 0 (chẵn), 1 (lẻ)

---

## 2. Xử Lý Dữ Liệu

### 2.1. Nguồn Dữ Liệu

**Input**: File JSON chứa kết quả xổ số hàng ngày

**Focus**: Chỉ quan tâm **giải Đặc biệt**

### 2.2. Trích Xuất Label

**Quy trình**:
1. Lấy giải Đặc biệt (6 chữ số)
2. Tách chữ số cuối (0–9)
3. Chuyển thành nhãn parity

**Ví dụ**:
```
Giải ĐB = 123456 → Chữ số cuối = 6 → label = 0 (chẵn)
Giải ĐB = 789013 → Chữ số cuối = 3 → label = 1 (lẻ)
```

### 2.3. Cấu Trúc Dữ Liệu

| date       | special_prize | last_digit | label |
|------------|---------------|------------|-------|
| 2023-01-01 | 123456        | 6          | 0     |
| 2023-01-02 | 789013        | 3          | 1     |
| 2023-01-03 | 456782        | 2          | 0     |

**Đặc điểm**:
- Mỗi ngày = 1 bản ghi
- Balanced data (~50% chẵn, ~50% lẻ)

> **⚠️ QUAN TRỌNG**: Feature chỉ dùng dữ liệu của ngày trước đó, không dùng thông tin giá trị giải đặc biệt của ngày cần dự đoán.

---

## 3. Feature Engineering

### 3.1. Feature Tần Suất

| Feature | Mô tả | Công thức |
|---------|-------|-----------|
| `even_count_7` | Số lần chẵn trong 7 ngày | count(label=0 in 7 days) |
| `even_count_14` | Số lần chẵn trong 14 ngày | count(label=0 in 14 days) |
| `even_count_30` | Số lần chẵn trong 30 ngày | count(label=0 in 30 days) |
| `even_ratio_7` | Tỉ lệ chẵn trong 7 ngày | even_count_7 / 7 |
| `even_ratio_14` | Tỉ lệ chẵn trong 14 ngày | even_count_14 / 14 |
| `even_ratio_30` | Tỉ lệ chẵn trong 30 ngày | even_count_30 / 30 |

### 3.2. Feature Chuỗi Lịch Sử

| Feature | Mô tả | Giá trị |
|---------|-------|---------|
| `is_even_t_minus_1` | Ngày hôm qua chẵn? | 0/1 |
| `is_even_t_minus_2` | 2 ngày trước chẵn? | 0/1 |
| `is_even_t_minus_3` | 3 ngày trước chẵn? | 0/1 |
| `is_even_t_minus_4` | 4 ngày trước chẵn? | 0/1 |
| `is_even_t_minus_5` | 5 ngày trước chẵn? | 0/1 |

**Mục đích**: Bắt xu hướng gần (streak pattern)

**Ví dụ**:
```
Chuỗi 5 ngày: [Chẵn, Lẻ, Lẻ, Chẵn, Lẻ]
Feature vector: [1, 0, 0, 1, 0]
```

### 3.3. Feature Động Lực

| Feature | Công thức | Ý nghĩa |
|---------|-----------|---------|
| `even_ratio_diff_7_14` | even_ratio_7 - even_ratio_14 | Thay đổi xu hướng gần |
| `even_ratio_diff_14_30` | even_ratio_14 - even_ratio_30 | Thay đổi xu hướng trung hạn |
| `even_odd_balance_7` | even_count_7 - odd_count_7 | Cân bằng chẵn/lẻ |

**Giải thích**:
- Diff > 0: Xu hướng chẵn tăng
- Diff < 0: Xu hướng lẻ tăng
- Diff ≈ 0: Cân bằng

### 3.4. Feature Thời Gian (Tùy Chọn)

| Feature | Mô tả |
|---------|-------|
| `day_of_week` | Thứ trong tuần (0-6) |
| `is_weekend` | Cuối tuần? (0/1) |

> **💡 LƯU Ý**: Do XSMB quay hàng ngày nên feature thời gian ít ý nghĩa, có thể thử nghiệm.

---

## 4. Mô Hình và Huấn Luyện

### 4.1. Thuật Toán

| Thuật toán | Ưu điểm | Khi nào dùng |
|------------|---------|--------------|
| **LightGBM/XGBoost** | Hiệu suất cao | Ưu tiên |
| **Random Forest** | Robust, ít hyperparameter | Baseline tốt |
| **Logistic Regression** | Đơn giản, dễ giải thích | Baseline đơn giản |

### 4.2. Loss Function

**Binary Cross-Entropy**:
```
Loss = -[y·log(p) + (1-y)·log(1-p)]
```

### 4.3. Walk-Forward Validation

```
D1 ─────────────────────────────────────────> D1500

Fold 1:  [D1──────D1000] train  │ [D1001──D1030] test
Fold 2:     [D50──────D1050] train  │ [D1051──D1080] test
```

**Nguyên tắc**:
- ❌ Không shuffle
- ✅ Giữ thứ tự thời gian

---

## 5. Dự Đoán Hàng Ngày

### 5.1. Quy Trình

```
1. Cập nhật lịch sử (label chẵn/lẻ ngày hôm qua)
   ↓
2. Tính toán feature (dựa trên lịch sử đến t-1)
   ↓
3. Predict (P(chẵn), P(lẻ))
   ↓
4. Chọn class có xác suất cao hơn
   ↓
5. Ghi log
```

### 5.2. Ví Dụ Output

```json
{
  "date": "2024-01-15",
  "prediction": {
    "class": "even",
    "label": 0,
    "probability": 0.68
  },
  "probabilities": {
    "even": 0.68,
    "odd": 0.32
  }
}
```

---

## 6. Đánh Giá và Retraining

### 6.1. Chu Kỳ

**Tần suất**: Mỗi 30 ngày

### 6.2. Backtest

Backtest walk-forward trên 60 ngày gần nhất.

### 6.3. Metrics

| Metric | Mô tả | Công thức |
|--------|-------|-----------|
| **Accuracy** | Độ chính xác tổng thể | (TP + TN) / Total |
| **Precision** | Độ chính xác dự đoán lẻ | TP / (TP + FP) |
| **Recall** | Tỉ lệ bao phủ lẻ | TP / (TP + FN) |
| **F1 Score** | Trung bình điều hòa | 2·(P·R)/(P+R) |
| **AUC-ROC** | Diện tích dưới đường cong | - |

### 6.4. Baseline

| Baseline | Expected Accuracy |
|----------|-------------------|
| Random 50/50 | ~50% |
| Majority Class | ~50-55% |
| Historical Frequency | ~52-55% |

**Target**: >55-60% accuracy

### 6.5. Retraining

**Khi nào**:
- Accuracy giảm > 5% so với baseline
- Data drift phát hiện
- Định kỳ 3-6 tháng

**Quy trình**:
1. Huấn luyện lại trên toàn bộ dữ liệu mới
2. Validate
3. So sánh với model cũ
4. Deploy nếu tốt hơn

---

## 7. Lưu Ý Tránh Lỗi

| Lỗi | Cách tránh |
|-----|------------|
| **Dùng dữ liệu ngày t** | ❌ Chỉ dùng đến t-1 |
| **Update model hàng ngày** | ❌ Chỉ retrain định kỳ |
| **Học noise** | ✅ Walk-forward validation |
| **Overfitting** | ✅ Regularization, early stopping |

---

## 8. So Sánh với Kịch Bản 1

| Khía cạnh | Kịch bản 1 | Kịch bản 2 |
|-----------|------------|------------|
| **Độ phức tạp** | Cao | Thấp |
| **Số predictions** | 100 số | 2 classes |
| **Features** | ~25-30 | ~15-20 |
| **Metrics** | Hit Rate, Precision@K | Accuracy, AUC |
| **Khó khăn** | Imbalanced | Balanced |

**Khuyến nghị**: Bắt đầu với kịch bản 2 để làm quen, sau đó mở rộng sang kịch bản 1.

---

**Phiên bản**: 1.0  
**Ngày**: 2024-01-14
