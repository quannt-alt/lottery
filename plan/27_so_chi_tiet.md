# Kế Hoạch Chi Tiết: Dự Đoán 27 Số Xổ Số Miền Bắc

## 1. Tổng Quan

### 1.1. Mục Tiêu
Xây dựng hệ thống machine learning để dự đoán xác suất xuất hiện của từng số (00-99) trong tập 27 số kết quả xổ số miền Bắc mỗi ngày.

### 1.2. Đặc Điểm Bài Toán
- **Loại**: Multi-label Classification
- **Input**: Lịch sử kết quả xổ số
- **Output**: Xác suất xuất hiện của 100 số (00-99)
- **Target**: Chọn top N số có xác suất cao nhất

---

## 2. Xử Lý Dữ Liệu

### 2.1. Nguồn Dữ Liệu

**Input**: File JSON chứa kết quả xổ số hàng ngày

**Cấu trúc kết quả mỗi ngày**:
- Giải Đặc biệt: 1 số (6 chữ số)
- Giải 1: 1 số (5 chữ số)
- Giải 2: 2 số
- Giải 3: 6 số
- Giải 4: 4 số
- Giải 5: 6 số
- Giải 6: 3 số
- Giải 7: 4 số

**Tổng cộng**: 27 số mỗi ngày

### 2.2. Trích Xuất 27 Số

Từ mỗi ngày, lấy **hai chữ số cuối** của tất cả các giải.

**Ví dụ**:
```
Giải ĐB = 123456 → "56"
Giải 1  = 12345  → "45"
Giải 2  = [12345, 67890] → ["45", "90"]
```

### 2.3. Cấu Trúc Dữ Liệu One-Hot

| date       | number | label | features... |
|------------|--------|-------|-------------|
| 2023-01-01 | 00     | 0     | ...         |
| 2023-01-01 | 01     | 1     | ...         |
| 2023-01-01 | 23     | 1     | ...         |
| 2023-01-01 | 99     | 0     | ...         |

**Quy tắc**:
- `label = 1`: Số xuất hiện trong 27 số
- `label = 0`: Số không xuất hiện
- Mỗi ngày có **100 bản ghi**

> **⚠️ QUAN TRỌNG**: Không sử dụng dữ liệu ngày hôm nay để tạo feature cho ngày hôm nay. Tất cả feature phải chỉ tính từ lịch sử trước đó (ngày t-1).

---

## 3. Feature Engineering

### 3.1. Feature Trạng Thái

| Feature | Mô tả | Ví dụ |
|---------|-------|-------|
| `days_since_last` | Số ngày kể từ lần cuối xuất hiện | 5 |
| `freq_7` | Tần suất trong 7 ngày gần nhất | 0.286 |
| `freq_14` | Tần suất trong 14 ngày gần nhất | 0.214 |
| `freq_30` | Tần suất trong 30 ngày gần nhất | 0.233 |
| `appeared_last_1` | Xuất hiện trong 1 ngày trước | 0/1 |
| `appeared_last_3` | Xuất hiện trong 3 ngày trước | 0/1 |
| `appeared_last_5` | Xuất hiện trong 5 ngày trước | 0/1 |

### 3.2. Feature Gap (Chu Kỳ)

| Feature | Mô tả |
|---------|-------|
| `mean_gap` | Khoảng cách trung bình giữa các lần xuất hiện |
| `std_gap` | Độ lệch chuẩn của khoảng cách |
| `max_gap` | Khoảng cách dài nhất |
| `min_gap` | Khoảng cách ngắn nhất |

**Ví dụ**: Số 23 xuất hiện vào D1, D5, D8, D15
- Gaps: [4, 3, 7]
- mean_gap = 4.67
- std_gap = 2.08

### 3.3. Feature Động Lực

| Feature | Công thức | Ý nghĩa |
|---------|-----------|---------|
| `freq_7_30_ratio` | freq_7 / freq_30 | Xu hướng 7 vs 30 ngày |
| `freq_14_60_ratio` | freq_14 / freq_60 | Xu hướng 14 vs 60 ngày |

- Tỉ lệ > 1: Xu hướng tăng gần đây
- Tỉ lệ < 1: Xu hướng giảm
- Tỉ lệ ≈ 1: Ổn định

---

## 4. Mô Hình và Huấn Luyện

### 4.1. Thuật Toán Đề Xuất

**XGBoost / LightGBM** (Gradient Boosting)

**Lý do**:
- ✅ Hiệu quả với dữ liệu lớn
- ✅ Xử lý tốt feature time-series
- ✅ Tránh overfitting tốt

**Baseline**:
- Random Forest
- Logistic Regression

**Không nên**: RNN/LSTM (dễ overfit, không cần thiết ban đầu)

### 4.2. Walk-Forward Validation

```
D1 ─────────────────────────────────────────> D1000

Fold 1:  [D1──────D500] train  │ [D501──D530] test
Fold 2:     [D50──────D550] train  │ [D551──D580] test
Fold 3:          [D100──────D600] train  │ [D601──D630] test
```

**Nguyên tắc**:
- ❌ Không shuffle dữ liệu
- ❌ Không dùng dữ liệu tương lai
- ✅ Train trên quá khứ, test trên tương lai

---

## 5. Dự Đoán Hàng Ngày

### 5.1. Quy Trình

```
1. Cập nhật lịch sử
   ↓
2. Tính toán feature (dựa trên D1–D99)
   ↓
3. Predict (model cố định)
   ↓
4. Ranking và chọn top N
   ↓
5. Ghi log
```

### 5.2. Chi Tiết

**Bước 1**: Đưa kết quả ngày hôm qua vào database

**Bước 2**: Tính feature cho 100 số dựa trên lịch sử đến ngày trước

**Bước 3**: Model dự đoán xác suất cho 100 số

**Bước 4**: Sắp xếp giảm dần, chọn top N (10, 20, 27...)

**Bước 5**: Lưu ngày, danh sách số, xác suất

### 5.3. Ví Dụ Log

```json
{
  "date": "2024-01-15",
  "predictions": [
    {"number": 23, "probability": 0.85},
    {"number": 45, "probability": 0.82},
    {"number": 67, "probability": 0.78}
  ],
  "top_n": 27
}
```

---

## 6. Đánh Giá và Retraining

### 6.1. Chu Kỳ

**Tần suất**: Mỗi 14–30 ngày

### 6.2. Backtest

Mô phỏng dự đoán hàng ngày trên lịch sử gần nhất (ví dụ D170–D199)

### 6.3. Metrics

> **⚠️ LƯU Ý**: Không dùng accuracy (bài toán multi-label)

| Metric | Mô tả | Mục tiêu |
|--------|-------|----------|
| **Hit Rate@N** | Tỉ lệ ngày có ít nhất 1 số trúng | > 80% |
| **Average Hits@N** | Số trung bình trúng mỗi ngày | > 5 |
| **Precision@N** | Độ chính xác trong top N | > 0.2 |

**Baseline**:
- Random: ~7.3 hits/ngày
- Frequency: ~8-10 hits/ngày

**Target**: >9-10 hits/ngày (tăng 25-35%)

### 6.4. Retraining

**Khi nào**:
- Hiệu suất giảm > 15%
- Thấp hơn baseline liên tục
- Data drift ≥ 2 chu kỳ

**Quy trình**:
1. Gom toàn bộ dữ liệu mới
2. Rebuild feature từ đầu
3. Huấn luyện lại từ đầu
4. Validate
5. Thay thế model cũ

---

## 7. Lưu Ý Tránh Lỗi

| Lỗi | Cách tránh |
|-----|------------|
| **Online Learning sai** | ❌ Chỉ cập nhật feature, KHÔNG update model hàng ngày |
| **Data Leakage** | ❌ Chỉ dùng dữ liệu đến t-1 |
| **Future Peeking** | ❌ Chỉ backtest trên quá khứ |
| **Shuffle Time Series** | ❌ Dùng walk-forward validation |

### Nguyên Tắc Chung

- 📊 **Model**: Học quy luật chung dài hạn
- 🔄 **Feature**: Phản ánh trạng thái ngắn hạn
- 📈 **Đánh giá**: Định kỳ và chỉ học trên lịch sử

---

**Phiên bản**: 1.0  
**Ngày**: 2024-01-14
