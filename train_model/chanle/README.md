# Even/Odd Prediction System

Hệ thống dự đoán chẵn/lẻ cho chữ số cuối của giải Đặc biệt xổ số miền Bắc.

## Cấu Trúc Thư Mục

```
train_model/chanle/
├── config.py              # Cấu hình hệ thống
├── utils.py               # Các hàm tiện ích
├── data_processor.py      # Xử lý dữ liệu
├── feature_engineer.py    # Tạo features
├── model_trainer.py       # Huấn luyện mô hình
├── predictor.py           # Dự đoán
├── main.py                # Pipeline chính
├── models/                # Thư mục lưu models
├── logs/                  # Thư mục lưu prediction logs
└── results/               # Thư mục lưu kết quả đánh giá
```

## Cài Đặt

```bash
pip install pandas numpy scikit-learn lightgbm xgboost joblib
```

## Sử Dụng

### 1. Training Mode

#### Train với simple train/test split:

```bash
cd train_model/chanle
python main.py train --model lightgbm --split-date 2025-01-01
```

#### Train với walk-forward validation:

```bash
python main.py train --model lightgbm --walk-forward --train-window 1000 --test-window 30 --step-size 30
```

**Tham số**:
- `--model`: Loại model (`lightgbm` hoặc `xgboost`)
- `--walk-forward`: Sử dụng walk-forward validation
- `--train-window`: Số ngày cho training window (mặc định: 1000)
- `--test-window`: Số ngày cho test window (mặc định: 30)
- `--step-size`: Bước nhảy cho walk-forward (mặc định: 30)
- `--split-date`: Ngày chia train/test (YYYY-MM-DD)
- `--no-save`: Không lưu model

### 2. Prediction Mode

#### Dự đoán cho một ngày:

```bash
python main.py predict --model-path models/lightgbm_model_20260114_220000.pkl --date 2026-01-14
```

#### Dự đoán cho nhiều ngày (batch):

```bash
python main.py predict --model-path models/lightgbm_model_20260114_220000.pkl --batch --start-date 2026-01-01 --end-date 2026-01-14
```

**Tham số**:
- `--model-path`: Đường dẫn đến model đã train
- `--date`: Ngày cần dự đoán (YYYY-MM-DD)
- `--batch`: Chế độ batch prediction
- `--start-date`: Ngày bắt đầu (cho batch)
- `--end-date`: Ngày kết thúc (cho batch)
- `--no-save`: Không lưu predictions

### 3. Evaluation Mode

```bash
python main.py evaluate --model-path models/lightgbm_model_20260114_220000.pkl --start-date 2025-01-01 --end-date 2026-01-14
```

**Tham số**:
- `--model-path`: Đường dẫn đến model
- `--start-date`: Ngày bắt đầu đánh giá
- `--end-date`: Ngày kết thúc đánh giá
- `--no-save`: Không lưu kết quả

## Test Modules

### Test Data Processor:

```bash
python data_processor.py
```

### Test Feature Engineer:

```bash
python feature_engineer.py
```

### Test Model Trainer:

```bash
python model_trainer.py
```

### Test Predictor:

```bash
python predictor.py
```

## Features

Hệ thống tạo các features sau:

### 1. Frequency Features
- `even_count_X`: Số lần chẵn trong X ngày gần nhất (X = 3, 7, 14, 30, 60, 90)
- `even_ratio_X`: Tỉ lệ chẵn trong X ngày gần nhất
- `odd_count_X`: Số lần lẻ trong X ngày gần nhất
- `odd_ratio_X`: Tỉ lệ lẻ trong X ngày gần nhất

### 2. Historical Sequence Features
- `is_even_t_minus_X`: Kết quả X ngày trước có phải chẵn không? (X = 1, 2, 3, 4, 5)

### 3. Momentum Features
- `even_ratio_diff_7_14`: Chênh lệch tỉ lệ chẵn giữa 7 và 14 ngày
- `even_ratio_diff_14_30`: Chênh lệch tỉ lệ chẵn giữa 14 và 30 ngày
- `even_ratio_diff_7_30`: Chênh lệch tỉ lệ chẵn giữa 7 và 30 ngày
- `even_odd_balance_X`: Chênh lệch số lần chẵn và lẻ (X = 7, 14, 30)

**Tổng số features**: ~25-30 features

## Metrics

Hệ thống đánh giá bằng các metrics:

- **Accuracy**: Độ chính xác tổng thể
- **Precision**: Độ chính xác dự đoán lẻ
- **Recall**: Tỉ lệ bao phủ lẻ
- **F1 Score**: Trung bình điều hòa Precision & Recall
- **AUC-ROC**: Diện tích dưới đường cong ROC
- **Baseline Accuracy**: Độ chính xác của majority class
- **Improvement**: Cải thiện so với baseline

## Output

### Prediction Log Format

```json
{
  "date": "2026-01-14",
  "timestamp": "2026-01-14T22:00:00",
  "prediction": {
    "class": "even",
    "label": 0,
    "probability": 0.68
  },
  "probabilities": {
    "even": 0.68,
    "odd": 0.32
  },
  "model_type": "lightgbm"
}
```

## Lưu Ý Quan Trọng

1. **Không Data Leakage**: Tất cả features chỉ sử dụng dữ liệu đến ngày t-1
2. **Walk-Forward Validation**: Đảm bảo không dùng dữ liệu tương lai khi training
3. **Model Không Update Hàng Ngày**: Chỉ retrain định kỳ khi cần
4. **Logging Đầy Đủ**: Tất cả quá trình đều được log chi tiết

## Expected Performance

- **Baseline**: ~50% (random)
- **Target**: >52-55% accuracy
- **Realistic**: 53-58% với feature engineering tốt

## Tác Giả

Lottery Prediction Team - 2026-01-14
