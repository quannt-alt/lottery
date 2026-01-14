"""
Configuration file for Even/Odd Prediction System
"""
import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent
PROJECT_ROOT = BASE_DIR.parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "data" / "raw"
MODEL_DIR = BASE_DIR / "models"
LOG_DIR = BASE_DIR / "logs"
RESULTS_DIR = BASE_DIR / "results"

# Data paths
XSMB_DATA_PATH = DATA_DIR / "xsmb.json"

# Feature windows (in days)
FEATURE_WINDOWS = {
    'short': [3, 7],
    'medium': [14, 30],
    'long': [60, 90]
}

# Historical sequence length
SEQUENCE_LENGTH = 5  # is_even_t_minus_1 to is_even_t_minus_5

# Model hyperparameters
LIGHTGBM_PARAMS = {
    'objective': 'binary',
    'metric': 'binary_logloss',
    'boosting_type': 'gbdt',
    'num_leaves': 31,
    'learning_rate': 0.05,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'verbose': -1,
    'max_depth': 6,
    'min_data_in_leaf': 20,
    'n_estimators': 200,
    'random_state': 42
}

XGBOOST_PARAMS = {
    'objective': 'binary:logistic',
    'eval_metric': 'logloss',
    'max_depth': 6,
    'learning_rate': 0.05,
    'n_estimators': 200,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': 42,
    'verbosity': 0
}

# Walk-forward validation parameters
TRAIN_WINDOW = 1000  # Number of days for training
TEST_WINDOW = 30     # Number of days for testing
STEP_SIZE = 30       # Step size for walk-forward

# Logging configuration
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
LOG_DATE_FORMAT = '%Y-%m-%d %H:%M:%S'
LOG_LEVEL = 'INFO'

# Model selection
DEFAULT_MODEL = 'lightgbm'  # 'lightgbm' or 'xgboost'

# Prediction settings
PREDICTION_THRESHOLD = 0.5  # Threshold for binary classification

# Create directories if they don't exist
for directory in [MODEL_DIR, LOG_DIR, RESULTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)
