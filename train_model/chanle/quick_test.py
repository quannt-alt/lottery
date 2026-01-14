"""
Quick Test Script for Even/Odd Prediction System

This script performs a quick test of the entire pipeline:
1. Load data
2. Create features
3. Train model
4. Evaluate
5. Make predictions
"""
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from data_processor import DataProcessor
from feature_engineer import FeatureEngineer
from model_trainer import ModelTrainer
from predictor import Predictor
from utils import print_metrics
import config

def main():
    print("="*60)
    print("QUICK TEST: Even/Odd Prediction System")
    print("="*60)
    
    # 1. Load data
    print("\n1. Loading data...")
    processor = DataProcessor()
    df = processor.load_data()
    print(f"   Loaded {len(df)} records from {df['date'].min().date()} to {df['date'].max().date()}")
    
    # 2. Create features
    print("\n2. Creating features...")
    engineer = FeatureEngineer()
    features_df = engineer.create_features(df)
    features_df = features_df.dropna()
    feature_cols = engineer.get_feature_columns(features_df)
    print(f"   Created {len(feature_cols)} features")
    print(f"   Data shape after dropna: {features_df.shape}")
    
    # 3. Train/test split
    print("\n3. Splitting data...")
    split_date = '2025-01-01'
    train_df = features_df[features_df['date'] < split_date]
    test_df = features_df[features_df['date'] >= split_date]
    print(f"   Train: {len(train_df)} records ({train_df['date'].min().date()} to {train_df['date'].max().date()})")
    print(f"   Test:  {len(test_df)} records ({test_df['date'].min().date()} to {test_df['date'].max().date()})")
    
    # 4. Train model
    print("\n4. Training LightGBM model...")
    trainer = ModelTrainer(model_type='lightgbm')
    trainer.train(
        train_df[feature_cols],
        train_df['label'],
        test_df[feature_cols],
        test_df['label']
    )
    
    # 5. Evaluate on test set
    print("\n5. Evaluating on test set...")
    metrics = trainer.evaluate(test_df[feature_cols], test_df['label'])
    print_metrics(metrics, "Test Set Metrics")
    
    # 6. Save model
    print("\n6. Saving model...")
    from datetime import datetime
    model_filename = f'quick_test_model_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pkl'
    model_path = config.MODEL_DIR / model_filename
    trainer.save_model(model_path)
    print(f"   Model saved to: {model_path}")
    
    # 7. Make some predictions
    print("\n7. Making predictions...")
    predictor = Predictor(trainer)
    
    # Predict last 5 days
    recent_dates = test_df['date'].tail(5).dt.strftime('%Y-%m-%d').tolist()
    print(f"\n   Predictions for last 5 days:")
    print(f"   {'Date':<12} {'Actual':<8} {'Predicted':<10} {'Prob':<8} {'Correct'}")
    print(f"   {'-'*50}")
    
    for date_str in recent_dates:
        prediction = predictor.predict_for_date(features_df, date_str)
        actual_row = test_df[test_df['date'] == date_str]
        if len(actual_row) > 0:
            actual = 'even' if actual_row.iloc[0]['label'] == 0 else 'odd'
            correct = '✓' if prediction['prediction']['class'] == actual else '✗'
            print(f"   {date_str:<12} {actual:<8} {prediction['prediction']['class']:<10} "
                  f"{prediction['prediction']['probability']:.4f}   {correct}")
    
    print("\n" + "="*60)
    print("QUICK TEST COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(f"\nNext steps:")
    print(f"1. Train with walk-forward validation:")
    print(f"   python main.py train --walk-forward")
    print(f"\n2. Make predictions:")
    print(f"   python main.py predict --model-path {model_path} --date 2026-01-14")
    print(f"\n3. Evaluate model:")
    print(f"   python main.py evaluate --model-path {model_path} --start-date 2025-01-01 --end-date 2026-01-14")
    

if __name__ == "__main__":
    main()
