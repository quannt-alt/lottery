"""
Model Trainer for Even/Odd Prediction System

This module handles:
- Walk-forward cross-validation
- Model training (LightGBM/XGBoost)
- Model evaluation
- Model saving
"""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, Tuple, List
import joblib

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import lightgbm as lgb
import xgboost as xgb

import config
from utils import setup_logging, print_metrics, calculate_baseline_accuracy


class ModelTrainer:
    """Train and evaluate even/odd prediction models"""
    
    def __init__(self, model_type: str = 'lightgbm'):
        """
        Initialize model trainer
        
        Args:
            model_type: 'lightgbm' or 'xgboost'
        """
        self.logger = setup_logging('ModelTrainer')
        self.model_type = model_type
        self.model = None
        self.feature_columns = None
        
        self.logger.info(f"Initialized ModelTrainer with model_type={model_type}")
    
    def train(
        self, 
        X_train: pd.DataFrame, 
        y_train: pd.Series,
        X_val: pd.DataFrame = None,
        y_val: pd.Series = None
    ) -> None:
        """
        Train the model
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
        """
        self.logger.info(f"Training {self.model_type} model...")
        self.logger.info(f"Training set size: {len(X_train)}")
        
        if X_val is not None:
            self.logger.info(f"Validation set size: {len(X_val)}")
        
        # Store feature columns
        self.feature_columns = X_train.columns.tolist()
        
        if self.model_type == 'lightgbm':
            self._train_lightgbm(X_train, y_train, X_val, y_val)
        elif self.model_type == 'xgboost':
            self._train_xgboost(X_train, y_train, X_val, y_val)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        self.logger.info("Training complete")
    
    def _train_lightgbm(
        self, 
        X_train: pd.DataFrame, 
        y_train: pd.Series,
        X_val: pd.DataFrame = None,
        y_val: pd.Series = None
    ) -> None:
        """Train LightGBM model"""
        params = config.LIGHTGBM_PARAMS.copy()
        
        # Create dataset
        train_data = lgb.Dataset(X_train, label=y_train)
        
        # Train with validation if provided
        if X_val is not None and y_val is not None:
            val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
            
            self.model = lgb.train(
                params,
                train_data,
                valid_sets=[train_data, val_data],
                valid_names=['train', 'valid'],
                callbacks=[
                    lgb.log_evaluation(period=50),
                    lgb.early_stopping(stopping_rounds=50)
                ]
            )
        else:
            self.model = lgb.train(
                params,
                train_data,
                callbacks=[lgb.log_evaluation(period=50)]
            )
    
    def _train_xgboost(
        self, 
        X_train: pd.DataFrame, 
        y_train: pd.Series,
        X_val: pd.DataFrame = None,
        y_val: pd.Series = None
    ) -> None:
        """Train XGBoost model"""
        params = config.XGBOOST_PARAMS.copy()
        
        if X_val is not None and y_val is not None:
            eval_set = [(X_train, y_train), (X_val, y_val)]
            
            self.model = xgb.XGBClassifier(**params)
            self.model.fit(
                X_train, y_train,
                eval_set=eval_set,
                verbose=50
            )
        else:
            self.model = xgb.XGBClassifier(**params)
            self.model.fit(X_train, y_train, verbose=50)
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict labels
        
        Args:
            X: Features
            
        Returns:
            Predicted labels (0 or 1)
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        probas = self.predict_proba(X)
        return (probas[:, 1] >= config.PREDICTION_THRESHOLD).astype(int)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict probabilities
        
        Args:
            X: Features
            
        Returns:
            Predicted probabilities [P(even), P(odd)]
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        if self.model_type == 'lightgbm':
            proba_odd = self.model.predict(X)
            proba_even = 1 - proba_odd
            return np.column_stack([proba_even, proba_odd])
        else:  # xgboost
            return self.model.predict_proba(X)
    
    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """
        Evaluate model performance
        
        Args:
            X: Features
            y: True labels
            
        Returns:
            Dictionary of metrics
        """
        self.logger.info("Evaluating model...")
        
        # Predictions
        y_pred = self.predict(X)
        y_proba = self.predict_proba(X)[:, 1]
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y, y_pred),
            'precision': precision_score(y, y_pred, zero_division=0),
            'recall': recall_score(y, y_pred, zero_division=0),
            'f1_score': f1_score(y, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y, y_proba)
        }
        
        # Baseline
        baseline = calculate_baseline_accuracy(y)
        metrics['baseline_accuracy'] = baseline
        metrics['improvement'] = metrics['accuracy'] - baseline
        
        # Confusion matrix
        cm = confusion_matrix(y, y_pred)
        metrics['confusion_matrix'] = cm.tolist()
        
        # Log metrics
        self.logger.info(f"Accuracy: {metrics['accuracy']:.4f}")
        self.logger.info(f"Baseline: {baseline:.4f}")
        self.logger.info(f"Improvement: {metrics['improvement']:.4f}")
        self.logger.info(f"AUC: {metrics['roc_auc']:.4f}")
        self.logger.info(f"F1 Score: {metrics['f1_score']:.4f}")
        
        return metrics
    
    def walk_forward_validation(
        self,
        df: pd.DataFrame,
        feature_columns: List[str],
        train_window: int = None,
        test_window: int = None,
        step_size: int = None
    ) -> List[Dict]:
        """
        Perform walk-forward cross-validation
        
        Args:
            df: DataFrame with features and labels
            feature_columns: List of feature column names
            train_window: Training window size (days)
            test_window: Test window size (days)
            step_size: Step size for moving window (days)
            
        Returns:
            List of fold results
        """
        train_window = train_window or config.TRAIN_WINDOW
        test_window = test_window or config.TEST_WINDOW
        step_size = step_size or config.STEP_SIZE
        
        self.logger.info("Starting walk-forward validation...")
        self.logger.info(f"Train window: {train_window} days")
        self.logger.info(f"Test window: {test_window} days")
        self.logger.info(f"Step size: {step_size} days")
        
        results = []
        fold = 1
        
        # Get date range
        min_date = df['date'].min()
        max_date = df['date'].max()
        
        # Start from first possible test date
        current_test_start = min_date + timedelta(days=train_window)
        
        while current_test_start + timedelta(days=test_window) <= max_date:
            train_start = current_test_start - timedelta(days=train_window)
            train_end = current_test_start
            test_end = current_test_start + timedelta(days=test_window)
            
            # Split data
            train_mask = (df['date'] >= train_start) & (df['date'] < train_end)
            test_mask = (df['date'] >= current_test_start) & (df['date'] < test_end)
            
            train_df = df[train_mask]
            test_df = df[test_mask]
            
            if len(train_df) == 0 or len(test_df) == 0:
                current_test_start += timedelta(days=step_size)
                continue
            
            self.logger.info(f"\nFold {fold}:")
            self.logger.info(f"  Train: {train_start.date()} to {train_end.date()} ({len(train_df)} records)")
            self.logger.info(f"  Test:  {current_test_start.date()} to {test_end.date()} ({len(test_df)} records)")
            
            # Prepare data
            X_train = train_df[feature_columns]
            y_train = train_df['label']
            X_test = test_df[feature_columns]
            y_test = test_df['label']
            
            # Train model
            self.train(X_train, y_train)
            
            # Evaluate
            metrics = self.evaluate(X_test, y_test)
            
            # Store results
            results.append({
                'fold': fold,
                'train_start': train_start.date(),
                'train_end': train_end.date(),
                'test_start': current_test_start.date(),
                'test_end': test_end.date(),
                'train_size': len(train_df),
                'test_size': len(test_df),
                **metrics
            })
            
            # Move to next fold
            current_test_start += timedelta(days=step_size)
            fold += 1
        
        # Summary
        self.logger.info(f"\nCompleted {len(results)} folds")
        avg_accuracy = np.mean([r['accuracy'] for r in results])
        avg_auc = np.mean([r['roc_auc'] for r in results])
        self.logger.info(f"Average Accuracy: {avg_accuracy:.4f}")
        self.logger.info(f"Average AUC: {avg_auc:.4f}")
        
        return results
    
    def save_model(self, filepath: Path) -> None:
        """
        Save model to file
        
        Args:
            filepath: Output file path
        """
        if self.model is None:
            raise ValueError("No model to save")
        
        model_data = {
            'model': self.model,
            'model_type': self.model_type,
            'feature_columns': self.feature_columns,
            'timestamp': datetime.now().isoformat()
        }
        
        joblib.dump(model_data, filepath)
        self.logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: Path) -> None:
        """
        Load model from file
        
        Args:
            filepath: Input file path
        """
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.model_type = model_data['model_type']
        self.feature_columns = model_data['feature_columns']
        
        self.logger.info(f"Model loaded from {filepath}")
        self.logger.info(f"Model type: {self.model_type}")
        self.logger.info(f"Features: {len(self.feature_columns)}")


if __name__ == "__main__":
    # Test model trainer
    from data_processor import DataProcessor
    from feature_engineer import FeatureEngineer
    
    # Load and process data
    processor = DataProcessor()
    df = processor.load_data()
    
    # Create features
    engineer = FeatureEngineer()
    features_df = engineer.create_features(df)
    
    # Remove NaN rows (from initial rolling windows)
    features_df = features_df.dropna()
    
    # Get feature columns
    feature_cols = engineer.get_feature_columns(features_df)
    
    # Simple train/test split
    split_date = '2025-01-01'
    train_df = features_df[features_df['date'] < split_date]
    test_df = features_df[features_df['date'] >= split_date]
    
    print(f"\nTrain set: {len(train_df)} records")
    print(f"Test set: {len(test_df)} records")
    
    # Train model
    trainer = ModelTrainer(model_type='lightgbm')
    trainer.train(
        train_df[feature_cols],
        train_df['label'],
        test_df[feature_cols],
        test_df['label']
    )
    
    # Evaluate
    metrics = trainer.evaluate(test_df[feature_cols], test_df['label'])
    print_metrics(metrics, "Test Set Metrics")
    
    # Save model
    model_path = config.MODEL_DIR / 'test_model.pkl'
    trainer.save_model(model_path)
    print(f"\nModel saved to {model_path}")
