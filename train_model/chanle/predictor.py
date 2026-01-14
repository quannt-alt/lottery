"""
Predictor for Even/Odd Prediction System

This module handles:
- Daily predictions
- Prediction logging
- Prediction history
"""
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

import config
from utils import setup_logging, save_json


class Predictor:
    """Make predictions for even/odd outcomes"""
    
    def __init__(self, model_trainer):
        """
        Initialize predictor
        
        Args:
            model_trainer: Trained ModelTrainer instance
        """
        self.logger = setup_logging('Predictor')
        self.trainer = model_trainer
        
        if self.trainer.model is None:
            raise ValueError("Model not trained yet")
        
        self.logger.info("Predictor initialized")
    
    def predict_for_date(
        self,
        features_df: pd.DataFrame,
        target_date: str
    ) -> Dict[str, Any]:
        """
        Make prediction for a specific date
        
        Args:
            features_df: DataFrame with features
            target_date: Date to predict (YYYY-MM-DD)
            
        Returns:
            Prediction dictionary
        """
        self.logger.info(f"Making prediction for {target_date}")
        
        # Get features for target date
        target_date_dt = pd.to_datetime(target_date)
        target_row = features_df[features_df['date'] == target_date_dt]
        
        if len(target_row) == 0:
            raise ValueError(f"No data found for date {target_date}")
        
        if len(target_row) > 1:
            self.logger.warning(f"Multiple rows found for {target_date}, using first")
            target_row = target_row.iloc[[0]]
        
        # Get features
        X = target_row[self.trainer.feature_columns]
        
        # Check for NaN
        if X.isnull().any().any():
            self.logger.warning("NaN values found in features, filling with 0")
            X = X.fillna(0)
        
        # Predict
        probas = self.trainer.predict_proba(X)[0]
        pred_label = self.trainer.predict(X)[0]
        
        # Create prediction dictionary
        prediction = {
            'date': target_date,
            'timestamp': datetime.now().isoformat(),
            'prediction': {
                'class': 'even' if pred_label == 0 else 'odd',
                'label': int(pred_label),
                'probability': float(probas[pred_label])
            },
            'probabilities': {
                'even': float(probas[0]),
                'odd': float(probas[1])
            },
            'model_type': self.trainer.model_type
        }
        
        # Log prediction
        self.logger.info(f"Prediction: {prediction['prediction']['class']} (prob={prediction['prediction']['probability']:.4f})")
        self.logger.info(f"Probabilities: even={probas[0]:.4f}, odd={probas[1]:.4f}")
        
        return prediction
    
    def save_prediction(self, prediction: Dict[str, Any], output_dir: Path = None) -> None:
        """
        Save prediction to log file
        
        Args:
            prediction: Prediction dictionary
            output_dir: Output directory (default: config.LOG_DIR)
        """
        output_dir = output_dir or config.LOG_DIR
        
        # Create filename with date
        date_str = prediction['date'].replace('-', '')
        filename = f"prediction_{date_str}.json"
        filepath = output_dir / filename
        
        # Save
        save_json(prediction, filepath)
        self.logger.info(f"Prediction saved to {filepath}")
    
    def batch_predict(
        self,
        features_df: pd.DataFrame,
        start_date: str,
        end_date: str
    ) -> pd.DataFrame:
        """
        Make predictions for a date range
        
        Args:
            features_df: DataFrame with features
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            
        Returns:
            DataFrame with predictions
        """
        self.logger.info(f"Batch prediction from {start_date} to {end_date}")
        
        # Filter date range
        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)
        
        date_mask = (features_df['date'] >= start_dt) & (features_df['date'] <= end_dt)
        batch_df = features_df[date_mask].copy()
        
        if len(batch_df) == 0:
            self.logger.warning("No data in date range")
            return pd.DataFrame()
        
        self.logger.info(f"Predicting for {len(batch_df)} dates")
        
        # Get features
        X = batch_df[self.trainer.feature_columns]
        
        # Handle NaN
        if X.isnull().any().any():
            self.logger.warning("NaN values found, filling with 0")
            X = X.fillna(0)
        
        # Predict
        probas = self.trainer.predict_proba(X)
        preds = self.trainer.predict(X)
        
        # Add to dataframe
        batch_df['pred_label'] = preds
        batch_df['pred_class'] = ['even' if p == 0 else 'odd' for p in preds]
        batch_df['prob_even'] = probas[:, 0]
        batch_df['prob_odd'] = probas[:, 1]
        batch_df['pred_probability'] = [probas[i, preds[i]] for i in range(len(preds))]
        
        # Calculate accuracy if labels are available
        if 'label' in batch_df.columns:
            batch_df['correct'] = (batch_df['pred_label'] == batch_df['label'])
            accuracy = batch_df['correct'].mean()
            self.logger.info(f"Batch accuracy: {accuracy:.4f}")
        
        return batch_df
    
    def evaluate_predictions(
        self,
        predictions_df: pd.DataFrame
    ) -> Dict[str, float]:
        """
        Evaluate batch predictions
        
        Args:
            predictions_df: DataFrame with predictions and labels
            
        Returns:
            Dictionary of metrics
        """
        if 'label' not in predictions_df.columns:
            raise ValueError("No labels available for evaluation")
        
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
        
        y_true = predictions_df['label']
        y_pred = predictions_df['pred_label']
        y_proba = predictions_df['prob_odd']
        
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_true, y_proba)
        }
        
        # Log metrics
        self.logger.info("Prediction evaluation:")
        for key, value in metrics.items():
            self.logger.info(f"  {key}: {value:.4f}")
        
        return metrics


if __name__ == "__main__":
    # Test predictor
    from data_processor import DataProcessor
    from feature_engineer import FeatureEngineer
    from model_trainer import ModelTrainer
    
    # Load and process data
    processor = DataProcessor()
    df = processor.load_data()
    
    # Create features
    engineer = FeatureEngineer()
    features_df = engineer.create_features(df)
    features_df = features_df.dropna()
    
    # Get feature columns
    feature_cols = engineer.get_feature_columns(features_df)
    
    # Train model on historical data
    train_df = features_df[features_df['date'] < '2025-01-01']
    trainer = ModelTrainer(model_type='lightgbm')
    trainer.train(train_df[feature_cols], train_df['label'])
    
    # Create predictor
    predictor = Predictor(trainer)
    
    # Test single prediction
    print("\n=== Single Prediction ===")
    prediction = predictor.predict_for_date(features_df, '2026-01-10')
    print(f"Date: {prediction['date']}")
    print(f"Prediction: {prediction['prediction']['class']} (prob={prediction['prediction']['probability']:.4f})")
    print(f"Probabilities: even={prediction['probabilities']['even']:.4f}, odd={prediction['probabilities']['odd']:.4f}")
    
    # Save prediction
    predictor.save_prediction(prediction)
    
    # Test batch prediction
    print("\n=== Batch Prediction ===")
    batch_df = predictor.batch_predict(features_df, '2026-01-01', '2026-01-13')
    print(batch_df[['date', 'label', 'pred_class', 'pred_probability', 'correct']].tail(10))
    
    # Evaluate
    metrics = predictor.evaluate_predictions(batch_df)
    print(f"\nBatch metrics: {metrics}")
