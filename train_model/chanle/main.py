"""
Main Pipeline for Even/Odd Prediction System

This script orchestrates the entire workflow:
- Training mode: Train model with walk-forward validation
- Prediction mode: Make predictions for specific dates
- Evaluation mode: Evaluate model on test set
"""
import argparse
import pandas as pd
from datetime import datetime
from pathlib import Path

import config
from utils import setup_logging, print_metrics, save_json
from data_processor import DataProcessor
from feature_engineer import FeatureEngineer
from model_trainer import ModelTrainer
from predictor import Predictor


def train_mode(args):
    """
    Training mode: Train model and save
    
    Args:
        args: Command line arguments
    """
    logger = setup_logging('Main')
    logger.info("="*60)
    logger.info("TRAINING MODE")
    logger.info("="*60)
    
    # Load data
    logger.info("\n1. Loading data...")
    processor = DataProcessor()
    df = processor.load_data()
    
    # Create features
    logger.info("\n2. Creating features...")
    engineer = FeatureEngineer()
    features_df = engineer.create_features(df)
    
    # Remove NaN rows
    logger.info(f"Rows before dropna: {len(features_df)}")
    features_df = features_df.dropna()
    logger.info(f"Rows after dropna: {len(features_df)}")
    
    # Get feature columns
    feature_cols = engineer.get_feature_columns(features_df)
    logger.info(f"Total features: {len(feature_cols)}")
    
    # Walk-forward validation or simple train/test split
    if args.walk_forward:
        logger.info("\n3. Walk-forward cross-validation...")
        trainer = ModelTrainer(model_type=args.model)
        results = trainer.walk_forward_validation(
            features_df,
            feature_cols,
            train_window=args.train_window,
            test_window=args.test_window,
            step_size=args.step_size
        )
        
        # Save results
        results_path = config.RESULTS_DIR / f'walk_forward_results_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
        save_json({'results': results}, results_path)
        logger.info(f"Results saved to {results_path}")
        
        # Summary
        avg_metrics = {
            'avg_accuracy': sum(r['accuracy'] for r in results) / len(results),
            'avg_auc': sum(r['roc_auc'] for r in results) / len(results),
            'avg_f1': sum(r['f1_score'] for r in results) / len(results),
            'num_folds': len(results)
        }
        print_metrics(avg_metrics, "Walk-Forward Validation Summary")
    else:
        logger.info("\n3. Train/test split...")
        
        # Split by date
        split_date = args.split_date or '2025-01-01'
        train_df = features_df[features_df['date'] < split_date]
        test_df = features_df[features_df['date'] >= split_date]
        
        logger.info(f"Train set: {len(train_df)} records ({train_df['date'].min().date()} to {train_df['date'].max().date()})")
        logger.info(f"Test set: {len(test_df)} records ({test_df['date'].min().date()} to {test_df['date'].max().date()})")
        
        # Train model
        logger.info("\n4. Training model...")
        trainer = ModelTrainer(model_type=args.model)
        trainer.train(
            train_df[feature_cols],
            train_df['label'],
            test_df[feature_cols],
            test_df['label']
        )
        
        # Evaluate
        logger.info("\n5. Evaluating model...")
        metrics = trainer.evaluate(test_df[feature_cols], test_df['label'])
        print_metrics(metrics, "Test Set Metrics")
        
        # Save model
        if not args.no_save:
            model_filename = f'{args.model}_model_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pkl'
            model_path = config.MODEL_DIR / model_filename
            trainer.save_model(model_path)
            logger.info(f"Model saved to {model_path}")


def predict_mode(args):
    """
    Prediction mode: Make predictions for specific dates
    
    Args:
        args: Command line arguments
    """
    logger = setup_logging('Main')
    logger.info("="*60)
    logger.info("PREDICTION MODE")
    logger.info("="*60)
    
    # Load model
    logger.info(f"\n1. Loading model from {args.model_path}...")
    trainer = ModelTrainer()
    trainer.load_model(Path(args.model_path))
    
    # Load data
    logger.info("\n2. Loading data...")
    processor = DataProcessor()
    df = processor.load_data()
    
    # Create features
    logger.info("\n3. Creating features...")
    engineer = FeatureEngineer()
    features_df = engineer.create_features(df)
    features_df = features_df.dropna()
    
    # Create predictor
    predictor = Predictor(trainer)
    
    # Make predictions
    if args.batch:
        logger.info(f"\n4. Batch prediction from {args.start_date} to {args.end_date}...")
        predictions_df = predictor.batch_predict(
            features_df,
            args.start_date,
            args.end_date
        )
        
        # Display results
        print("\nPredictions:")
        print(predictions_df[['date', 'label', 'pred_class', 'prob_even', 'prob_odd', 'correct']].to_string())
        
        # Evaluate if labels available
        if 'label' in predictions_df.columns:
            metrics = predictor.evaluate_predictions(predictions_df)
            print_metrics(metrics, "Batch Prediction Metrics")
        
        # Save results
        if not args.no_save:
            results_path = config.RESULTS_DIR / f'batch_predictions_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
            predictions_df.to_csv(results_path, index=False)
            logger.info(f"Results saved to {results_path}")
    else:
        logger.info(f"\n4. Single prediction for {args.date}...")
        prediction = predictor.predict_for_date(features_df, args.date)
        
        # Display result
        print("\nPrediction:")
        print(f"  Date: {prediction['date']}")
        print(f"  Prediction: {prediction['prediction']['class']} (label={prediction['prediction']['label']})")
        print(f"  Probability: {prediction['prediction']['probability']:.4f}")
        print(f"  Probabilities: even={prediction['probabilities']['even']:.4f}, odd={prediction['probabilities']['odd']:.4f}")
        
        # Save prediction
        if not args.no_save:
            predictor.save_prediction(prediction)


def evaluate_mode(args):
    """
    Evaluation mode: Evaluate model on test set
    
    Args:
        args: Command line arguments
    """
    logger = setup_logging('Main')
    logger.info("="*60)
    logger.info("EVALUATION MODE")
    logger.info("="*60)
    
    # Load model
    logger.info(f"\n1. Loading model from {args.model_path}...")
    trainer = ModelTrainer()
    trainer.load_model(Path(args.model_path))
    
    # Load data
    logger.info("\n2. Loading data...")
    processor = DataProcessor()
    df = processor.load_data()
    
    # Create features
    logger.info("\n3. Creating features...")
    engineer = FeatureEngineer()
    features_df = engineer.create_features(df)
    features_df = features_df.dropna()
    
    # Get feature columns
    feature_cols = engineer.get_feature_columns(features_df)
    
    # Filter date range
    logger.info(f"\n4. Evaluating on date range {args.start_date} to {args.end_date}...")
    eval_df = features_df[
        (features_df['date'] >= args.start_date) &
        (features_df['date'] <= args.end_date)
    ]
    
    logger.info(f"Evaluation set: {len(eval_df)} records")
    
    # Evaluate
    metrics = trainer.evaluate(eval_df[feature_cols], eval_df['label'])
    print_metrics(metrics, "Evaluation Metrics")
    
    # Save results
    if not args.no_save:
        results_path = config.RESULTS_DIR / f'evaluation_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
        save_json(metrics, results_path)
        logger.info(f"Results saved to {results_path}")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='Even/Odd Prediction System')
    subparsers = parser.add_subparsers(dest='mode', help='Operation mode')
    
    # Train mode
    train_parser = subparsers.add_parser('train', help='Train model')
    train_parser.add_argument('--model', type=str, default='lightgbm', choices=['lightgbm', 'xgboost'],
                             help='Model type')
    train_parser.add_argument('--walk-forward', action='store_true',
                             help='Use walk-forward validation')
    train_parser.add_argument('--train-window', type=int, default=config.TRAIN_WINDOW,
                             help='Training window size (days)')
    train_parser.add_argument('--test-window', type=int, default=config.TEST_WINDOW,
                             help='Test window size (days)')
    train_parser.add_argument('--step-size', type=int, default=config.STEP_SIZE,
                             help='Step size for walk-forward (days)')
    train_parser.add_argument('--split-date', type=str,
                             help='Split date for train/test (YYYY-MM-DD)')
    train_parser.add_argument('--no-save', action='store_true',
                             help='Do not save model')
    
    # Predict mode
    predict_parser = subparsers.add_parser('predict', help='Make predictions')
    predict_parser.add_argument('--model-path', type=str, required=True,
                               help='Path to trained model')
    predict_parser.add_argument('--date', type=str,
                               help='Date to predict (YYYY-MM-DD)')
    predict_parser.add_argument('--batch', action='store_true',
                               help='Batch prediction mode')
    predict_parser.add_argument('--start-date', type=str,
                               help='Start date for batch prediction')
    predict_parser.add_argument('--end-date', type=str,
                               help='End date for batch prediction')
    predict_parser.add_argument('--no-save', action='store_true',
                               help='Do not save predictions')
    
    # Evaluate mode
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate model')
    eval_parser.add_argument('--model-path', type=str, required=True,
                            help='Path to trained model')
    eval_parser.add_argument('--start-date', type=str, required=True,
                            help='Start date for evaluation')
    eval_parser.add_argument('--end-date', type=str, required=True,
                            help='End date for evaluation')
    eval_parser.add_argument('--no-save', action='store_true',
                            help='Do not save results')
    
    args = parser.parse_args()
    
    if args.mode == 'train':
        train_mode(args)
    elif args.mode == 'predict':
        predict_mode(args)
    elif args.mode == 'evaluate':
        evaluate_mode(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
