"""
Feature Engineer for Even/Odd Prediction System

This module creates features based on historical even/odd patterns:
- Frequency features (even_count_7, even_ratio_7, etc.)
- Historical sequence features (is_even_t_minus_1, etc.)
- Momentum features (even_ratio_diff_7_14, etc.)
"""
import pandas as pd
import numpy as np
from typing import List

import config
from utils import setup_logging


class FeatureEngineer:
    """Create features for even/odd prediction"""
    
    def __init__(self):
        """Initialize feature engineer"""
        self.logger = setup_logging('FeatureEngineer')
        self.feature_windows = config.FEATURE_WINDOWS
        self.sequence_length = config.SEQUENCE_LENGTH
        
    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create all features for the dataset
        
        Args:
            df: Input DataFrame with columns: date, label
            
        Returns:
            DataFrame with all features
        """
        self.logger.info("Creating features...")
        
        # Make a copy
        features_df = df.copy()
        
        # Create frequency features
        self.logger.info("Creating frequency features...")
        features_df = self._create_frequency_features(features_df)
        
        # Create historical sequence features
        self.logger.info("Creating historical sequence features...")
        features_df = self._create_sequence_features(features_df)
        
        # Create momentum features
        self.logger.info("Creating momentum features...")
        features_df = self._create_momentum_features(features_df)
        
        # Log feature statistics
        self._log_feature_stats(features_df)
        
        self.logger.info(f"Created {len(features_df.columns) - 4} features")  # Exclude date, special, last_digit, label
        
        return features_df
    
    def _create_frequency_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create frequency-based features
        
        Features:
        - even_count_X: Number of even results in last X days
        - even_ratio_X: Ratio of even results in last X days
        """
        df = df.copy()
        
        # Get all window sizes
        all_windows = []
        for window_list in self.feature_windows.values():
            all_windows.extend(window_list)
        
        for window in all_windows:
            # Count even occurrences in rolling window
            # Use shift(1) to avoid data leakage (only use past data)
            even_count = df['label'].shift(1).rolling(window=window, min_periods=1).apply(
                lambda x: (x == 0).sum(), raw=True
            )
            df[f'even_count_{window}'] = even_count
            
            # Calculate ratio
            df[f'even_ratio_{window}'] = even_count / window
            
            # Odd count and ratio
            df[f'odd_count_{window}'] = window - even_count
            df[f'odd_ratio_{window}'] = 1 - df[f'even_ratio_{window}']
        
        return df
    
    def _create_sequence_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create historical sequence features
        
        Features:
        - is_even_t_minus_X: Was result even X days ago?
        """
        df = df.copy()
        
        for i in range(1, self.sequence_length + 1):
            # Shift label to get previous days
            df[f'is_even_t_minus_{i}'] = (df['label'].shift(i) == 0).astype(int)
        
        return df
    
    def _create_momentum_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create momentum features
        
        Features:
        - even_ratio_diff_X_Y: Difference between even_ratio_X and even_ratio_Y
        - even_odd_balance_X: Difference between even and odd counts
        """
        df = df.copy()
        
        # Ratio differences
        df['even_ratio_diff_7_14'] = df['even_ratio_7'] - df['even_ratio_14']
        df['even_ratio_diff_14_30'] = df['even_ratio_14'] - df['even_ratio_30']
        df['even_ratio_diff_7_30'] = df['even_ratio_7'] - df['even_ratio_30']
        
        # Balance features
        df['even_odd_balance_7'] = df['even_count_7'] - df['odd_count_7']
        df['even_odd_balance_14'] = df['even_count_14'] - df['odd_count_14']
        df['even_odd_balance_30'] = df['even_count_30'] - df['odd_count_30']
        
        return df
    
    def _log_feature_stats(self, df: pd.DataFrame) -> None:
        """
        Log feature statistics
        
        Args:
            df: DataFrame with features
        """
        # Get feature columns (exclude date, special, last_digit, label)
        feature_cols = [col for col in df.columns if col not in ['date', 'special', 'last_digit', 'label']]
        
        self.logger.info(f"Feature columns: {feature_cols}")
        
        # Check for NaN values
        nan_counts = df[feature_cols].isnull().sum()
        if nan_counts.any():
            self.logger.warning(f"NaN values in features:\n{nan_counts[nan_counts > 0]}")
        
        # Log feature ranges
        self.logger.info("Feature ranges (last 100 records):")
        recent_df = df.tail(100)
        for col in feature_cols[:5]:  # Show first 5 features
            self.logger.info(f"  {col}: [{recent_df[col].min():.3f}, {recent_df[col].max():.3f}]")
    
    def get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """
        Get list of feature column names
        
        Args:
            df: DataFrame with features
            
        Returns:
            List of feature column names
        """
        return [col for col in df.columns if col not in ['date', 'special', 'last_digit', 'label']]


if __name__ == "__main__":
    # Test feature engineer
    from data_processor import DataProcessor
    
    # Load data
    processor = DataProcessor()
    df = processor.load_data()
    
    # Create features
    engineer = FeatureEngineer()
    features_df = engineer.create_features(df)
    
    print("\nFeatures created:")
    print(features_df.columns.tolist())
    
    print("\nLast 5 records with features:")
    print(features_df.tail())
    
    print("\nFeature info:")
    feature_cols = engineer.get_feature_columns(features_df)
    print(f"Total features: {len(feature_cols)}")
    print(f"Feature names: {feature_cols}")
    
    print("\nFeature statistics (last 100 records):")
    print(features_df[feature_cols].tail(100).describe())
