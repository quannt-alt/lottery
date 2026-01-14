"""
Data Processor for Even/Odd Prediction System

This module handles:
- Loading raw lottery data from JSON
- Extracting special prize last digit
- Converting to even/odd labels
- Data validation
"""
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
import json
from typing import Tuple

import config
from utils import setup_logging, get_parity_label, format_date


class DataProcessor:
    """Process lottery data for even/odd prediction"""
    
    def __init__(self):
        """Initialize data processor"""
        self.logger = setup_logging('DataProcessor')
        self.data_path = config.XSMB_DATA_PATH
        
    def load_data(self) -> pd.DataFrame:
        """
        Load and process lottery data from JSON
        
        Returns:
            DataFrame with columns: date, special, last_digit, label
        """
        self.logger.info(f"Loading data from {self.data_path}")
        
        try:
            with open(self.data_path, 'r', encoding='utf-8') as f:
                raw_data = json.load(f)
            
            self.logger.info(f"Loaded {len(raw_data)} records")
            
            # Process data
            processed_data = []
            for record in raw_data:
                date_str = record['date']
                special = record['special']
                
                # Format date
                date = format_date(date_str)
                
                # Get last digit and label
                last_digit = special % 10
                label = get_parity_label(special)
                
                processed_data.append({
                    'date': date,
                    'special': special,
                    'last_digit': last_digit,
                    'label': label
                })
            
            # Create DataFrame
            df = pd.DataFrame(processed_data)
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date').reset_index(drop=True)
            
            self.logger.info(f"Processed data shape: {df.shape}")
            self.logger.info(f"Date range: {df['date'].min()} to {df['date'].max()}")
            
            # Validate data
            self._validate_data(df)
            
            return df
            
        except Exception as e:
            self.logger.error(f"Error loading data: {e}")
            raise
    
    def _validate_data(self, df: pd.DataFrame) -> None:
        """
        Validate data quality
        
        Args:
            df: DataFrame to validate
        """
        self.logger.info("Validating data...")
        
        # Check for missing values
        missing = df.isnull().sum()
        if missing.any():
            self.logger.warning(f"Missing values found:\n{missing[missing > 0]}")
        
        # Check label distribution
        label_dist = df['label'].value_counts()
        even_pct = (label_dist.get(0, 0) / len(df)) * 100
        odd_pct = (label_dist.get(1, 0) / len(df)) * 100
        
        self.logger.info(f"Label distribution:")
        self.logger.info(f"  Even (0): {label_dist.get(0, 0)} ({even_pct:.2f}%)")
        self.logger.info(f"  Odd (1):  {label_dist.get(1, 0)} ({odd_pct:.2f}%)")
        
        # Check for duplicates
        duplicates = df.duplicated(subset=['date']).sum()
        if duplicates > 0:
            self.logger.warning(f"Found {duplicates} duplicate dates")
        
        # Check date continuity
        date_diff = df['date'].diff()
        gaps = date_diff[date_diff > pd.Timedelta(days=1)]
        if len(gaps) > 0:
            self.logger.warning(f"Found {len(gaps)} date gaps")
        
        self.logger.info("Data validation complete")
    
    def get_train_test_split(
        self, 
        df: pd.DataFrame, 
        test_start_date: str
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split data into train and test sets by date
        
        Args:
            df: Input DataFrame
            test_start_date: Start date for test set (YYYY-MM-DD)
            
        Returns:
            Tuple of (train_df, test_df)
        """
        test_start = pd.to_datetime(test_start_date)
        
        train_df = df[df['date'] < test_start].copy()
        test_df = df[df['date'] >= test_start].copy()
        
        self.logger.info(f"Train set: {len(train_df)} records ({train_df['date'].min()} to {train_df['date'].max()})")
        self.logger.info(f"Test set:  {len(test_df)} records ({test_df['date'].min()} to {test_df['date'].max()})")
        
        return train_df, test_df
    
    def save_processed_data(self, df: pd.DataFrame, output_path: Path) -> None:
        """
        Save processed data to CSV
        
        Args:
            df: DataFrame to save
            output_path: Output file path
        """
        df.to_csv(output_path, index=False)
        self.logger.info(f"Saved processed data to {output_path}")


if __name__ == "__main__":
    # Test data processor
    processor = DataProcessor()
    df = processor.load_data()
    
    print("\nFirst 5 records:")
    print(df.head())
    
    print("\nLast 5 records:")
    print(df.tail())
    
    print("\nData info:")
    print(df.info())
    
    print("\nLabel distribution:")
    print(df['label'].value_counts())
