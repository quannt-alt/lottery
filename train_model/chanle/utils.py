"""
Utility functions for Even/Odd Prediction System
"""
import logging
import json
import datetime
from datetime import datetime as dt
from pathlib import Path
from typing import Dict, Any
import config


def setup_logging(name: str, log_file: str = None) -> logging.Logger:
    """
    Setup logging configuration
    
    Args:
        name: Logger name
        log_file: Optional log file path
        
    Returns:
        Configured logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, config.LOG_LEVEL))
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, config.LOG_LEVEL))
    formatter = logging.Formatter(config.LOG_FORMAT, config.LOG_DATE_FORMAT)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (if specified)
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(getattr(logging, config.LOG_LEVEL))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


class DateTimeEncoder(json.JSONEncoder):
    """Custom JSON encoder for datetime objects"""
    def default(self, obj):
        if isinstance(obj, (datetime.date, datetime)):
            return obj.isoformat()
        return super().default(obj)


def save_json(data: Dict[str, Any], filepath: Path) -> None:
    """
    Save data to JSON file
    
    Args:
        data: Data to save
        filepath: Output file path
    """
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False, cls=DateTimeEncoder)


def load_json(filepath: Path) -> Dict[str, Any]:
    """
    Load data from JSON file
    
    Args:
        filepath: Input file path
        
    Returns:
        Loaded data
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def get_last_digit(number: int) -> int:
    """
    Get last digit of a number
    
    Args:
        number: Input number
        
    Returns:
        Last digit (0-9)
    """
    return abs(number) % 10


def is_even(number: int) -> bool:
    """
    Check if number is even
    
    Args:
        number: Input number
        
    Returns:
        True if even, False if odd
    """
    return number % 2 == 0


def get_parity_label(number: int) -> int:
    """
    Get parity label for a number
    
    Args:
        number: Input number
        
    Returns:
        0 if even, 1 if odd
    """
    last_digit = get_last_digit(number)
    return 0 if is_even(last_digit) else 1


def format_date(date_str: str) -> str:
    """
    Format date string to standard format
    
    Args:
        date_str: Date string (e.g., "2026-01-14T00:00:00.000")
        
    Returns:
        Formatted date string (e.g., "2026-01-14")
    """
    date_obj = dt.fromisoformat(date_str.replace('T00:00:00.000', ''))
    return date_obj.strftime('%Y-%m-%d')


def print_metrics(metrics: Dict[str, float], title: str = "Metrics") -> None:
    """
    Pretty print metrics
    
    Args:
        metrics: Dictionary of metrics
        title: Title for the metrics
    """
    print(f"\n{'='*50}")
    print(f"{title:^50}")
    print(f"{'='*50}")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key:30s}: {value:.4f}")
        else:
            print(f"{key:30s}: {value}")
    print(f"{'='*50}\n")


def calculate_baseline_accuracy(y_true) -> float:
    """
    Calculate baseline accuracy (majority class)
    
    Args:
        y_true: True labels
        
    Returns:
        Baseline accuracy
    """
    import numpy as np
    unique, counts = np.unique(y_true, return_counts=True)
    return max(counts) / len(y_true)
