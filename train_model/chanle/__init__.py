"""
Even/Odd Prediction System for Lottery Special Prize

This package provides a complete system for predicting whether the last digit
of the special prize will be even or odd.
"""

__version__ = '1.0.0'
__author__ = 'Lottery Prediction Team'

from .data_processor import DataProcessor
from .feature_engineer import FeatureEngineer
from .model_trainer import ModelTrainer
from .predictor import Predictor

__all__ = [
    'DataProcessor',
    'FeatureEngineer',
    'ModelTrainer',
    'Predictor'
]
