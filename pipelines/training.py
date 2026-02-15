"""
Training pipeline for multimodal biometric recognition system.
This module orchestrates the entire training workflow using BiometricConfig.
"""
import os
import numpy as np
from pathlib import Path
from typing import Tuple, Dict
import tensorflow as tf

from config.config import BiometricConfig
from src.data.dataset import load_data, load_and_save_data
from src.features import extract_features, load_features, extract_and_save_features
from src.model.model_tf import create_multimodal_model
from src.model.train import train_model
from utils.plotting import plot_training_history
from utils.logger import get_logger

logger = get_logger(__name__)


def load_or_create_data(config: BiometricConfig) -> dict:
    """
    Load processed data from disk or create from raw data.
    
    Args:
        config: BiometricConfig instance with data paths and parameters
        
    Returns:
        Dictionary containing processed biometric data
    """
    if os.path.exists(config.data_path):
        logger.info("Processed data found, loading from disk...")
        data_dict = load_data(config.data_path)
    else:
        logger.info("Processing raw data...")
        data_dict = load_and_save_data(
            base_path=config.base_path,
            output_path=config.data_path,
            num_people=config.num_people,
            fingerprint_shape=config.fingerprint_shape,
            iris_shape=config.iris_shape
        )
    return data_dict


def load_or_extract_features(config: BiometricConfig, data_dict: dict) -> tuple:
    """
    Load features from disk or extract from processed data.
    
    Args:
        config: BiometricConfig instance with feature paths and parameters
        data_dict: Dictionary containing processed biometric data
        
    Returns:
        Tuple of (features_dict, normalization_params)
    """
    if os.path.exists(config.features_path):
        logger.info("Features found, loading from disk...")
        features_dict, norm_params = load_features(config.features_path)
    else:
        logger.info("Extracting features...")
        features_dict, norm_params = extract_and_save_features(
            data_dict=data_dict,
            output_path=config.features_path,
            normalization_method=config.normalization_method
        )
    return features_dict, norm_params


def build_and_train_model(
    config: BiometricConfig,
    features_dict: Dict[str, np.ndarray]
) -> Tuple[tf.keras.Model, tf.keras.callbacks.History]:
    """
    Build and train the multimodal model.
    
    Args:
        config: BiometricConfig object
        features_dict: Dictionary with fingerprints, left_iris, right_iris, labels
    
    Returns:
        Tuple of (trained model, training history)
    """
    # Use correct keys from feature_extractor.py
    finger_data = features_dict['fingerprints']
    left_iris = features_dict['left_iris']
    right_iris = features_dict['right_iris']
    labels = features_dict['labels']
    
    # Apply data sampling if data_sample < 1.0
    if config.data_sample < 1.0:
        num_samples = len(labels)
        sample_size = int(num_samples * config.data_sample)
        indices = np.random.choice(num_samples, sample_size, replace=False)
        finger_data = finger_data[indices]
        left_iris = left_iris[indices]
        right_iris = right_iris[indices]
        labels = labels[indices]
        print(f"Data sampling: Using {sample_size}/{num_samples} samples ({config.data_sample*100:.0f}%)")
    
    # Calculate actual number of classes from data
    num_classes = len(np.unique(labels))
    print(f"Training with {num_classes} classes")
    
    # Build model with correct number of classes
    print("Building multimodal model...")
    model = create_multimodal_model(
        finger_shape=config.fingerprint_shape,
        iris_shape=config.iris_shape,
        num_classes=num_classes,
        learning_rate=config.learning_rate
    )
    
    # Train model
    print(f"Training model for {config.epochs} epochs...")
    print(f"  Learning rate: {config.learning_rate}")
    print(f"  Batch size: {config.batch_size}")
    print(f"  Validation split: {config.validation_split}")
    
    history = train_model(
        model=model,
        finger_data=finger_data,
        left_iris_data=left_iris,
        right_iris_data=right_iris,
        labels=labels,
        epochs=config.epochs,
        batch_size=config.batch_size,
        validation_split=config.validation_split
    )
    
    return model, history


def save_training_artifacts(config: BiometricConfig, history) -> None:
    """
    Save training artifacts including plots and metrics.
    
    Args:
        config: BiometricConfig instance with output paths
        history: Keras training history object
    """
    # Ensure figures directory exists
    os.makedirs(config.figures_path, exist_ok=True)
    
    # Save training history plot
    plot_path = os.path.join(config.figures_path, 'training_history.png')
    plot_training_history(history, save_path=plot_path)
    logger.info(f"Training history saved to {plot_path}")


def run_training_pipeline(config: BiometricConfig = None) -> tuple:
    """
    Run the complete training pipeline.
    
    Args:
        config: BiometricConfig instance. If None, creates default config.
        
    Returns:
        Tuple of (trained_model, training_history)
    """
    if config is None:
        config = BiometricConfig()
    
    logger.info("=" * 60)
    logger.info("Starting Biometric Recognition Training Pipeline")
    logger.info("=" * 60)
    logger.info(f"Configuration:")
    logger.info(f"  Batch size: {config.batch_size}")
    logger.info(f"  Epochs: {config.epochs}")
    logger.info(f"  Learning rate: {config.learning_rate}")
    logger.info(f"  Validation split: {config.validation_split}")
    logger.info(f"  Data sample: {config.data_sample}")
    logger.info("=" * 60)
    
    # Step 1: Load or create processed data
    data_dict = load_or_create_data(config)
    
    # Step 2: Load or extract features
    features_dict, norm_params = load_or_extract_features(config, data_dict)
    
    # Step 3: Build and train model
    model, history = build_and_train_model(config, features_dict)
    
    # Step 4: Save training artifacts
    save_training_artifacts(config, history)
    
    logger.info("=" * 60)
    logger.info("Training Pipeline Complete!")
    logger.info("=" * 60)
    
    return model, history


if __name__ == "__main__":
    # Run pipeline with default config (loads from params.yaml)
    model, history = run_training_pipeline()
