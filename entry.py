"""
Single entry point for all DVC pipeline stages.
Usage: 
    python entry.py --stage <stage_name>              # Run with default config
    python entry.py --stage <stage_name> --env dev   # Run with dev environment overrides

This module orchestrates the entire training workflow using BiometricConfig.
"""

import os
import json
import argparse
import sys
import numpy as np

from config.config import BiometricConfig
from utils.logger import get_logger
from utils import load_params

logger = get_logger(__name__)


def get_config_with_env_overrides(environment: str = None, **overrides) -> BiometricConfig:
    """
    Create BiometricConfig with optional environment-specific overrides.
    
    Args:
        environment: Environment name ('dev', 'staging', 'prod')
        **overrides: Additional parameter overrides
        
    Returns:
        BiometricConfig instance with applied overrides
    """
    # Start with base config (loads from params.yaml via __post_init__)
    config = BiometricConfig()
    
    # Apply environment-specific overrides if specified
    if environment:
        try:
            params = load_params(config.params_path)
            env_params = params.get("environments", {}).get(environment, {})
            
            # Apply all env_params that exist as config attributes
            for key, value in env_params.items():
                if hasattr(config, key):
                    setattr(config, key, value)
                    logger.debug(f"Env override: {key}={value}")
                else:
                    logger.warning(f"Unknown config key from environment: {key}")
                
            logger.info(f"Applied {environment} environment overrides: {list(env_params.keys())}")
        except Exception as e:
            logger.warning(f"Could not load environment overrides: {e}")
    
    # Apply explicit overrides from command line
    for key, value in overrides.items():
        if value is not None and hasattr(config, key):
            setattr(config, key, value)
            logger.info(f"Override applied: {key}={value}")
    
    return config


# ============================================================================
# Stage 1: Data Processing
# ============================================================================

def run_process_data(config: BiometricConfig) -> dict:
    """
    Process raw data and save to disk.
    
    Args:
        config: BiometricConfig instance with data paths and parameters
        
    Returns:
        Dictionary containing processed biometric data
    """
    from src.data.dataset import load_data, load_and_save_data
    
    logger.info("=" * 60)
    logger.info("Stage 1: Data Processing")
    logger.info("=" * 60)
    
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
    
    logger.info(f"Data shapes - Fingerprints: {data_dict['fingerprints'].shape}, "
                f"Left Iris: {data_dict['left_iris'].shape}, "
                f"Right Iris: {data_dict['right_iris'].shape}")
    logger.info(f"Number of samples: {len(data_dict['labels'])}")
    logger.info("Data processing complete!")
    
    return data_dict


# ============================================================================
# Stage 2: Feature Extraction
# ============================================================================

def run_extract_features(config: BiometricConfig) -> tuple:
    """
    Extract features from processed data and save to disk.
    
    Args:
        config: BiometricConfig instance with feature paths and parameters
        
    Returns:
        Tuple of (features_dict, normalization_params)
    """
    from src.data.dataset import load_data
    from src.features.feature_extractor import (
        extract_and_save_features, 
        load_features
    )
    
    logger.info("=" * 60)
    logger.info("Stage 2: Feature Extraction")
    logger.info("=" * 60)
    
    # Load processed data first
    if not os.path.exists(config.data_path):
        raise FileNotFoundError(f"Processed data not found at {config.data_path}. Run process_data stage first.")
    
    data_dict = load_data(config.data_path)
    
    if os.path.exists(config.features_path):
        logger.info("Features found, loading from disk...")
        features_dict, norm_params = load_features(config.features_path)
    else:
        logger.info(f"Extracting features using {config.normalization_method} normalization...")
        features_dict, norm_params = extract_and_save_features(
            data_dict=data_dict,
            output_path=config.features_path,
            normalization_method=config.normalization_method
        )
    
    # Save feature statistics for DVC metrics
    stats_path = os.path.join(os.path.dirname(config.features_path), 'feature_stats.json')
    feature_stats = {
        'num_samples': len(features_dict['labels']),
        'num_classes': len(np.unique(features_dict['labels'])),
        'fingerprint_shape': list(features_dict['fingerprints'].shape),
        'left_iris_shape': list(features_dict['left_iris'].shape),
        'right_iris_shape': list(features_dict['right_iris'].shape),
        'normalization_method': config.normalization_method
    }
    os.makedirs(os.path.dirname(stats_path), exist_ok=True)
    with open(stats_path, 'w') as f:
        json.dump(feature_stats, f, indent=2)
    logger.info(f"Feature stats saved to {stats_path}")
    
    logger.info("Feature extraction complete!")
    return features_dict, norm_params


# ============================================================================
# Stage 3: Model Training
# ============================================================================

def run_train(config: BiometricConfig) -> tuple:
    """
    Build and train the multimodal model.
    
    Args:
        config: BiometricConfig instance with training parameters
        
    Returns:
        Tuple of (trained_model, training_history)
    """
    import tensorflow as tf
    from src.features.feature_extractor import load_features
    from src.model.model_tf import create_multimodal_model
    from src.model.train import train_model
    from utils.plotting import plot_training_history
    import csv
    
    logger.info("=" * 60)
    logger.info("Stage 3: Model Training")
    logger.info("=" * 60)
    logger.info(f"Configuration:")
    logger.info(f"  Batch size: {config.batch_size}")
    logger.info(f"  Epochs: {config.epochs}")
    logger.info(f"  Learning rate: {config.learning_rate}")
    logger.info(f"  Validation split: {config.validation_split}")
    logger.info(f"  Data sample: {config.data_sample}")
    
    # Load features
    if not os.path.exists(config.features_path):
        raise FileNotFoundError(f"Features not found at {config.features_path}. Run extract_features stage first.")
    
    features_dict, norm_params = load_features(config.features_path)
    
    # Extract data from features dict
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
        logger.info(f"Data sampling: Using {sample_size}/{num_samples} samples ({config.data_sample*100:.0f}%)")
    
    # Calculate actual number of classes from data
    num_classes = len(np.unique(labels))
    logger.info(f"Training with {num_classes} classes")
    
    # Build model
    logger.info("Building multimodal model...")
    model = create_multimodal_model(
        finger_shape=config.fingerprint_shape,
        iris_shape=config.iris_shape,
        num_classes=num_classes,
        learning_rate=config.learning_rate
    )
    
    # Train model
    logger.info(f"Training model for {config.epochs} epochs...")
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
    
    # Save model
    model_dir = os.path.dirname(os.path.join(os.path.dirname(config.features_path), '..', 'models'))
    model_path = os.path.join('models', 'multimodal_model.h5')
    os.makedirs('models', exist_ok=True)
    model.save(model_path)
    logger.info(f"Model saved to {model_path}")
    
    # Save training metrics
    os.makedirs('reports', exist_ok=True)
    metrics = {
        'final_loss': float(history.history['loss'][-1]),
        'final_accuracy': float(history.history['accuracy'][-1]),
        'final_val_loss': float(history.history.get('val_loss', [0])[-1]),
        'final_val_accuracy': float(history.history.get('val_accuracy', [0])[-1]),
        'epochs_trained': len(history.history['loss']),
        'num_classes': num_classes,
        'num_samples': len(labels)
    }
    with open('reports/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    logger.info("Training metrics saved to reports/metrics.json")
    
    # Save training history CSV for DVC plots
    with open('reports/training_history.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        headers = ['epoch', 'loss', 'accuracy']
        if 'val_loss' in history.history:
            headers.extend(['val_loss', 'val_accuracy'])
        writer.writerow(headers)
        
        for i in range(len(history.history['loss'])):
            row = [i + 1, history.history['loss'][i], history.history['accuracy'][i]]
            if 'val_loss' in history.history:
                row.extend([history.history['val_loss'][i], history.history['val_accuracy'][i]])
            writer.writerow(row)
    logger.info("Training history saved to reports/training_history.csv")
    
    # Save training history plot
    os.makedirs(config.figures_path, exist_ok=True)
    plot_path = os.path.join(config.figures_path, 'training_history.png')
    plot_training_history(history, save_path=plot_path)
    logger.info(f"Training history plot saved to {plot_path}")
    
    logger.info("Model training complete!")
    return model, history


# ============================================================================
# Stage 4: Model Evaluation
# ============================================================================

def run_evaluate(config: BiometricConfig) -> dict:
    """
    Evaluate the trained model.
    
    Args:
        config: BiometricConfig instance
        
    Returns:
        Dictionary containing evaluation metrics
    """
    from src.model.evaluate import run_full_evaluation
    
    logger.info("=" * 60)
    logger.info("Stage 4: Model Evaluation")
    logger.info("=" * 60)
    
    model_path = 'models/multimodal_model.h5'
    
    evaluation_metrics = run_full_evaluation(
        model_path=model_path,
        features_path=config.features_path,
        output_dir='reports',
        data_sample=config.data_sample
    )
    
    return evaluation_metrics


# ============================================================================
# Main Entry Point
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Entry point for multimodal biometric recognition pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--stage",
        type=str,
        required=True,
        choices=["process_data", "extract_features", "train", "evaluate"],
        help="Pipeline stage to run",
    )
    parser.add_argument(
        "--env",
        type=str,
        default="",
        help="Environment to use for parameter overrides (dev, staging, prod)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Training batch size"
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Learning rate for optimizer"
    )

    args = parser.parse_args()
    
    # Treat empty string as None for environment
    env = args.env if args.env else None
    
    # Build config with environment and CLI overrides
    config = get_config_with_env_overrides(
        environment=env,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate
    )
    
    logger.info(f"Running stage: {args.stage}")
    if env:
        logger.info(f"Environment: {env}")

    if args.stage == "process_data":
        run_process_data(config)

    elif args.stage == "extract_features":
        run_extract_features(config)

    elif args.stage == "train":
        run_train(config)

    elif args.stage == "evaluate":
        run_evaluate(config)

    else:
        logger.error(f"Unknown stage: {args.stage}")
        sys.exit(1)
    
    logger.info("Stage completed successfully!")


if __name__ == "__main__":
    main()
