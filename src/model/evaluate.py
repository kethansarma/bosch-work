"""
Model evaluation utilities for multimodal biometric recognition.
"""
import os
import json
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from utils.logger import get_logger

logger = get_logger(__name__)


def evaluate_model(
    model: tf.keras.Model,
    finger_data: np.ndarray,
    left_iris_data: np.ndarray,
    right_iris_data: np.ndarray,
    labels: np.ndarray
) -> dict:
    """
    Evaluate the trained multimodal model.
    
    Args:
        model: Trained Keras model
        finger_data: Fingerprint feature array
        left_iris_data: Left iris feature array
        right_iris_data: Right iris feature array
        labels: Label array
    
    Returns:
        Dictionary containing evaluation metrics
    """
    # Remap labels to contiguous range
    unique_labels = np.unique(labels)
    label_mapping = {old: new for new, old in enumerate(unique_labels)}
    remapped_labels = np.array([label_mapping[label] for label in labels])
    num_classes = len(unique_labels)
    
    # Convert to categorical
    y_true = tf.keras.utils.to_categorical(remapped_labels, num_classes)
    
    # Evaluate
    logger.info("Evaluating model...")
    loss, accuracy = model.evaluate(
        [finger_data, left_iris_data, right_iris_data],
        y_true,
        verbose=1
    )
    
    # Get predictions
    y_pred_proba = model.predict([finger_data, left_iris_data, right_iris_data])
    y_pred = np.argmax(y_pred_proba, axis=1)
    
    # Calculate metrics
    evaluation_metrics = {
        'loss': float(loss),
        'accuracy': float(accuracy),
        'num_samples': len(labels),
        'num_classes': num_classes,
        'y_true': remapped_labels,
        'y_pred': y_pred
    }
    
    return evaluation_metrics


def save_evaluation_results(
    evaluation_metrics: dict,
    output_dir: str = 'reports'
) -> None:
    """
    Save evaluation metrics and confusion matrix.
    
    Args:
        evaluation_metrics: Dictionary from evaluate_model()
        output_dir: Directory to save results
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Extract predictions for confusion matrix
    y_true = evaluation_metrics.pop('y_true')
    y_pred = evaluation_metrics.pop('y_pred')
    
    # Save evaluation metrics JSON
    metrics_path = os.path.join(output_dir, 'evaluation_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(evaluation_metrics, f, indent=2)
    logger.info(f"Evaluation metrics saved to {metrics_path}")
    
    # Generate and save confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    cm_path = os.path.join(output_dir, 'confusion_matrix.png')
    plt.savefig(cm_path, dpi=150)
    plt.close()
    logger.info(f"Confusion matrix saved to {cm_path}")


def run_full_evaluation(
    model_path: str,
    features_path: str,
    output_dir: str = 'reports',
    data_sample: float = 1.0
) -> dict:
    """
    Run complete evaluation pipeline.
    
    Args:
        model_path: Path to trained model (.h5 file)
        features_path: Path to features pickle file
        output_dir: Directory to save results
        data_sample: Fraction of data to use (should match training)
        
    Returns:
        Dictionary containing evaluation metrics
    """
    from src.features.feature_extractor import load_features
    
    logger.info("=" * 60)
    logger.info("Model Evaluation")
    logger.info("=" * 60)
    
    # Load model
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")
    
    model = tf.keras.models.load_model(model_path)
    logger.info(f"Model loaded from {model_path}")
    
    # Get model's expected number of classes from output layer
    model_num_classes = model.output_shape[-1]
    logger.info(f"Model expects {model_num_classes} classes")
    
    # Load features
    if not os.path.exists(features_path):
        raise FileNotFoundError(f"Features not found at {features_path}")
    
    features_dict, norm_params = load_features(features_path)
    
    # Extract data
    finger_data = features_dict['fingerprints']
    left_iris = features_dict['left_iris']
    right_iris = features_dict['right_iris']
    labels = features_dict['labels']
    
    # Apply same data sampling as training to match classes
    if data_sample < 1.0:
        num_samples = len(labels)
        sample_size = int(num_samples * data_sample)
        # Use same random seed as training for reproducibility
        np.random.seed(42)
        indices = np.random.choice(num_samples, sample_size, replace=False)
        finger_data = finger_data[indices]
        left_iris = left_iris[indices]
        right_iris = right_iris[indices]
        labels = labels[indices]
        logger.info(f"Data sampling: Using {sample_size}/{num_samples} samples ({data_sample*100:.0f}%)")
    
    # Verify class count matches model
    unique_labels = np.unique(labels)
    data_num_classes = len(unique_labels)
    
    if data_num_classes != model_num_classes:
        logger.warning(f"Class mismatch: data has {data_num_classes} classes, model expects {model_num_classes}")
        logger.info("Filtering data to match model's classes...")
        # Filter to only include classes the model was trained on
        # This happens when data_sample creates a subset of classes
        valid_classes = unique_labels[:model_num_classes]
        mask = np.isin(labels, valid_classes)
        finger_data = finger_data[mask]
        left_iris = left_iris[mask]
        right_iris = right_iris[mask]
        labels = labels[mask]
        logger.info(f"Filtered to {len(labels)} samples with {model_num_classes} classes")
    
    # Evaluate model
    evaluation_metrics = evaluate_model(
        model=model,
        finger_data=finger_data,
        left_iris_data=left_iris,
        right_iris_data=right_iris,
        labels=labels
    )
    
    # Save results
    save_evaluation_results(evaluation_metrics.copy(), output_dir)
    
    logger.info(f"Evaluation Results:")
    logger.info(f"  Loss: {evaluation_metrics['loss']:.4f}")
    logger.info(f"  Accuracy: {evaluation_metrics['accuracy']:.4f}")
    logger.info("Model evaluation complete!")
    
    return evaluation_metrics
