"""
TensorFlow training utilities for multimodal biometric recognition.
"""
import numpy as np
import tensorflow as tf
from typing import Tuple


def train_model(
    model: tf.keras.Model,
    finger_data: np.ndarray,
    left_iris_data: np.ndarray,
    right_iris_data: np.ndarray,
    labels: np.ndarray,
    epochs: int = 50,
    batch_size: int = 8,
    validation_split: float = 0.2
) -> tf.keras.callbacks.History:
    """
    Train the multimodal biometric model.
    
    Args:
        model: Compiled Keras model
        finger_data: Fingerprint feature array
        left_iris_data: Left iris feature array
        right_iris_data: Right iris feature array
        labels: Label array
        epochs: Number of training epochs
        batch_size: Batch size for training
        validation_split: Fraction of data to use for validation
    
    Returns:
        Training history object
    """
    # Remap labels to contiguous range [0, num_unique_classes)
    unique_labels = np.unique(labels)
    label_mapping = {old: new for new, old in enumerate(unique_labels)}
    remapped_labels = np.array([label_mapping[label] for label in labels])
    
    num_classes = len(unique_labels)
    print(f"Number of unique classes: {num_classes}")
    print(f"Original label range: {labels.min()} - {labels.max()}")
    print(f"Remapped label range: {remapped_labels.min()} - {remapped_labels.max()}")
    
    # Convert labels to categorical
    y = tf.keras.utils.to_categorical(remapped_labels, num_classes)
    
    # Early stopping callback
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True
    )
    
    # Learning rate reduction callback
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-6
    )
    
    # Train the model
    history = model.fit(
        [finger_data, left_iris_data, right_iris_data],
        y,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        callbacks=[early_stopping, reduce_lr],
        verbose=1
    )
    
    return history


def evaluate_model(
    model: tf.keras.Model,
    fingerprint_features: np.ndarray,
    iris_features: np.ndarray,
    labels: np.ndarray
) -> Tuple[float, float]:
    """
    Evaluate the trained model.
    
    Args:
        model: Trained Keras model
        fingerprint_features: Fingerprint feature array
        iris_features: Iris feature array
        labels: Label array
    
    Returns:
        Tuple of (loss, accuracy)
    """
    # Remap labels to contiguous range
    unique_labels = np.unique(labels)
    label_mapping = {old: new for new, old in enumerate(unique_labels)}
    remapped_labels = np.array([label_mapping[label] for label in labels])
    
    num_classes = len(unique_labels)
    y = tf.keras.utils.to_categorical(remapped_labels, num_classes)
    
    loss, accuracy = model.evaluate(
        [fingerprint_features, iris_features],
        y,
        verbose=0
    )
    
    return loss, accuracy


def preprocess_data(finger_data: np.ndarray, left_iris_data: np.ndarray, right_iris_data: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Preprocess and normalize biometric data for training.
    
    Args:
        finger_data: Raw fingerprint image data
        left_iris_data: Raw left iris image data
        right_iris_data: Raw right iris image data
    
    Returns:
        Tuple of normalized (fingerprint_data, left_iris_data, right_iris_data)
    """
    # Convert and normalize fingerprint data
    if finger_data.shape[-1] == 1:  # If grayscale
        finger_data_rgb = np.repeat(finger_data, 3, axis=-1) / 255.0
    else:
        finger_data_rgb = finger_data / 255.0
    
    # Normalize iris data
    left_iris_normalized = left_iris_data / 255.0
    right_iris_normalized = right_iris_data / 255.0
    
    return finger_data_rgb, left_iris_normalized, right_iris_normalized
