"""
Data loading and basic preprocessing utilities for biometric recognition.
Handles: raw data loading, resizing, and saving processed data.
"""
import os
import pickle
import numpy as np
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tqdm import tqdm

from utils import get_logger, load_params
logger = get_logger(__name__)
# ============================================================================
# Data Persistence Functions
# ============================================================================

def save_data(filepath, data_dict):
    """
    Save processed data arrays to disk.
    
    Args:
        filepath: Path to save the processed data (e.g., data/processed/biometric_data.pkl)
        data_dict: Dictionary containing processed arrays
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'wb') as f:
        pickle.dump(data_dict, f)
    logger.info('Processed data saved to %s', filepath)


def load_data(filepath):
    """
    Load processed data arrays from disk.
    
    Args:
        filepath: Path to the saved processed data
    
    Returns:
        Dictionary containing processed arrays
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Processed data file not found: {filepath}")
    
    with open(filepath, 'rb') as f:
        data_dict = pickle.load(f)
    
    print(f"Processed data loaded from: {filepath}")
    return data_dict


# ============================================================================
# Image Loading Functions
# ============================================================================

def load_image(person_path, modality, size, grayscale=False):
    """
    Load and preprocess a single image for a given modality.
    
    Args:
        person_path: Path to person's directory
        modality: 'Fingerprint', 'left', or 'right'
        size: Target image dimensions (height, width)
        grayscale: Whether to load as grayscale
    
    Returns:
        Preprocessed image array or None if not found
    """
    modality_path = os.path.join(person_path, modality)
    if not os.path.exists(modality_path):
        return None
    
    # Find first available BMP image in directory
    files = [f for f in os.listdir(modality_path) if f.endswith(('.bmp', '.BMP'))]
    if not files:
        return None
    
    # Load image with specified color mode
    color_mode = 'grayscale' if grayscale else 'rgb'
    img = load_img(
        os.path.join(modality_path, files[0]),
        color_mode=color_mode,
        target_size=size
    )
    return img_to_array(img)


def load_all_data(base_path, num_people, fingerprint_shape, iris_shape):
    """
    Load all biometric data from raw dataset.
    
    Args:
        base_path: Root directory of dataset
        num_people: Number of individuals to load
        fingerprint_shape: Shape of fingerprint images (H, W, C)
        iris_shape: Shape of iris images (H, W, C)
    
    Returns:
        Tuple of (fingerprint_data, left_iris_data, right_iris_data, labels)
    """
    finger_images, left_iris_images, right_iris_images, labels = [], [], [], []
    
    if not os.path.exists(base_path):
        raise FileNotFoundError(f"Dataset path does not exist: {base_path}")
    
    print("Loading data...")
    for person_id in tqdm(range(1, num_people + 1), desc="Processing persons"):
        person_path = os.path.join(base_path, str(person_id))
        if not os.path.exists(person_path):
            print(f"Warning: Directory for person {person_id} does not exist. Skipping.")
            continue
        
        # Load fingerprint image
        finger_img = load_image(person_path, 'Fingerprint', fingerprint_shape[:2], grayscale=False)
        if finger_img is None:
            print(f"Warning: No fingerprint image for person {person_id}. Skipping.")
            continue
        
        # Load iris images
        left_img = load_image(person_path, 'left', iris_shape[:2], grayscale=True)
        right_img = load_image(person_path, 'right', iris_shape[:2], grayscale=True)
        if left_img is None or right_img is None:
            print(f"Warning: Missing iris images for person {person_id}. Skipping.")
            continue
        
        # Store collected data
        finger_images.append(finger_img)
        left_iris_images.append(left_img)
        right_iris_images.append(right_img)
        labels.append(person_id - 1)  # Zero-based indexing
    
    if len(labels) == 0:
        raise ValueError("No data was loaded. Check your dataset path or file structure.")
    
    return np.array(finger_images), np.array(left_iris_images), np.array(right_iris_images), np.array(labels)


def load_and_save_data(base_path, output_path, num_people, fingerprint_shape, iris_shape):
    """
    Load raw data and save processed data to disk.
    
    Args:
        base_path: Root directory of raw dataset
        output_path: Path to save processed data (e.g., data/processed/biometric_data.pkl)
        num_people: Number of individuals to load
        fingerprint_shape: Shape of fingerprint images (H, W, C)
        iris_shape: Shape of iris images (H, W, C)
    
    Returns:
        Dictionary containing processed data
    """
    # Load raw data
    fingerprints, left_iris, right_iris, labels = load_all_data(
        base_path, num_people, fingerprint_shape, iris_shape
    )
    
    # Prepare data dictionary
    data_dict = {
        'fingerprints': fingerprints,
        'left_iris': left_iris,
        'right_iris': right_iris,
        'labels': labels
    }
    
    # Save processed data
    save_data(output_path, data_dict)
    
    print(f"Data shapes - Fingerprints: {fingerprints.shape}, "
          f"Left Iris: {left_iris.shape}, Right Iris: {right_iris.shape}")
    print(f"Number of samples: {len(labels)}")
    
    return data_dict
