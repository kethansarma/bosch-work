"""
Feature extraction and normalization for biometric recognition.
Takes processed data from src/data and prepares features for training.
"""
import os
import pickle
import numpy as np


# ============================================================================
# Normalization Functions
# ============================================================================

def normalize_minmax(data, feature_range=(0, 1)):
    """
    Normalize data using min-max scaling.
    
    Args:
        data: Input array to normalize
        feature_range: Tuple of (min, max) for output range
    
    Returns:
        Normalized array and normalization parameters (min_val, max_val)
    """
    min_val = np.min(data)
    max_val = np.max(data)
    
    if max_val - min_val == 0:
        return data, (min_val, max_val)
    
    scale = feature_range[1] - feature_range[0]
    normalized = (data - min_val) / (max_val - min_val) * scale + feature_range[0]
    
    return normalized, (min_val, max_val)


def normalize_standardize(data):
    """
    Standardize data to zero mean and unit variance.
    
    Args:
        data: Input array to standardize
    
    Returns:
        Standardized array and normalization parameters (mean, std)
    """
    mean = np.mean(data)
    std = np.std(data)
    
    if std == 0:
        return data, (mean, std)
    
    standardized = (data - mean) / std
    return standardized, (mean, std)


def normalize_per_channel(data, method='minmax'):
    """
    Normalize data per channel for multi-channel images.
    
    Args:
        data: Input array of shape (N, H, W, C)
        method: 'minmax' or 'standardize'
    
    Returns:
        Normalized array and list of parameters per channel
    """
    if len(data.shape) != 4:
        raise ValueError("Expected 4D array (N, H, W, C)")
    
    num_channels = data.shape[-1]
    normalized = np.zeros_like(data, dtype=np.float32)
    params = []
    
    for c in range(num_channels):
        channel_data = data[..., c]
        if method == 'minmax':
            normalized[..., c], channel_params = normalize_minmax(channel_data)
        else:
            normalized[..., c], channel_params = normalize_standardize(channel_data)
        params.append(channel_params)
    
    return normalized, params


def apply_normalization(data, params, method='minmax'):
    """
    Apply saved normalization parameters to new data (for inference).
    
    Args:
        data: Input array to normalize
        params: Normalization parameters (from training data)
        method: 'minmax' or 'standardize'
    
    Returns:
        Normalized array
    """
    if method == 'minmax':
        min_val, max_val = params
        if max_val - min_val == 0:
            return data
        return (data - min_val) / (max_val - min_val)
    else:
        mean, std = params
        if std == 0:
            return data
        return (data - mean) / std


# ============================================================================
# Feature Persistence Functions
# ============================================================================

def save_features(filepath, features_dict, normalization_params):
    """
    Save extracted features and normalization parameters to disk.
    
    Args:
        filepath: Path to save features (e.g., features/training_features.pkl)
        features_dict: Dictionary containing normalized feature arrays
        normalization_params: Dictionary of normalization parameters for inference
    """
    save_data = {
        'features': features_dict,
        'normalization_params': normalization_params
    }
    
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'wb') as f:
        pickle.dump(save_data, f)
    print(f"Features saved to: {filepath}")


def load_features(filepath):
    """
    Load extracted features and normalization parameters from disk.
    
    Args:
        filepath: Path to the saved features file
    
    Returns:
        Tuple of (features_dict, normalization_params)
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Features file not found: {filepath}")
    
    with open(filepath, 'rb') as f:
        save_data = pickle.load(f)
    
    print(f"Features loaded from: {filepath}")
    return save_data['features'], save_data['normalization_params']


# ============================================================================
# Feature Extraction Pipeline
# ============================================================================

def extract_features(data_dict, normalization_method='minmax'):
    """
    Extract and normalize features from processed data for training.
    
    Args:
        data_dict: Dictionary from load_data() containing:
            - 'fingerprints': array of fingerprint images
            - 'left_iris': array of left iris images
            - 'right_iris': array of right iris images
            - 'labels': array of person labels
        normalization_method: 'minmax' or 'standardize'
    
    Returns:
        Tuple of (features_dict, normalization_params)
    """
    fingerprints = data_dict['fingerprints']
    left_iris = data_dict['left_iris']
    right_iris = data_dict['right_iris']
    labels = data_dict['labels']
    
    print(f"Extracting features using {normalization_method} normalization...")
    
    # Normalize each modality
    fingerprints_norm, finger_params = normalize_per_channel(fingerprints, method=normalization_method)
    left_iris_norm, left_params = normalize_per_channel(left_iris, method=normalization_method)
    right_iris_norm, right_params = normalize_per_channel(right_iris, method=normalization_method)
    
    # Store normalization parameters for inference
    normalization_params = {
        'method': normalization_method,
        'fingerprint': finger_params,
        'left_iris': left_params,
        'right_iris': right_params
    }
    
    # Prepare features dictionary
    features_dict = {
        'fingerprints': fingerprints_norm,
        'left_iris': left_iris_norm,
        'right_iris': right_iris_norm,
        'labels': labels
    }
    
    print(f"Feature shapes - Fingerprints: {fingerprints_norm.shape}, "
          f"Left Iris: {left_iris_norm.shape}, Right Iris: {right_iris_norm.shape}")
    print(f"Number of samples: {len(labels)}")
    
    return features_dict, normalization_params


def extract_and_save_features(data_dict, output_path, normalization_method='minmax'):
    """
    Extract features from processed data and save to disk.
    
    Args:
        data_dict: Dictionary from load_data()
        output_path: Path to save features (e.g., features/training_features.pkl)
        normalization_method: 'minmax' or 'standardize'
    
    Returns:
        Tuple of (features_dict, normalization_params)
    """
    features_dict, normalization_params = extract_features(data_dict, normalization_method)
    save_features(output_path, features_dict, normalization_params)
    return features_dict, normalization_params
