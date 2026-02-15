"""Feature extraction module for biometric recognition."""
from .feature_extractor import (
    extract_features,
    extract_and_save_features,
    normalize_minmax,
    normalize_standardize,
    normalize_per_channel,
    apply_normalization,
    save_features,
    load_features,
)

__all__ = [
    'extract_features',
    'extract_and_save_features',
    'normalize_minmax',
    'normalize_standardize',
    'normalize_per_channel',
    'apply_normalization',
    'save_features',
    'load_features',
]
