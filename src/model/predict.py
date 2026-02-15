"""
Prediction utilities for multimodal biometric recognition model.
Handles preprocessing and inference for fingerprint and iris inputs.
"""
import os
import numpy as np
import tensorflow as tf
from typing import Dict, List, Tuple, Optional
import pickle


class BiometricPredictor:
    """
    Predictor class for multimodal biometric recognition.
    Loads model and normalization parameters for inference.
    """
    
    def __init__(
        self, 
        model_path: str, 
        normalization_params_path: Optional[str] = None
    ):
        """
        Initialize the predictor.
        
        Args:
            model_path: Path to the saved Keras model (.h5 or SavedModel)
            normalization_params_path: Path to saved normalization parameters
        """
        self.model = tf.keras.models.load_model(model_path)
        self.normalization_params = None
        
        if normalization_params_path and os.path.exists(normalization_params_path):
            with open(normalization_params_path, 'rb') as f:
                self.normalization_params = pickle.load(f)
    
    def preprocess_image(
        self, 
        image: np.ndarray, 
        target_size: Tuple[int, int],
        normalize: bool = True
    ) -> np.ndarray:
        """
        Preprocess a single image for inference.
        
        Args:
            image: Input image array
            target_size: Target (height, width)
            normalize: Whether to apply normalization
        
        Returns:
            Preprocessed image array
        """
        # Resize if needed
        if image.shape[:2] != target_size:
            image = tf.image.resize(image, target_size).numpy()
        
        # Normalize to [0, 1] range
        if normalize and image.max() > 1.0:
            image = image / 255.0
        
        return image.astype(np.float32)
    
    def predict(
        self,
        fingerprint: np.ndarray,
        left_iris: np.ndarray,
        right_iris: np.ndarray,
        fingerprint_size: Tuple[int, int] = (96, 96),
        iris_size: Tuple[int, int] = (64, 64)
    ) -> Dict:
        """
        Make a prediction using all three biometric modalities.
        
        Args:
            fingerprint: Fingerprint image array
            left_iris: Left iris image array
            right_iris: Right iris image array
            fingerprint_size: Expected fingerprint dimensions
            iris_size: Expected iris dimensions
        
        Returns:
            Dictionary containing prediction results
        """
        # Preprocess inputs
        fingerprint_processed = self.preprocess_image(fingerprint, fingerprint_size)
        left_iris_processed = self.preprocess_image(left_iris, iris_size)
        right_iris_processed = self.preprocess_image(right_iris, iris_size)
        
        # Add batch dimension
        fingerprint_batch = np.expand_dims(fingerprint_processed, axis=0)
        left_iris_batch = np.expand_dims(left_iris_processed, axis=0)
        right_iris_batch = np.expand_dims(right_iris_processed, axis=0)
        
        # Run inference
        predictions = self.model.predict(
            [fingerprint_batch, left_iris_batch, right_iris_batch],
            verbose=0
        )
        
        # Get predicted class and confidence
        predicted_class = int(np.argmax(predictions[0]))
        confidence = float(np.max(predictions[0]))
        
        return {
            "predicted_class": predicted_class,
            "confidence": confidence,
            "probabilities": predictions[0].tolist()
        }
    
    def predict_batch(
        self,
        fingerprints: List[np.ndarray],
        left_irises: List[np.ndarray],
        right_irises: List[np.ndarray],
        fingerprint_size: Tuple[int, int] = (96, 96),
        iris_size: Tuple[int, int] = (64, 64)
    ) -> List[Dict]:
        """
        Make predictions for a batch of inputs.
        
        Args:
            fingerprints: List of fingerprint images
            left_irises: List of left iris images
            right_irises: List of right iris images
            fingerprint_size: Expected fingerprint dimensions
            iris_size: Expected iris dimensions
        
        Returns:
            List of prediction dictionaries
        """
        # Preprocess all inputs
        fingerprints_processed = np.array([
            self.preprocess_image(fp, fingerprint_size) for fp in fingerprints
        ])
        left_irises_processed = np.array([
            self.preprocess_image(li, iris_size) for li in left_irises
        ])
        right_irises_processed = np.array([
            self.preprocess_image(ri, iris_size) for ri in right_irises
        ])
        
        # Run batch inference
        predictions = self.model.predict(
            [fingerprints_processed, left_irises_processed, right_irises_processed],
            verbose=0
        )
        
        # Format results
        results = []
        for i, pred in enumerate(predictions):
            results.append({
                "predicted_class": int(np.argmax(pred)),
                "confidence": float(np.max(pred)),
                "probabilities": pred.tolist()
            })
        
        return results


def load_predictor(model_path: str = "models/multimodal_model.h5") -> BiometricPredictor:
    """
    Factory function to create a predictor instance.
    
    Args:
        model_path: Path to the saved model
    
    Returns:
        BiometricPredictor instance
    """
    return BiometricPredictor(model_path)
