from dataclasses import dataclass, field
from typing import List, Dict

from pathlib import Path

from dotenv import load_dotenv

# Load environment variables from .env file if it exists
load_dotenv()

def _load_training_params():
    """Load training parameters from params.yaml."""
    from utils import load_params
    try:
        params = load_params()
        return params.get('train', {})
    except Exception:
        return {}
@dataclass
class BiometricConfig:
    """Configuration for biometric recognition model."""
    # Data paths
    base_path: str = None
    data_path: str = None
    features_path: str = None
    figures_path: str = None
    params_path: str = None
    
    # Dataset parameters
    num_people: int = 45
    fingerprint_shape: tuple = (128, 128, 3)  # RGB
    iris_shape: tuple = (64, 64, 1)  # Grayscale
    normalization_method: str = 'minmax'
    
    # Training parameters
    batch_size: int = field(default=64)
    epochs: int = field(default=50)
    learning_rate: float = field(default=0.001)
    validation_split: float = field(default=0)
    data_sample: float = field(default=1.0)
    
    
    def __post_init__(self):
        # Load training parameters from params.yaml
        train_params = _load_training_params()
        self.batch_size = train_params.get("batch_size", self.batch_size)
        self.epochs = train_params.get("epochs", self.epochs)
        self.learning_rate = train_params.get("learning_rate", self.learning_rate)
        self.validation_split = train_params.get("validation_split", self.validation_split)
        self.data_sample = train_params.get("data_sample", self.data_sample)
        
        # Set default paths based on PROJ_ROOT if not provided
        proj_root = Path(__file__).resolve().parents[1]
        
        if self.base_path is None:
            self.base_path = str(proj_root / "data" / "raw")
        if self.data_path is None:
            self.data_path = str(proj_root / "data" / "processed" / "biometric_data.pkl")
        if self.features_path is None:
            self.features_path = str(proj_root / "features" / "training_features.pkl")
        if self.figures_path is None:
            self.figures_path = str(proj_root / "reports" / "figures")
        if self.params_path is None:
            self.params_path = str(proj_root / "params.yaml")