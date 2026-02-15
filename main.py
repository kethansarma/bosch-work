"""
Main entrypoint for the biometric recognition training pipeline.
Usage:
    python3 main.py                    # Run with default config from params.yaml
    python3 main.py --env dev          # Run with dev environment overrides
    python3 main.py --epochs 100       # Override specific parameters
"""
import argparse

from config import BiometricConfig
from pipelines.training import run_training_pipeline
from utils import get_logger, load_params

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


def main():
    """Main entrypoint for the training pipeline."""
    parser = argparse.ArgumentParser(
        description="Biometric Recognition Training Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--env", 
        type=str, 
        default=None,
        choices=["dev", "staging", "prod"],
        help="Environment to use for parameter overrides"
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
    
    # Build config with environment and CLI overrides
    config = get_config_with_env_overrides(
        environment=args.env,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate
    )
    
    # Run the training pipeline
    model, history = run_training_pipeline(config)
    
    return model, history


if __name__ == "__main__":
    main()
