"""
Data validation and contract checking for the biometric recognition pipeline.
"""
import os
import sys
import json
import pickle
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, Any, Optional
from dataclasses import dataclass
import time

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config.config import BiometricConfig


@dataclass
class ValidationResult:
    """Container for validation results."""
    passed: bool
    message: str
    details: Optional[Dict] = None


# =============================================================================
# Data Quality Validation
# =============================================================================

def validate_data_shape(data: np.ndarray, expected_shape: Tuple, name: str) -> ValidationResult:
    """Validate that data has expected shape (ignoring batch dimension)."""
    actual_shape = data.shape[1:]  # Ignore batch dimension
    
    if actual_shape != expected_shape:
        return ValidationResult(
            passed=False,
            message=f"{name} shape mismatch: expected {expected_shape}, got {actual_shape}"
        )
    return ValidationResult(passed=True, message=f"{name} shape valid")


def validate_data_range(data: np.ndarray, min_val: float, max_val: float, name: str) -> ValidationResult:
    """Validate that data falls within expected range."""
    actual_min, actual_max = data.min(), data.max()
    
    if actual_min < min_val or actual_max > max_val:
        return ValidationResult(
            passed=False,
            message=f"{name} range invalid: [{actual_min:.4f}, {actual_max:.4f}], expected [{min_val}, {max_val}]",
            details={"actual_min": float(actual_min), "actual_max": float(actual_max)}
        )
    return ValidationResult(passed=True, message=f"{name} range valid")


def validate_no_nan(data: np.ndarray, name: str) -> ValidationResult:
    """Check for NaN values in data."""
    nan_count = np.isnan(data).sum()
    
    if nan_count > 0:
        return ValidationResult(
            passed=False,
            message=f"{name} contains {nan_count} NaN values",
            details={"nan_count": int(nan_count)}
        )
    return ValidationResult(passed=True, message=f"{name} has no NaN values")


def validate_no_inf(data: np.ndarray, name: str) -> ValidationResult:
    """Check for infinite values in data."""
    inf_count = np.isinf(data).sum()
    
    if inf_count > 0:
        return ValidationResult(
            passed=False,
            message=f"{name} contains {inf_count} infinite values",
            details={"inf_count": int(inf_count)}
        )
    return ValidationResult(passed=True, message=f"{name} has no infinite values")


def validate_class_balance(labels: np.ndarray, max_imbalance_ratio: float = 10.0) -> ValidationResult:
    """Check that classes are reasonably balanced."""
    unique, counts = np.unique(labels, return_counts=True)
    min_count, max_count = counts.min(), counts.max()
    ratio = max_count / min_count if min_count > 0 else float('inf')
    
    if ratio > max_imbalance_ratio:
        return ValidationResult(
            passed=False,
            message=f"Class imbalance too high: ratio {ratio:.2f} > {max_imbalance_ratio}",
            details={"min_samples": int(min_count), "max_samples": int(max_count), "ratio": float(ratio)}
        )
    return ValidationResult(
        passed=True,
        message=f"Class balance acceptable (ratio: {ratio:.2f})",
        details={"num_classes": len(unique), "min_samples": int(min_count), "max_samples": int(max_count)}
    )


def validate_minimum_samples(labels: np.ndarray, min_samples_per_class: int = 2) -> ValidationResult:
    """Ensure each class has minimum number of samples."""
    unique, counts = np.unique(labels, return_counts=True)
    insufficient = [(int(c), int(cnt)) for c, cnt in zip(unique, counts) if cnt < min_samples_per_class]
    
    if insufficient:
        return ValidationResult(
            passed=False,
            message=f"{len(insufficient)} classes have fewer than {min_samples_per_class} samples",
            details={"insufficient_classes": insufficient}
        )
    return ValidationResult(passed=True, message=f"All classes have >= {min_samples_per_class} samples")


def run_validation(env: str) -> bool:
    """
    Run all data validation checks for a given environment.
    
    Args:
        env: Environment name (dev, staging, preprod, prod)
    
    Returns:
        bool: True if all validations pass
    """
    print(f"\n{'='*50}")
    print(f"Running Data Validation for: {env}")
    print('='*50)
    
    config = BiometricConfig()
    all_passed = True
    
    # Load features if available
    if not os.path.exists(config.features_path):
        print(f"⚠ Features file not found: {config.features_path}")
        print("  Skipping feature validation (run feature extraction first)")
        return True  # Not a failure, just not ready yet
    
    try:
        with open(config.features_path, 'rb') as f:
            features_data = pickle.load(f)
        
        features_dict = features_data.get('features', features_data)
        
        fingerprints = features_dict.get('fingerprints')
        left_iris = features_dict.get('left_iris')
        right_iris = features_dict.get('right_iris')
        labels = features_dict.get('labels')
        
    except Exception as e:
        print(f"✗ Failed to load features: {e}")
        return False
    
    # Define validation checks
    validations = []
    
    if fingerprints is not None:
        validations.extend([
            ("Fingerprint Shape", lambda: validate_data_shape(fingerprints, config.fingerprint_shape, "Fingerprints")),
            ("Fingerprint Range", lambda: validate_data_range(fingerprints, 0.0, 1.0, "Fingerprints")),
            ("Fingerprint NaN", lambda: validate_no_nan(fingerprints, "Fingerprints")),
            ("Fingerprint Inf", lambda: validate_no_inf(fingerprints, "Fingerprints")),
        ])
    
    if left_iris is not None:
        validations.extend([
            ("Left Iris Shape", lambda: validate_data_shape(left_iris, config.iris_shape, "Left Iris")),
            ("Left Iris Range", lambda: validate_data_range(left_iris, 0.0, 1.0, "Left Iris")),
            ("Left Iris NaN", lambda: validate_no_nan(left_iris, "Left Iris")),
        ])
    
    if right_iris is not None:
        validations.extend([
            ("Right Iris Shape", lambda: validate_data_shape(right_iris, config.iris_shape, "Right Iris")),
            ("Right Iris Range", lambda: validate_data_range(right_iris, 0.0, 1.0, "Right Iris")),
            ("Right Iris NaN", lambda: validate_no_nan(right_iris, "Right Iris")),
        ])
    
    if labels is not None:
        validations.extend([
            ("Class Balance", lambda: validate_class_balance(labels)),
            ("Minimum Samples", lambda: validate_minimum_samples(labels)),
        ])
    
    # Run all validations
    for name, check_fn in validations:
        try:
            result = check_fn()
            status = "✓" if result.passed else "✗"
            print(f"  {status} {name}: {result.message}")
            all_passed = all_passed and result.passed
        except Exception as e:
            print(f"  ✗ {name}: ERROR - {e}")
            all_passed = False
    
    return all_passed


# =============================================================================
# Contract Validation
# =============================================================================

def validate_data_contract() -> ValidationResult:
    """
    Validate that processed data meets the expected contract.
    
    Contract:
    - Fingerprints: (N, H, W, 3) float32, range [0, 1]
    - Iris images: (N, H, W, 1) float32, range [0, 1]
    - Labels: (N,) int, values in [0, num_classes)
    """
    config = BiometricConfig()
    
    if not os.path.exists(config.features_path):
        return ValidationResult(passed=False, message="Features file not found")
    
    try:
        with open(config.features_path, 'rb') as f:
            data = pickle.load(f)
        
        features = data.get('features', data)
        
        # Check required keys
        required_keys = ['fingerprints', 'left_iris', 'right_iris', 'labels']
        missing = [k for k in required_keys if k not in features]
        if missing:
            return ValidationResult(passed=False, message=f"Missing keys: {missing}")
        
        # Check dtypes
        for key in ['fingerprints', 'left_iris', 'right_iris']:
            if features[key].dtype != np.float32 and features[key].dtype != np.float64:
                return ValidationResult(
                    passed=False,
                    message=f"{key} has wrong dtype: {features[key].dtype}, expected float32/float64"
                )
        
        # Check consistent sample counts
        n_samples = len(features['labels'])
        for key in ['fingerprints', 'left_iris', 'right_iris']:
            if len(features[key]) != n_samples:
                return ValidationResult(
                    passed=False,
                    message=f"Sample count mismatch: {key} has {len(features[key])}, labels has {n_samples}"
                )
        
        return ValidationResult(
            passed=True,
            message="Data contract valid",
            details={"n_samples": n_samples, "n_classes": len(np.unique(features['labels']))}
        )
        
    except Exception as e:
        return ValidationResult(passed=False, message=f"Contract validation error: {e}")


def validate_model_contract() -> ValidationResult:
    """
    Validate that the model meets expected contract.
    
    Contract:
    - Input: 3 inputs (fingerprint, left_iris, right_iris)
    - Output: softmax probabilities, shape (batch, num_classes)
    - Model file exists and is loadable
    """
    config = BiometricConfig()
    model_path = Path(config.features_path).parent.parent / "models" / "multimodal_model.h5"
    
    if not model_path.exists():
        return ValidationResult(passed=False, message=f"Model file not found: {model_path}")
    
    try:
        # Lazy import to avoid loading TF unless needed
        import tensorflow as tf
        
        model = tf.keras.models.load_model(str(model_path))
        
        # Check inputs
        if len(model.inputs) != 3:
            return ValidationResult(
                passed=False,
                message=f"Model should have 3 inputs, has {len(model.inputs)}"
            )
        
        # Check output activation
        output_layer = model.layers[-1]
        if hasattr(output_layer, 'activation'):
            activation_name = output_layer.activation.__name__
            if activation_name != 'softmax':
                return ValidationResult(
                    passed=False,
                    message=f"Output activation should be softmax, got {activation_name}"
                )
        
        return ValidationResult(
            passed=True,
            message="Model contract valid",
            details={
                "input_shapes": [str(inp.shape) for inp in model.inputs],
                "output_shape": str(model.output.shape)
            }
        )
        
    except Exception as e:
        return ValidationResult(passed=False, message=f"Model contract error: {e}")


def validate_api_contract() -> ValidationResult:
    """
    Validate API contract (placeholder for API schema validation).
    
    Contract:
    - Request: multipart form with fingerprint + iris images
    - Response: JSON with predictions and confidence scores
    """
    # Check if API schema file exists
    schema_path = Path(__file__).resolve().parents[2] / "api" / "schema.json"
    
    if not schema_path.exists():
        # API schema is optional, return passed with warning
        return ValidationResult(
            passed=True,
            message="API schema not found (optional)",
            details={"schema_path": str(schema_path)}
        )
    
    try:
        with open(schema_path, 'r') as f:
            schema = json.load(f)
        
        # Basic schema validation
        required_fields = ['request', 'response']
        missing = [f for f in required_fields if f not in schema]
        
        if missing:
            return ValidationResult(passed=False, message=f"API schema missing fields: {missing}")
        
        return ValidationResult(passed=True, message="API contract valid")
        
    except Exception as e:
        return ValidationResult(passed=False, message=f"API contract error: {e}")


def validate_all_contracts() -> bool:
    """
    Run all contract validations.
    
    Returns:
        bool: True if all contracts are valid
    """
    print("\n" + "="*50)
    print("Running Contract Validation")
    print("="*50)
    
    contracts = [
        ("Data Contract", validate_data_contract),
        ("Model Contract", validate_model_contract),
        ("API Contract", validate_api_contract),
    ]
    
    all_passed = True
    
    for name, validate_fn in contracts:
        try:
            result = validate_fn()
            status = "✓" if result.passed else "✗"
            print(f"  {status} {name}: {result.message}")
            if result.details:
                for k, v in result.details.items():
                    print(f"      {k}: {v}")
            all_passed = all_passed and result.passed
        except Exception as e:
            print(f"  ✗ {name}: ERROR - {e}")
            all_passed = False
    
    return all_passed


# =============================================================================
# Performance Testing
# =============================================================================

def run_performance_tests(
    max_inference_time_ms: float = 100.0,
    max_memory_mb: float = 2048.0
) -> bool:
    """
    Run performance regression tests.
    
    Args:
        max_inference_time_ms: Maximum allowed inference time per sample
        max_memory_mb: Maximum allowed memory usage
    
    Returns:
        bool: True if all performance tests pass
    """
    print("\n" + "="*50)
    print("Running Performance Tests")
    print("="*50)
    
    config = BiometricConfig()
    all_passed = True
    
    # Check if model exists
    model_path = Path(config.features_path).parent.parent / "models" / "multimodal_model.h5"
    if not model_path.exists():
        print("  Model not found, skipping inference performance test")
        return True
    
    try:
        import tensorflow as tf
        
        # Measure model loading time
        start = time.time()
        model = tf.keras.models.load_model(str(model_path))
        load_time = (time.time() - start) * 1000
        print(f"  Model load time: {load_time:.2f}ms")
        
        # Create dummy batch for inference test
        batch_size = 10
        dummy_fingerprint = np.random.rand(batch_size, *config.fingerprint_shape).astype(np.float32)
        dummy_left_iris = np.random.rand(batch_size, *config.iris_shape).astype(np.float32)
        dummy_right_iris = np.random.rand(batch_size, *config.iris_shape).astype(np.float32)
        
        # Warm-up inference
        _ = model.predict([dummy_fingerprint, dummy_left_iris, dummy_right_iris], verbose=0)
        
        # Measure inference time
        num_iterations = 5
        times = []
        for _ in range(num_iterations):
            start = time.time()
            _ = model.predict([dummy_fingerprint, dummy_left_iris, dummy_right_iris], verbose=0)
            times.append((time.time() - start) * 1000 / batch_size)
        
        avg_inference_time = np.mean(times)
        print(f"  Average inference time: {avg_inference_time:.2f}ms/sample")
        
        if avg_inference_time > max_inference_time_ms:
            print(f"  ✗ Inference time exceeds limit ({max_inference_time_ms}ms)")
            all_passed = False
        else:
            print(f"  ✓ Inference time within limit")
        
        # Check memory usage (approximate)
        import psutil
        process = psutil.Process()
        memory_mb = process.memory_info().rss / (1024 * 1024)
        print(f"  Memory usage: {memory_mb:.2f}MB")
        
        if memory_mb > max_memory_mb:
            print(f"  Memory usage exceeds limit ({max_memory_mb}MB)")
            all_passed = False
        else:
            print(f"  Memory usage within limit")
        
    except ImportError as e:
        print(f"  Skipping performance tests (missing dependency: {e})")
        return True
    except Exception as e:
        print(f"  Performance test error: {e}")
        return False
    
    return all_passed


# =============================================================================
# Baseline Metrics Comparison
# =============================================================================

def compare_metrics_to_baseline(
    metrics_path: str = None,
    baseline_path: str = None,
    tolerance: float = 0.05
) -> bool:
    """
    Compare current metrics against baseline (regression test).
    
    Args:
        metrics_path: Path to current metrics JSON
        baseline_path: Path to baseline metrics JSON
        tolerance: Allowed degradation tolerance (e.g., 0.05 = 5%)
    
    Returns:
        bool: True if no regression detected
    """
    config = BiometricConfig()
    proj_root = Path(config.features_path).parent.parent
    
    if metrics_path is None:
        metrics_path = proj_root / "reports" / "metrics.json"
    if baseline_path is None:
        baseline_path = proj_root / "reports" / "baseline_metrics.json"
    
    if not Path(metrics_path).exists():
        print(f"  ⚠ Current metrics not found: {metrics_path}")
        return True
    
    if not Path(baseline_path).exists():
        print(f"  ⚠ Baseline metrics not found, creating from current...")
        # Copy current as baseline
        import shutil
        shutil.copy(metrics_path, baseline_path)
        return True
    
    try:
        with open(metrics_path, 'r') as f:
            current = json.load(f)
        with open(baseline_path, 'r') as f:
            baseline = json.load(f)
        
        all_passed = True
        
        # Compare key metrics (higher is better)
        metrics_higher_better = ['accuracy', 'val_accuracy', 'precision', 'recall', 'f1_score']
        
        for metric in metrics_higher_better:
            if metric in current and metric in baseline:
                current_val = current[metric]
                baseline_val = baseline[metric]
                diff = current_val - baseline_val
                
                if diff < -tolerance:
                    print(f"  ✗ {metric} regressed: {baseline_val:.4f} → {current_val:.4f} (Δ={diff:+.4f})")
                    all_passed = False
                else:
                    print(f"  ✓ {metric}: {baseline_val:.4f} → {current_val:.4f} (Δ={diff:+.4f})")
        
        # Compare loss (lower is better)
        metrics_lower_better = ['loss', 'val_loss']
        
        for metric in metrics_lower_better:
            if metric in current and metric in baseline:
                current_val = current[metric]
                baseline_val = baseline[metric]
                diff = current_val - baseline_val
                
                if diff > tolerance:
                    print(f"  ✗ {metric} regressed: {baseline_val:.4f} → {current_val:.4f} (Δ={diff:+.4f})")
                    all_passed = False
                else:
                    print(f"  ✓ {metric}: {baseline_val:.4f} → {current_val:.4f} (Δ={diff:+.4f})")
        
        return all_passed
        
    except Exception as e:
        print(f"  ✗ Baseline comparison error: {e}")
        return False


# =============================================================================
# CLI Entry Point
# =============================================================================

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Run data validation')
    parser.add_argument('--env', default='dev', help='Environment name')
    parser.add_argument('--contracts', action='store_true', help='Run contract validation')
    parser.add_argument('--performance', action='store_true', help='Run performance tests')
    parser.add_argument('--all', action='store_true', help='Run all validations')
    
    args = parser.parse_args()
    
    results = []
    
    if args.all or not (args.contracts or args.performance):
        results.append(("Data Quality", run_validation(args.env)))
    
    if args.all or args.contracts:
        results.append(("Contracts", validate_all_contracts()))
    
    if args.all or args.performance:
        results.append(("Performance", run_performance_tests()))
    
    print("\n" + "="*50)
    print("VALIDATION SUMMARY")
    print("="*50)
    
    all_passed = True
    for name, passed in results:
        status = "PASSED" if passed else "FAILED"
        print(f"  {name}: {status}")
        all_passed = all_passed and passed
    
    sys.exit(0 if all_passed else 1)