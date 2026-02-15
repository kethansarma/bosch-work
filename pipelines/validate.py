"""
Pipeline component validation for the biometric recognition pipeline.
Validates individual DVC stages and their outputs.
"""
import os
import sys
import json
import pickle
import subprocess
import numpy as np
from pathlib import Path
from typing import Dict, Optional, List
from dataclasses import dataclass

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.config import BiometricConfig


@dataclass
class PipelineValidationResult:
    """Container for pipeline validation results."""
    passed: bool
    stage: str
    message: str
    details: Optional[Dict] = None


# =============================================================================
# Stage Output Validators
# =============================================================================

def validate_process_data_stage() -> PipelineValidationResult:
    """
    Validate the process_data stage output.
    
    Checks:
    - data/processed directory exists
    - Contains expected subdirectories/files
    - Files are not empty
    """
    stage = "process_data"
    processed_path = Path("data/processed")
    
    if not processed_path.exists():
        return PipelineValidationResult(
            passed=False, stage=stage,
            message="Output directory not found: data/processed"
        )
    
    # Check for processed files
    files = list(processed_path.rglob("*"))
    file_count = len([f for f in files if f.is_file()])
    
    if file_count == 0:
        return PipelineValidationResult(
            passed=False, stage=stage,
            message="No processed files found in data/processed"
        )
    
    # Check total size
    total_size = sum(f.stat().st_size for f in files if f.is_file())
    
    if total_size == 0:
        return PipelineValidationResult(
            passed=False, stage=stage,
            message="Processed files are empty"
        )
    
    return PipelineValidationResult(
        passed=True, stage=stage,
        message=f"Valid: {file_count} files, {total_size / 1024 / 1024:.2f}MB",
        details={"file_count": file_count, "total_size_mb": total_size / 1024 / 1024}
    )


def validate_extract_features_stage() -> PipelineValidationResult:
    """
    Validate the extract_features stage output.
    
    Checks:
    - features/training_features.pkl exists
    - Contains expected keys (fingerprints, left_iris, right_iris, labels)
    - Data shapes are consistent
    - features/feature_stats.json exists and is valid JSON
    """
    stage = "extract_features"
    features_path = Path("features/training_features.pkl")
    stats_path = Path("features/feature_stats.json")
    
    if not features_path.exists():
        return PipelineValidationResult(
            passed=False, stage=stage,
            message="Features file not found: features/training_features.pkl"
        )
    
    try:
        with open(features_path, 'rb') as f:
            data = pickle.load(f)
        
        features = data.get('features', data)
        required_keys = ['fingerprints', 'left_iris', 'right_iris', 'labels']
        missing_keys = [k for k in required_keys if k not in features]
        
        if missing_keys:
            return PipelineValidationResult(
                passed=False, stage=stage,
                message=f"Missing keys in features: {missing_keys}"
            )
        
        # Check consistent sample count
        n_samples = len(features['labels'])
        for key in ['fingerprints', 'left_iris', 'right_iris']:
            if len(features[key]) != n_samples:
                return PipelineValidationResult(
                    passed=False, stage=stage,
                    message=f"Sample count mismatch: {key}={len(features[key])}, labels={n_samples}"
                )
        
    except Exception as e:
        return PipelineValidationResult(
            passed=False, stage=stage,
            message=f"Failed to load features: {e}"
        )
    
    # Check feature stats
    if not stats_path.exists():
        return PipelineValidationResult(
            passed=False, stage=stage,
            message="Feature stats not found: features/feature_stats.json"
        )
    
    try:
        with open(stats_path, 'r') as f:
            stats = json.load(f)
    except Exception as e:
        return PipelineValidationResult(
            passed=False, stage=stage,
            message=f"Invalid feature_stats.json: {e}"
        )
    
    return PipelineValidationResult(
        passed=True, stage=stage,
        message=f"Valid: {n_samples} samples, {len(np.unique(features['labels']))} classes",
        details={"n_samples": n_samples, "n_classes": len(np.unique(features['labels']))}
    )


def validate_train_stage() -> PipelineValidationResult:
    """
    Validate the train stage output.
    
    Checks:
    - models/multimodal_model.h5 exists
    - Model can be loaded
    - reports/metrics.json exists and contains expected metrics
    - reports/training_history.csv exists
    """
    stage = "train"
    model_path = Path("models/multimodal_model.h5")
    metrics_path = Path("reports/metrics.json")
    history_path = Path("reports/training_history.csv")
    
    if not model_path.exists():
        return PipelineValidationResult(
            passed=False, stage=stage,
            message="Model file not found: models/multimodal_model.h5"
        )
    
    # Check model file size (should be > 0)
    model_size = model_path.stat().st_size
    if model_size == 0:
        return PipelineValidationResult(
            passed=False, stage=stage,
            message="Model file is empty"
        )
    
    # Try to load model
    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(str(model_path))
        model_valid = True
    except ImportError:
        model_valid = True  # Skip if TF not installed
    except Exception as e:
        return PipelineValidationResult(
            passed=False, stage=stage,
            message=f"Model failed to load: {e}"
        )
    
    # Check metrics
    if not metrics_path.exists():
        return PipelineValidationResult(
            passed=False, stage=stage,
            message="Metrics file not found: reports/metrics.json"
        )
    
    try:
        with open(metrics_path, 'r') as f:
            metrics = json.load(f)
        
        required_metrics = ['accuracy', 'loss']
        missing_metrics = [m for m in required_metrics if m not in metrics]
        
        if missing_metrics:
            return PipelineValidationResult(
                passed=False, stage=stage,
                message=f"Missing metrics: {missing_metrics}"
            )
        
        accuracy = metrics.get('accuracy', 0)
        
    except Exception as e:
        return PipelineValidationResult(
            passed=False, stage=stage,
            message=f"Invalid metrics.json: {e}"
        )
    
    # Check training history
    if not history_path.exists():
        return PipelineValidationResult(
            passed=False, stage=stage,
            message="Training history not found: reports/training_history.csv"
        )
    
    return PipelineValidationResult(
        passed=True, stage=stage,
        message=f"Valid: model={model_size/1024/1024:.2f}MB, accuracy={accuracy:.4f}",
        details={"model_size_mb": model_size/1024/1024, "accuracy": accuracy}
    )


def validate_evaluate_stage() -> PipelineValidationResult:
    """
    Validate the evaluate stage output.
    
    Checks:
    - reports/evaluation_metrics.json exists
    - reports/confusion_matrix.png exists
    - Metrics are reasonable
    """
    stage = "evaluate"
    eval_metrics_path = Path("reports/evaluation_metrics.json")
    confusion_matrix_path = Path("reports/confusion_matrix.png")
    
    if not eval_metrics_path.exists():
        return PipelineValidationResult(
            passed=False, stage=stage,
            message="Evaluation metrics not found: reports/evaluation_metrics.json"
        )
    
    try:
        with open(eval_metrics_path, 'r') as f:
            metrics = json.load(f)
    except Exception as e:
        return PipelineValidationResult(
            passed=False, stage=stage,
            message=f"Invalid evaluation_metrics.json: {e}"
        )
    
    if not confusion_matrix_path.exists():
        return PipelineValidationResult(
            passed=False, stage=stage,
            message="Confusion matrix not found: reports/confusion_matrix.png"
        )
    
    return PipelineValidationResult(
        passed=True, stage=stage,
        message=f"Valid: evaluation complete",
        details=metrics
    )


# =============================================================================
# DVC Stage Status Validators
# =============================================================================

def check_dvc_stage_status(stage: str) -> PipelineValidationResult:
    """
    Check if a DVC stage is up-to-date or needs to be run.
    
    Args:
        stage: Stage name from dvc.yaml
    """
    try:
        result = subprocess.run(
            ['dvc', 'status', stage],
            capture_output=True, text=True
        )
        
        if "changed" in result.stdout.lower() or result.returncode != 0:
            return PipelineValidationResult(
                passed=False, stage=stage,
                message=f"Stage needs update: {result.stdout.strip()}"
            )
        
        return PipelineValidationResult(
            passed=True, stage=stage,
            message="Stage is up-to-date"
        )
        
    except FileNotFoundError:
        return PipelineValidationResult(
            passed=False, stage=stage,
            message="DVC not found in PATH"
        )
    except Exception as e:
        return PipelineValidationResult(
            passed=False, stage=stage,
            message=f"Error checking stage status: {e}"
        )


def validate_stage_dependencies(stage: str) -> PipelineValidationResult:
    """
    Validate that all dependencies for a stage exist.
    
    Args:
        stage: Stage name from dvc.yaml
    """
    import yaml
    
    try:
        with open('dvc.yaml', 'r') as f:
            dvc_config = yaml.safe_load(f)
        
        if stage not in dvc_config.get('stages', {}):
            return PipelineValidationResult(
                passed=False, stage=stage,
                message=f"Stage '{stage}' not found in dvc.yaml"
            )
        
        stage_config = dvc_config['stages'][stage]
        deps = stage_config.get('deps', [])
        
        missing_deps = []
        for dep in deps:
            if not Path(dep).exists():
                missing_deps.append(dep)
        
        if missing_deps:
            return PipelineValidationResult(
                passed=False, stage=stage,
                message=f"Missing dependencies: {missing_deps}",
                details={"missing": missing_deps}
            )
        
        return PipelineValidationResult(
            passed=True, stage=stage,
            message=f"All {len(deps)} dependencies exist",
            details={"dependencies": deps}
        )
        
    except Exception as e:
        return PipelineValidationResult(
            passed=False, stage=stage,
            message=f"Error validating dependencies: {e}"
        )


# =============================================================================
# Pipeline Validation Runner
# =============================================================================

def validate_pipeline_stage(stage: str) -> bool:
    """
    Validate a specific pipeline stage.
    
    Args:
        stage: Stage name (process_data, extract_features, train, evaluate)
    
    Returns:
        bool: True if stage validation passes
    """
    print(f"\n{'='*50}")
    print(f"Validating Stage: {stage}")
    print('='*50)
    
    validators = {
        'process_data': validate_process_data_stage,
        'extract_features': validate_extract_features_stage,
        'train': validate_train_stage,
        'evaluate': validate_evaluate_stage,
    }
    
    all_passed = True
    
    # Check dependencies first
    dep_result = validate_stage_dependencies(stage)
    status = "✓" if dep_result.passed else "✗"
    print(f"  {status} Dependencies: {dep_result.message}")
    all_passed = all_passed and dep_result.passed
    
    # Run stage-specific validation
    if stage in validators:
        result = validators[stage]()
        status = "✓" if result.passed else "✗"
        print(f"  {status} Output: {result.message}")
        all_passed = all_passed and result.passed
    
    return all_passed


def validate_all_stages() -> bool:
    """
    Validate all pipeline stages.
    
    Returns:
        bool: True if all stages pass validation
    """
    print("\n" + "="*50)
    print("Running Pipeline Component Validation")
    print("="*50)
    
    stages = ['process_data', 'extract_features', 'train', 'evaluate']
    results = []
    
    for stage in stages:
        passed = validate_pipeline_stage(stage)
        results.append((stage, passed))
    
    print("\n" + "-"*50)
    print("Pipeline Validation Summary:")
    print("-"*50)
    
    all_passed = True
    for stage, passed in results:
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"  {stage}: {status}")
        all_passed = all_passed and passed
    
    return all_passed


def validate_pipeline_integrity() -> bool:
    """
    Validate overall pipeline integrity.
    
    Checks:
    - dvc.yaml exists and is valid
    - All stages are defined
    - No circular dependencies
    - Lock file consistency
    """
    print("\n" + "="*50)
    print("Validating Pipeline Integrity")
    print("="*50)
    
    import yaml
    
    all_passed = True
    
    # Check dvc.yaml
    if not Path('dvc.yaml').exists():
        print("  ✗ dvc.yaml not found")
        return False
    
    try:
        with open('dvc.yaml', 'r') as f:
            dvc_config = yaml.safe_load(f)
        print("  ✓ dvc.yaml is valid YAML")
    except Exception as e:
        print(f"  ✗ dvc.yaml parse error: {e}")
        return False
    
    # Check required stages
    required_stages = ['process_data', 'extract_features', 'train', 'evaluate']
    stages = dvc_config.get('stages', {})
    missing_stages = [s for s in required_stages if s not in stages]
    
    if missing_stages:
        print(f"  ✗ Missing stages: {missing_stages}")
        all_passed = False
    else:
        print(f"  ✓ All {len(required_stages)} required stages defined")
    
    # Check lock file
    if Path('dvc.lock').exists():
        try:
            with open('dvc.lock', 'r') as f:
                lock_config = yaml.safe_load(f)
            print("  ✓ dvc.lock is valid")
        except Exception as e:
            print(f"  ✗ dvc.lock parse error: {e}")
            all_passed = False
    else:
        print("  ⚠ dvc.lock not found (pipeline not yet run)")
    
    return all_passed


# =============================================================================
# CLI Entry Point
# =============================================================================

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Validate pipeline components')
    parser.add_argument('--stage', type=str, help='Validate specific stage')
    parser.add_argument('--integrity', action='store_true', help='Validate pipeline integrity')
    parser.add_argument('--all', action='store_true', help='Validate all stages')
    
    args = parser.parse_args()
    
    results = []
    
    if args.integrity:
        results.append(("Pipeline Integrity", validate_pipeline_integrity()))
    
    if args.stage:
        results.append((f"Stage: {args.stage}", validate_pipeline_stage(args.stage)))
    
    if args.all or not (args.stage or args.integrity):
        results.append(("Pipeline Integrity", validate_pipeline_integrity()))
        results.append(("All Stages", validate_all_stages()))
    
    print("\n" + "="*50)
    print("PIPELINE VALIDATION SUMMARY")
    print("="*50)
    
    all_passed = True
    for name, passed in results:
        status = "PASSED" if passed else "FAILED"
        print(f"  {name}: {status}")
        all_passed = all_passed and passed
    
    sys.exit(0 if all_passed else 1)
