"""
DVC Pipeline orchestrator for different environments.
"""
import os
import sys
import subprocess
import argparse
import yaml
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def load_params(env: str) -> dict:
    """Load parameters with environment overrides."""
    with open('params.yaml', 'r') as f:
        params = yaml.safe_load(f)
    
    # Apply environment-specific overrides
    if env in params.get('environments', {}):
        env_params = params['environments'][env]
        for key, value in env_params.items():
            if key in params.get('train', {}):
                params['train'][key] = value
            elif key in params.get('data', {}):
                params['data'][key] = value
    
    return params


def run_dvc_pipeline(env: str, stages: list = None):
    """
    Run DVC pipeline for specified environment.
    
    Args:
        env: Environment name (dev, staging, preprod, prod)
        stages: Optional list of specific stages to run
    """
    print(f"Running pipeline for environment: {env}")
    
    # Set environment variable for scripts to access
    os.environ['PIPELINE_ENV'] = env
    
    # Build DVC command
    cmd = ['dvc', 'repro']
    
    if stages:
        cmd.extend(stages)
    
    # Run pipeline
    result = subprocess.run(cmd, capture_output=False)
    return result.returncode


def validate_data_quality(env: str) -> bool:
    """Run data validation checks."""
    print(f"Running data validation for {env}...")
    # Import your validation logic
    from src.data.validate import run_validation
    return run_validation(env)


def run_integration_tests() -> bool:
    """Run integration tests."""
    result = subprocess.run(['python', '-m', 'pytest', 'tests/integration/', '-v'])
    return result.returncode == 0


def run_contract_validation() -> bool:
    """Validate data, model, and API contracts."""
    from src.data.validate import validate_all_contracts
    return validate_all_contracts()


def run_performance_tests() -> bool:
    """Run performance regression tests."""
    from src.data.validate import run_performance_tests
    return run_performance_tests()


# =============================================================================
# Environment-specific gates
# =============================================================================

def dev_gate() -> bool:
    """Dev environment gate: Integration tests + data quality."""
    print("\n" + "="*50)
    print("DEV GATE: Running checks...")
    print("="*50)
    
    checks = [
        ("Integration Tests", run_integration_tests),
        ("Data Quality", lambda: validate_data_quality('dev')),
    ]
    
    return _run_gate_checks(checks)


def staging_gate() -> bool:
    """Staging gate: All contracts + no regressions."""
    print("\n" + "="*50)
    print("STAGING GATE: Running checks...")
    print("="*50)
    
    checks = [
        ("Contract Validation", run_contract_validation),
        ("Performance Tests", run_performance_tests),
        ("Security Scan", lambda: subprocess.run(['make', 'security-scan']).returncode == 0),
    ]
    
    return _run_gate_checks(checks)


def preprod_gate() -> bool:
    """Pre-prod gate: Shadow metrics within threshold."""
    print("\n" + "="*50)
    print("PRE-PROD GATE: Running checks...")
    print("="*50)
    
    from src.validation.shadow import compare_shadow_metrics
    return compare_shadow_metrics(threshold=0.05)


def _run_gate_checks(checks: list) -> bool:
    """Run a list of gate checks."""
    all_passed = True
    for name, check_fn in checks:
        print(f"\n→ {name}...", end=" ")
        try:
            passed = check_fn()
            print("✓ PASSED" if passed else "✗ FAILED")
            all_passed = all_passed and passed
        except Exception as e:
            print(f"✗ ERROR: {e}")
            all_passed = False
    
    return all_passed


# =============================================================================
# Main orchestration
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='Run MLOps pipeline')
    parser.add_argument('--env', choices=['dev', 'staging', 'preprod', 'prod'],
                        required=True, help='Target environment')
    parser.add_argument('--stages', nargs='*', help='Specific stages to run')
    parser.add_argument('--skip-gate', action='store_true', help='Skip gate checks')
    parser.add_argument('--push', action='store_true', help='Push to DVC remote after run')
    
    args = parser.parse_args()
    
    # Run pipeline
    exit_code = run_dvc_pipeline(args.env, args.stages)
    
    if exit_code != 0:
        print(f"\n✗ Pipeline failed with exit code {exit_code}")
        sys.exit(exit_code)
    
    # Run gate checks unless skipped
    if not args.skip_gate:
        gate_fn = {
            'dev': dev_gate,
            'staging': staging_gate,
            'preprod': preprod_gate,
            'prod': lambda: True,  # Prod uses canary deployment
        }[args.env]
        
        if not gate_fn():
            print(f"\n✗ {args.env.upper()} gate checks FAILED")
            sys.exit(1)
        
        print(f"\n✓ {args.env.upper()} gate checks PASSED")
    
    # Push to remote if requested
    if args.push:
        print("\nPushing to DVC remote...")
        subprocess.run(['dvc', 'push'])
    
    print(f"\n✓ Pipeline completed successfully for {args.env}")


if __name__ == '__main__':
    main()