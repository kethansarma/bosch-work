#!/bin/bash
# Deploy script for manual Kubernetes deployment
# Usage: ./kubernetes/deploy.sh <image_tag> [namespace]

set -euo pipefail

IMAGE_TAG=${1:-"latest"}
NAMESPACE=${2:-"biometric-staging"}
AWS_ACCOUNT_ID=${AWS_ACCOUNT_ID:-""}
AWS_REGION=${AWS_REGION:-"us-east-1"}

if [ -z "$AWS_ACCOUNT_ID" ]; then
    echo "Error: AWS_ACCOUNT_ID environment variable is required"
    exit 1
fi

echo "Deploying biometric-recognition with image tag: $IMAGE_TAG"
echo "Namespace: $NAMESPACE"
echo "AWS Account: $AWS_ACCOUNT_ID"
echo "AWS Region: $AWS_REGION"
echo ""

# Navigate to kubernetes directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Create temporary directory for processed manifests
TEMP_DIR=$(mktemp -d)
trap "rm -rf $TEMP_DIR" EXIT

# Copy and process manifests
cp -r . "$TEMP_DIR/"

# Replace variables in all YAML files
find "$TEMP_DIR" -type f -name "*.yaml" -exec sed -i.bak \
    -e "s|\${AWS_ACCOUNT_ID}|$AWS_ACCOUNT_ID|g" \
    -e "s|\${AWS_REGION}|$AWS_REGION|g" \
    -e "s|\${IMAGE_TAG}|$IMAGE_TAG|g" \
    -e "s|\${SHADOW_IMAGE_TAG}|$IMAGE_TAG|g" \
    {} \;

# Remove backup files
find "$TEMP_DIR" -name "*.bak" -delete

# Create namespace if it doesn't exist
kubectl create namespace "$NAMESPACE" --dry-run=client -o yaml | kubectl apply -f -

# Apply using kustomize
echo "Applying Kubernetes manifests..."
cd "$TEMP_DIR"
kustomize build . | kubectl apply -f -

# Wait for deployments
echo ""
echo "Waiting for primary deployment..."
kubectl rollout status deployment/biometric-primary -n "$NAMESPACE" --timeout=300s

echo ""
echo "Waiting for shadow deployment..."
kubectl rollout status deployment/biometric-shadow -n "$NAMESPACE" --timeout=300s

# Show status
echo ""
echo "=== Deployment Status ==="
echo ""
echo "Primary pods:"
kubectl get pods -n "$NAMESPACE" -l version=primary

echo ""
echo "Shadow pods:"
kubectl get pods -n "$NAMESPACE" -l version=shadow

echo ""
echo "Services:"
kubectl get svc -n "$NAMESPACE"

echo ""
echo "VirtualService (traffic mirroring):"
kubectl get virtualservice -n "$NAMESPACE"

echo ""
echo "Deployment complete!"
