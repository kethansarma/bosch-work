# Kubernetes Deployment for Biometric Recognition

This directory contains Kubernetes manifests for deploying the biometric recognition model with shadow deployment and traffic mirroring capabilities.

## Architecture

```
                    ┌─────────────────────┐
                    │   Istio Gateway     │
                    │  (biometric.staging │
                    │    .example.com)    │
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
                    │   VirtualService    │
                    │ (Traffic Routing +  │
                    │     Mirroring)      │
                    └──────────┬──────────┘
                               │
              ┌────────────────┴────────────────┐
              │                                 │
              ▼ (100% traffic)                  ▼ (100% mirrored)
    ┌─────────────────┐                ┌─────────────────┐
    │ Primary Service │                │  Shadow Service │
    │    (port 80)    │                │    (port 80)    │
    └────────┬────────┘                └────────┬────────┘
             │                                  │
    ┌────────▼────────┐                ┌────────▼────────┐
    │Primary Deployment                │Shadow Deployment│
    │  (2+ replicas)  │                │  (1+ replica)   │
    │  version:primary│                │  version:shadow │
    └─────────────────┘                └─────────────────┘
```

## Directory Structure

```
kubernetes/
├── base/                      # Core Kubernetes resources
│   ├── namespace.yaml         # Namespace definition
│   ├── configmap.yaml         # Application configuration
│   ├── service.yaml           # Primary service
│   ├── service-shadow.yaml    # Shadow service
│   ├── deployment-primary.yaml # Primary deployment
│   └── deployment-shadow.yaml  # Shadow deployment
├── istio/                     # Istio service mesh resources
│   ├── gateway.yaml           # Ingress gateway
│   ├── virtual-service.yaml   # Traffic routing + mirroring
│   ├── destination-rule.yaml  # Load balancing + circuit breaking
│   └── peer-authentication.yaml # mTLS configuration
├── monitoring/                # Monitoring resources
│   ├── servicemonitor.yaml    # Prometheus ServiceMonitors
│   └── shadow-comparison-dashboard.yaml # Grafana dashboard
├── hpa.yaml                   # Horizontal Pod Autoscaler
├── kustomization.yaml         # Kustomize configuration
├── deploy.sh                  # Manual deployment script
└── README.md                  # This file
```

## Prerequisites

1. **AWS EKS Cluster** with:
   - Istio service mesh installed
   - Prometheus/Grafana for monitoring
   - kubectl configured for the cluster

2. **ECR Repository** for storing Docker images

3. **Environment Variables**:
   ```bash
   export AWS_ACCOUNT_ID="123456789012"
   export AWS_REGION="us-east-1"
   export IMAGE_TAG="latest"  # or specific commit SHA
   ```

## Shadow Deployment with Traffic Mirroring

### What is Shadow Deployment?

Shadow deployment (also called "dark launching" or "traffic mirroring") allows you to test a new version of your application with real production traffic **without affecting users**:

- **Primary deployment**: Receives and responds to all production traffic
- **Shadow deployment**: Receives a copy (mirror) of all traffic, but responses are discarded

### Benefits

1. **Risk-free testing**: Test new model versions with real traffic patterns
2. **Performance comparison**: Compare latency and resource usage
3. **Confidence building**: Validate before promoting to production
4. **No user impact**: Shadow responses are never returned to users

### Traffic Flow

1. Request arrives at the Istio Gateway
2. VirtualService routes the request to the **primary** service
3. VirtualService also **mirrors** the request to the **shadow** service
4. Only the primary response is returned to the client
5. Shadow metrics are captured for comparison

## Deployment

### Automated (via GitHub Actions)

Push to the `staging` branch triggers automatic deployment:

```bash
git push origin staging
```

### Manual Deployment

```bash
# Set required environment variables
export AWS_ACCOUNT_ID="your-account-id"
export AWS_REGION="us-east-1"

# Run deployment script
./kubernetes/deploy.sh <image_tag> <namespace>

# Example
./kubernetes/deploy.sh abc123def biometric-staging
```

### Using Kustomize Directly

```bash
# Update image tag
cd kubernetes
kustomize edit set image biometric-recognition=$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/biometric-recognition:$IMAGE_TAG

# Apply
kustomize build . | kubectl apply -f -
```

## Monitoring

### View Deployment Status

```bash
# Check pods
kubectl get pods -n biometric-staging

# Check services
kubectl get svc -n biometric-staging

# Check virtual service
kubectl get virtualservice -n biometric-staging -o yaml
```

### Compare Primary vs Shadow

The Grafana dashboard `biometric-shadow` provides:

- **Latency comparison**: P50, P95, P99 latencies for both versions
- **Error rate comparison**: 5xx error rates
- **Resource usage**: CPU/Memory comparison
- **Request throughput**: RPS for primary vs mirrored traffic

### View Logs

```bash
# Primary logs
kubectl logs -l version=primary -n biometric-staging --tail=100 -f

# Shadow logs
kubectl logs -l version=shadow -n biometric-staging --tail=100 -f
```

## Configuration

### Adjusting Mirror Percentage

Edit `istio/virtual-service.yaml`:

```yaml
mirrorPercentage:
  value: 50.0  # Mirror only 50% of traffic
```

### Scaling

- **Primary**: Managed by HPA (2-10 replicas)
- **Shadow**: Fixed at 1 replica by default

To manually scale shadow:

```bash
kubectl scale deployment biometric-shadow --replicas=2 -n biometric-staging
```

## Promoting Shadow to Primary

Once shadow testing is complete and successful:

1. Update primary deployment image to match shadow
2. Optionally remove or update shadow to next candidate version

```bash
# Update primary to use the shadow image
kubectl set image deployment/biometric-primary \
  biometric-api=$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/biometric-recognition:new-tag \
  -n biometric-staging
```

## Troubleshooting

### Shadow not receiving traffic

1. Verify Istio is injected:
   ```bash
   kubectl get pods -n biometric-staging -o jsonpath='{.items[*].spec.containers[*].name}' | tr ' ' '\n' | grep istio
   ```

2. Check VirtualService:
   ```bash
   kubectl describe virtualservice biometric-virtual-service -n biometric-staging
   ```

### High latency in shadow

- Shadow has lower resource limits by default
- Check if shadow pods are resource-constrained:
  ```bash
  kubectl top pods -n biometric-staging -l version=shadow
  ```

### Viewing mirrored traffic

Mirrored requests have the header `x-envoy-mirror: true`. Check shadow logs for these requests.
