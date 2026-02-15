# bosch_mlops

end to end mlops

## Project Organization

```
├── LICENSE            <- Open-source license if one is chosen
├── Makefile           <- Makefile with convenience commands like `make data` or `make train`
├── README.md          <- The top-level README for developers using this project.
├── data
│   ├── external       <- Data from third party sources.
│   ├── interim        <- Intermediate data that has been transformed.
│   ├── processed      <- The final, canonical data sets for modeling.
│   └── raw            <- The original, immutable data dump.
│
├── docs               <- A default mkdocs project; see www.mkdocs.org for details
│
├── models             <- Trained and serialized models, model predictions, or model summaries
│
├── notebooks          <- Jupyter notebooks. Naming convention is a number (for ordering),
│                         the creator's initials, and a short `-` delimited description, e.g.
│                         `1.0-jqp-initial-data-exploration`.
│
├── pyproject.toml     <- Project configuration file with package metadata for 
│                         bosch_mlops and configuration for tools like black
│
├── references         <- Data dictionaries, manuals, and all other explanatory materials.
│
├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
│   └── figures        <- Generated graphics and figures to be used in reporting
│
├── requirements.txt   <- The requirements file for reproducing the analysis environment, e.g.
│                         generated with `pip freeze > requirements.txt`
│
├── setup.cfg          <- Configuration file for flake8
│
└── bosch_mlops   <- Source code for use in this project.
    │
    ├── __init__.py             <- Makes bosch_mlops a Python module
    │
    ├── config.py               <- Store useful variables and configuration
    │
    ├── dataset.py              <- Scripts to download or generate data
    │
    ├── features.py             <- Code to create features for modeling
    │
    ├── modeling                
    │   ├── __init__.py 
    │   ├── predict.py          <- Code to run model inference with trained models          
    │   └── train.py            <- Code to train models
    │
    └── plots.py                <- Code to create visualizations
```

## Assumption
- AWS as Cloud with required permissions
- Model Trained on Github actions
- Data preprocessing is handled at dvc level but not externally
- Intial DVC setup is performed before setting up pipelines

## Note
- Human thinking + Claude Execution

## Branch Strategy

- Feature Branch - Experimentation + Standard checks, Data Validation (Unit tests)
- Dev - Contracts, Pipelines checks and full training
- Staging - Image build. Trivy. Build and shadow deployment. Performance Testing on Shadow Deployment
- Prod - Update deployment and remove sadow deployment

## Tools
- dvc
- kubernetes
- Docker
- Tensorflow

## Improvements (was unable to do due to time)
- Monitoring of ml model and triggering
- Observability of app and infra
- Ray with Tensorflow where Ray handles infra and Tensorflow handles training optimizations
- Distributed training and data processing with Airflow + Kubernetes

## Reasoning
- Tests are not added as validated with various data, pipeline, contract checks
- tensorflow is used because of familiarity and automatically handles optimizations
- dvc opensource and industry accepted
- Shadow deployment as it does not client impact and active monitoring + HPA can work

System Design & Architecture
===========================

Project Overview
----------------
This project is a multimodal biometric recognition system, supporting data ingestion, processing, model training, inference, and deployment. It is structured for modularity, scalability, and ease of deployment in both local and cloud environments.

Key Components
--------------
1. **Data Layer**
   - `data/raw/` and `data/processed/`: Stores raw and processed biometric data (e.g., fingerprints, left/right hand images).
   - `src/data/dataset.py`, `src/data/validate.py`: Data loading, validation, and preprocessing scripts.

2. **Feature Extraction**
   - `src/features/feature_extractor.py`: Extracts features from raw biometric data for model consumption.
   - `features/feature_stats.json`: Stores statistics about extracted features.

3. **Model Layer**
   - `src/model/model_tf.py`: Defines the multimodal model architecture (TensorFlow/Keras).
   - `src/model/train.py`, `src/model/evaluate.py`, `src/model/predict.py`: Scripts for training, evaluating, and running inference.
   - `models/multimodal_model.h5`: Trained model artifact.

4. **Processing & Orchestration**
   - `pipelines/`: Contains scripts for orchestrating training, validation, and end-to-end pipelines.
   - `processing_scripts/`: Additional data processing utilities.

5. **API & Inference**
   - `app/inference_api.py`: REST API for serving model inference.
   - `entry.py`, `main.py`: Entrypoints for running the application or API server.

6. **Configuration & Utilities**
   - `config/config.py`: Centralized configuration management.
   - `utils/`: Logging, plotting, YAML loading, and other utilities.

7. **Testing**
   - `tests/`: Unit and integration tests for data and model components.

8. **Deployment & Infrastructure**
   - `Dockerfile`, `Makefile`: Containerization and build automation.
   - `kubernetes/`: Kubernetes manifests for deployment, scaling, and service exposure.
   - `dvc.yaml`, `params.yaml`: Data versioning and experiment tracking (DVC).

Data Flow & Processing Pipeline
------------------------------
1. Raw biometric data is ingested into `data/raw/`.
2. Preprocessing scripts validate and clean data, saving outputs to `data/processed/`.
3. Feature extraction modules process data for model input.
4. Model training is orchestrated via pipeline scripts, producing trained models and evaluation metrics.
5. The trained model is served via a REST API for inference.
6. Deployment is managed via Docker and Kubernetes for scalable, reproducible environments.

Architecture Diagram (Textual)
------------------------------
[User/API Request]
      |
      v
[Inference API (app/inference_api.py)]
      |
      v
[Model Loader (src/model/predict.py)]
      |
      v
[Feature Extractor (src/features/feature_extractor.py)]
      |
      v
[Preprocessed Data (data/processed/)]
      |
      v
[Raw Data (data/raw/)]

- Training and evaluation follow a similar path, orchestrated by pipeline scripts.
- Deployment is handled via Docker and Kubernetes manifests.




## System Architecture Overview

```
User/API Request
   │
   ▼
[FastAPI Inference API (app/inference_api.py)]
   │
   ▼
[Model Loader (src/model/predict.py)]
   │
   ▼
[Feature Extractor (src/features/feature_extractor.py)]
   │
   ▼
[Preprocessed Data (data/processed/)]
   │
   ▼
[Raw Data (data/raw/)]
```

### Kubernetes & ML Deployment

```
┌─────────────────────┐
│   Ingress Gateway   │
└──────────┬──────────┘
        │
┌──────────▼──────────┐
│   VirtualService    │
│ (Routing + Mirror)  │
└──────────┬──────────┘
        │
 ┌─────────┴─────────┐
 │                   │
 ▼ (100% traffic)    ▼ (mirrored)
Primary Service   Shadow Service
Primary Deploy    Shadow Deploy
```

**Primary deployment** serves all user traffic. **Shadow deployment** receives mirrored traffic for new model validation, with no user impact. Both use the same FastAPI service and model code, but can run different model versions.

## Directory Structure

```
kubernetes/
├── base/                      # Core Kubernetes resources
│   ├── namespace.yaml         # Namespace definition
│   ├── configmap.yaml         # Application/model/config paths
│   ├── service.yaml           # Primary service (ClusterIP)
│   ├── service-shadow.yaml    # Shadow service (ClusterIP)
│   ├── deployment-primary.yaml # Primary deployment (FastAPI, model, feature extractor)
│   └── deployment-shadow.yaml  # Shadow deployment (candidate model)
├── nginx/                     # Ingress/service mesh resources
│   ├── ingress.yaml           # Ingress gateway
│   ├── configmap.yaml   # Traffic routing + mirroring
├── hpa.yaml                   # Horizontal Pod Autoscaler (primary only)
├── kustomization.yaml         # Kustomize overlay
├── deploy.sh                  # Manual deployment script (build, push, apply)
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

## ML Pipeline & Data Flow

1. **Data Ingestion**: Raw biometric data (fingerprint, iris) is loaded and preprocessed by the backend pipeline (see src/data/dataset.py).
2. **Feature Extraction**: Features are extracted and normalized (src/features/feature_extractor.py).
3. **Model Training**: Multimodal model (src/model/model_tf.py) is trained and saved to models/.
4. **Inference Service**: FastAPI app (app/inference_api.py) loads the trained model and exposes REST endpoints for predictions.
5. **Deployment**: Docker image is built and deployed to Kubernetes. ConfigMap provides model/config paths. HPA manages scaling for the primary deployment.
6. **Shadow Deployment**: New model versions are deployed as shadow, receiving mirrored traffic for validation.

Data versioning and experiment tracking are managed with DVC (dvc.yaml, params.yaml).




