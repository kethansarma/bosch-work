# Biometric Recognition Model - Inference Endpoints

## API Endpoints

### Health Check
```bash
curl http://localhost:8080/health
```

### Readiness Check
```bash
curl http://localhost:8080/ready
```

### Single Prediction
```bash
curl -X POST http://localhost:8080/predict \
  -F "fingerprint=@/path/to/fingerprint.bmp" \
  -F "left_iris=@/path/to/left_iris.bmp" \
  -F "right_iris=@/path/to/right_iris.bmp"
```

### Batch Prediction
```bash
curl -X POST http://localhost:8080/predict/batch \
  -F "fingerprints=@/path/to/fp1.bmp" \
  -F "fingerprints=@/path/to/fp2.bmp" \
  -F "left_irises=@/path/to/li1.bmp" \
  -F "left_irises=@/path/to/li2.bmp" \
  -F "right_irises=@/path/to/ri1.bmp" \
  -F "right_irises=@/path/to/ri2.bmp"
```

## Response Format

```json
{
  "predicted_class": 1,
  "confidence": 0.95,
  "probabilities": [0.02, 0.95, 0.03, ...]
}
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| MODEL_PATH | /app/models/multimodal_model.h5 | Path to the model file |
| PORT | 8080 | Server port |
| LOG_LEVEL | INFO | Logging level |
