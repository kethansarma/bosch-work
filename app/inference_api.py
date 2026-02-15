"""
FastAPI inference service for multimodal biometric recognition.
Provides REST API endpoints for model predictions.
"""
import os
import io
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional
from PIL import Image
import tensorflow as tf

# Import predictor
import sys
sys.path.insert(0, '/app/src')
from model.predict import BiometricPredictor

# Initialize FastAPI app
app = FastAPI(
    title="Biometric Recognition API",
    description="Multimodal biometric recognition using fingerprint and iris data",
    version="1.0.0"
)

# Global predictor instance
predictor: Optional[BiometricPredictor] = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str


class PredictionResponse(BaseModel):
    predicted_class: int
    confidence: float
    probabilities: List[float]


@app.on_event("startup")
async def load_model():
    """Load the model on startup."""
    global predictor
    model_path = os.environ.get("MODEL_PATH", "/app/models/multimodal_model.h5")
    
    if not os.path.exists(model_path):
        print(f"Warning: Model not found at {model_path}")
        return
    
    try:
        predictor = BiometricPredictor(model_path)
        print(f"Model loaded successfully from {model_path}")
    except Exception as e:
        print(f"Error loading model: {e}")


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        model_loaded=predictor is not None,
        version="1.0.0"
    )


@app.get("/ready")
async def readiness_check():
    """Readiness check for Kubernetes."""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "ready"}


def process_uploaded_image(file_content: bytes, target_size: tuple) -> np.ndarray:
    """
    Process uploaded image file to numpy array.
    
    Args:
        file_content: Raw bytes of the uploaded image
        target_size: Target (height, width) for resizing
    
    Returns:
        Numpy array of the processed image
    """
    image = Image.open(io.BytesIO(file_content))
    
    # Convert to RGB if necessary
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Resize
    image = image.resize((target_size[1], target_size[0]))
    
    # Convert to numpy array
    return np.array(image, dtype=np.float32)


@app.post("/predict", response_model=PredictionResponse)
async def predict(
    fingerprint: UploadFile = File(..., description="Fingerprint image"),
    left_iris: UploadFile = File(..., description="Left iris image"),
    right_iris: UploadFile = File(..., description="Right iris image")
):
    """
    Make a prediction using fingerprint and iris images.
    
    Args:
        fingerprint: Fingerprint image file
        left_iris: Left iris image file
        right_iris: Right iris image file
    
    Returns:
        Prediction results including class and confidence
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Read and process images
        fingerprint_data = await fingerprint.read()
        left_iris_data = await left_iris.read()
        right_iris_data = await right_iris.read()
        
        fingerprint_array = process_uploaded_image(fingerprint_data, (96, 96))
        left_iris_array = process_uploaded_image(left_iris_data, (64, 64))
        right_iris_array = process_uploaded_image(right_iris_data, (64, 64))
        
        # Make prediction
        result = predictor.predict(
            fingerprint=fingerprint_array,
            left_iris=left_iris_array,
            right_iris=right_iris_array
        )
        
        return PredictionResponse(**result)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/batch")
async def predict_batch(
    fingerprints: List[UploadFile] = File(...),
    left_irises: List[UploadFile] = File(...),
    right_irises: List[UploadFile] = File(...)
):
    """
    Make batch predictions.
    
    Args:
        fingerprints: List of fingerprint images
        left_irises: List of left iris images
        right_irises: List of right iris images
    
    Returns:
        List of prediction results
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if not (len(fingerprints) == len(left_irises) == len(right_irises)):
        raise HTTPException(
            status_code=400, 
            detail="Number of images must match for all modalities"
        )
    
    try:
        # Process all images
        fingerprint_arrays = []
        left_iris_arrays = []
        right_iris_arrays = []
        
        for fp, li, ri in zip(fingerprints, left_irises, right_irises):
            fingerprint_arrays.append(
                process_uploaded_image(await fp.read(), (96, 96))
            )
            left_iris_arrays.append(
                process_uploaded_image(await li.read(), (64, 64))
            )
            right_iris_arrays.append(
                process_uploaded_image(await ri.read(), (64, 64))
            )
        
        # Make batch predictions
        results = predictor.predict_batch(
            fingerprints=fingerprint_arrays,
            left_irises=left_iris_arrays,
            right_irises=right_iris_arrays
        )
        
        return {"predictions": results}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
