"""
Prediction endpoints for the Glaucoma Classification API
"""
import time
from typing import List, Optional
from pathlib import Path
import io

import numpy as np
from fastapi import APIRouter, File, UploadFile, HTTPException, Query
from fastapi.responses import StreamingResponse
import tensorflow as tf

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from config import MODEL_PATHS, CLASS_NAMES, IMAGE_SIZE
from api.schemas import (
    PredictionResponse,
    BatchPredictionResponse,
    ComparisonResponse,
    ModelInfo,
    ModelListResponse,
    HealthResponse
)
from api.schemas.models import (
    PredictionResult,
    BatchPredictionItem,
    ModelComparisonResult
)
from utils.preprocessing import preprocess_from_bytes
from utils.gradcam import GradCAM

router = APIRouter(prefix="/api/v1", tags=["prediction"])

# Global model cache
_models = {}
_gradcam_instances = {}


def get_model(model_name: str) -> tf.keras.Model:
    """Load and cache a model"""
    if model_name not in _models:
        model_path = MODEL_PATHS.get(model_name)
        if model_path is None or not model_path.exists():
            # Create a dummy model for demonstration if not trained
            from models.architectures import (
                create_custom_cnn,
                create_resnet50_model,
                create_efficientnet_model
            )
            
            if model_name == "custom_cnn":
                _models[model_name] = create_custom_cnn()
            elif model_name == "resnet50":
                _models[model_name] = create_resnet50_model()
            elif model_name == "efficientnet":
                _models[model_name] = create_efficientnet_model()
            else:
                raise HTTPException(status_code=404, detail=f"Model {model_name} not found")
        else:
            _models[model_name] = tf.keras.models.load_model(str(model_path))
    
    return _models[model_name]


def get_gradcam(model_name: str) -> GradCAM:
    """Get Grad-CAM instance for a model"""
    if model_name not in _gradcam_instances:
        model = get_model(model_name)
        _gradcam_instances[model_name] = GradCAM(model)
    return _gradcam_instances[model_name]


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Check API health status"""
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        models_loaded=len(_models)
    )


@router.get("/models", response_model=ModelListResponse)
async def list_models():
    """List all available models"""
    models_info = [
        ModelInfo(
            name="custom_cnn",
            display_name="Custom CNN (GlaucomaNet)",
            description="Lightweight 4-block CNN designed for retinal image classification",
            architecture="Custom CNN with BatchNorm and Dropout",
            parameters=2_500_000,  # Approximate
            input_shape=[224, 224, 3],
            is_loaded="custom_cnn" in _models
        ),
        ModelInfo(
            name="resnet50",
            display_name="ResNet50",
            description="Transfer learning with ResNet50 pre-trained on ImageNet",
            architecture="ResNet50 + Custom Classification Head",
            parameters=25_000_000,  # Approximate
            input_shape=[224, 224, 3],
            is_loaded="resnet50" in _models
        ),
        ModelInfo(
            name="efficientnet",
            display_name="EfficientNetB0",
            description="Transfer learning with EfficientNetB0 for optimal efficiency",
            architecture="EfficientNetB0 + Custom Classification Head",
            parameters=5_500_000,  # Approximate
            input_shape=[224, 224, 3],
            is_loaded="efficientnet" in _models
        )
    ]
    
    return ModelListResponse(
        models=models_info,
        total_models=len(models_info)
    )


@router.post("/predict", response_model=PredictionResponse)
async def predict_single(
    file: UploadFile = File(..., description="Retinal fundus image"),
    model_name: str = Query(default="custom_cnn", description="Model to use for prediction")
):
    """
    Predict glaucoma from a single retinal fundus image
    """
    start_time = time.time()
    
    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    # Read and preprocess image
    try:
        image_bytes = await file.read()
        image = preprocess_from_bytes(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing image: {str(e)}")
    
    # Get model and predict
    try:
        model = get_model(model_name)
        predictions = model.predict(np.expand_dims(image, axis=0), verbose=0)[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")
    
    # Parse predictions
    class_id = int(np.argmax(predictions))
    confidence = float(predictions[class_id])
    
    processing_time = (time.time() - start_time) * 1000
    
    return PredictionResponse(
        model_name=model_name,
        prediction=PredictionResult(
            class_name=CLASS_NAMES[class_id],
            class_id=class_id,
            confidence=confidence,
            probabilities={
                CLASS_NAMES[0]: float(predictions[0]),
                CLASS_NAMES[1]: float(predictions[1])
            }
        ),
        gradcam_available=True,
        processing_time_ms=processing_time
    )


@router.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(
    files: List[UploadFile] = File(..., description="Multiple retinal fundus images"),
    model_name: str = Query(default="custom_cnn", description="Model to use for prediction")
):
    """
    Predict glaucoma from multiple images in batch
    """
    start_time = time.time()
    
    if len(files) == 0:
        raise HTTPException(status_code=400, detail="No files provided")
    
    if len(files) > 50:
        raise HTTPException(status_code=400, detail="Maximum 50 images per batch")
    
    # Get model
    model = get_model(model_name)
    
    # Process all images
    predictions_list = []
    summary = {CLASS_NAMES[0]: 0, CLASS_NAMES[1]: 0}
    
    for file in files:
        if not file.content_type.startswith("image/"):
            continue
        
        try:
            image_bytes = await file.read()
            image = preprocess_from_bytes(image_bytes)
            predictions = model.predict(np.expand_dims(image, axis=0), verbose=0)[0]
            
            class_id = int(np.argmax(predictions))
            confidence = float(predictions[class_id])
            
            predictions_list.append(BatchPredictionItem(
                filename=file.filename,
                prediction=PredictionResult(
                    class_name=CLASS_NAMES[class_id],
                    class_id=class_id,
                    confidence=confidence,
                    probabilities={
                        CLASS_NAMES[0]: float(predictions[0]),
                        CLASS_NAMES[1]: float(predictions[1])
                    }
                )
            ))
            
            summary[CLASS_NAMES[class_id]] += 1
            
        except Exception:
            continue
    
    processing_time = (time.time() - start_time) * 1000
    
    return BatchPredictionResponse(
        model_name=model_name,
        total_images=len(predictions_list),
        predictions=predictions_list,
        summary=summary,
        processing_time_ms=processing_time
    )


@router.post("/predict/compare", response_model=ComparisonResponse)
async def compare_models(
    file: UploadFile = File(..., description="Retinal fundus image")
):
    """
    Compare predictions from all available models
    """
    start_time = time.time()
    
    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    # Read and preprocess image
    try:
        image_bytes = await file.read()
        image = preprocess_from_bytes(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing image: {str(e)}")
    
    # Get predictions from all models
    model_names = ["custom_cnn", "resnet50", "efficientnet"]
    results = []
    predictions_classes = []
    
    for model_name in model_names:
        try:
            model = get_model(model_name)
            predictions = model.predict(np.expand_dims(image, axis=0), verbose=0)[0]
            
            class_id = int(np.argmax(predictions))
            confidence = float(predictions[class_id])
            predictions_classes.append(class_id)
            
            results.append(ModelComparisonResult(
                model_name=model_name,
                prediction=PredictionResult(
                    class_name=CLASS_NAMES[class_id],
                    class_id=class_id,
                    confidence=confidence,
                    probabilities={
                        CLASS_NAMES[0]: float(predictions[0]),
                        CLASS_NAMES[1]: float(predictions[1])
                    }
                )
            ))
        except Exception as e:
            continue
    
    # Determine consensus
    if len(set(predictions_classes)) == 1:
        consensus = "All models agree"
        consensus_class = CLASS_NAMES[predictions_classes[0]]
    else:
        consensus = "Models disagree - further evaluation recommended"
        consensus_class = None
    
    processing_time = (time.time() - start_time) * 1000
    
    return ComparisonResponse(
        results=results,
        consensus=consensus,
        consensus_class=consensus_class,
        processing_time_ms=processing_time
    )


@router.post("/gradcam")
async def get_gradcam_image(
    file: UploadFile = File(..., description="Retinal fundus image"),
    model_name: str = Query(default="custom_cnn", description="Model to use"),
    overlay: bool = Query(default=True, description="Overlay heatmap on original image")
):
    """
    Generate Grad-CAM visualization for an image
    """
    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    # Read and preprocess image
    try:
        image_bytes = await file.read()
        image = preprocess_from_bytes(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing image: {str(e)}")
    
    # Generate Grad-CAM
    try:
        gradcam = get_gradcam(model_name)
        
        if overlay:
            result, heatmap = gradcam.generate_explanation(image, return_heatmap=True)
        else:
            heatmap = gradcam.compute_heatmap(image)
            # Convert heatmap to image
            import cv2
            heatmap_resized = cv2.resize(heatmap, IMAGE_SIZE)
            result = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
            result = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Grad-CAM error: {str(e)}")
    
    # Convert to PNG
    from PIL import Image
    pil_img = Image.fromarray(result.astype(np.uint8))
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    buffer.seek(0)
    
    return StreamingResponse(buffer, media_type="image/png")
