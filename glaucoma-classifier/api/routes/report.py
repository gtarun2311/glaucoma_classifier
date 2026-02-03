"""
Report generation endpoints for the Glaucoma Classification API
"""
import time
from pathlib import Path
import io

import numpy as np
from fastapi import APIRouter, File, UploadFile, HTTPException, Form
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from config import CLASS_NAMES
from api.schemas.models import PatientInfo
from utils.preprocessing import preprocess_from_bytes
from utils.gradcam import GradCAM, get_gradcam_for_models
from utils.report_generator import ReportGenerator
from api.routes.predict import get_model, get_gradcam

router = APIRouter(prefix="/api/v1/report", tags=["report"])


@router.post("/generate")
async def generate_report(
    file: UploadFile = File(..., description="Retinal fundus image"),
    model_name: str = Form(default="custom_cnn", description="Primary model for analysis"),
    include_comparison: bool = Form(default=True, description="Include multi-model comparison"),
    patient_name: str = Form(default=None, description="Patient name (optional)"),
    patient_age: str = Form(default=None, description="Patient age (optional)"),
    patient_id: str = Form(default=None, description="Patient ID (optional)"),
):
    """
    Generate a PDF report for a retinal fundus image analysis
    """
    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    # Read and preprocess image
    try:
        image_bytes = await file.read()
        image = preprocess_from_bytes(image_bytes)
        # Keep a copy of original (denormalized)
        original_image = (image * 255).astype(np.uint8)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing image: {str(e)}")
    
    # Get prediction from primary model
    try:
        model = get_model(model_name)
        predictions = model.predict(np.expand_dims(image, axis=0), verbose=0)[0]
        class_id = int(np.argmax(predictions))
        confidence = float(predictions[class_id])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")
    
    # Generate Grad-CAM
    try:
        gradcam = get_gradcam(model_name)
        gradcam_image = gradcam.generate_explanation(image)
    except Exception as e:
        # If Grad-CAM fails, use original image
        gradcam_image = original_image
    
    # Get comparison results if requested
    model_results = None
    if include_comparison:
        model_results = {}
        for m_name in ["custom_cnn", "resnet50", "efficientnet"]:
            try:
                m = get_model(m_name)
                preds = m.predict(np.expand_dims(image, axis=0), verbose=0)[0]
                m_class_id = int(np.argmax(preds))
                model_results[m_name] = {
                    "prediction": m_class_id,
                    "confidence": float(preds[m_class_id]),
                    "probabilities": preds
                }
            except Exception:
                continue
    
    # Create patient info
    patient_info = None
    if any([patient_name, patient_age, patient_id]):
        patient_info = {
            "name": patient_name,
            "age": patient_age,
            "patient_id": patient_id
        }
    
    # Generate PDF report
    try:
        generator = ReportGenerator()
        pdf_bytes = generator.generate_report(
            original_image=original_image,
            gradcam_image=gradcam_image,
            prediction=class_id,
            confidence=confidence,
            model_name=model_name,
            model_results=model_results,
            patient_info=patient_info
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Report generation error: {str(e)}")
    
    # Return PDF
    buffer = io.BytesIO(pdf_bytes)
    
    return StreamingResponse(
        buffer,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f"attachment; filename=glaucoma_report_{file.filename.split('.')[0]}.pdf"
        }
    )


@router.post("/preview")
async def preview_analysis(
    file: UploadFile = File(..., description="Retinal fundus image"),
    model_name: str = Form(default="custom_cnn", description="Model for analysis")
):
    """
    Preview analysis results without generating full PDF
    Returns JSON with all analysis details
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
    
    # Get predictions from all models
    results = {}
    for m_name in ["custom_cnn", "resnet50", "efficientnet"]:
        try:
            m = get_model(m_name)
            preds = m.predict(np.expand_dims(image, axis=0), verbose=0)[0]
            m_class_id = int(np.argmax(preds))
            results[m_name] = {
                "prediction": CLASS_NAMES[m_class_id],
                "prediction_id": m_class_id,
                "confidence": float(preds[m_class_id]),
                "probabilities": {
                    CLASS_NAMES[0]: float(preds[0]),
                    CLASS_NAMES[1]: float(preds[1])
                }
            }
        except Exception:
            continue
    
    # Determine consensus
    predictions = [r["prediction_id"] for r in results.values()]
    if len(set(predictions)) == 1:
        consensus = {
            "agreement": True,
            "diagnosis": CLASS_NAMES[predictions[0]],
            "message": "All models agree on the diagnosis"
        }
    else:
        # Majority vote
        from collections import Counter
        majority = Counter(predictions).most_common(1)[0][0]
        consensus = {
            "agreement": False,
            "diagnosis": CLASS_NAMES[majority],
            "message": "Models disagree - showing majority vote"
        }
    
    # Risk assessment
    primary_result = results.get(model_name, list(results.values())[0])
    is_glaucoma = primary_result["prediction_id"] == 1
    conf = primary_result["confidence"]
    
    if is_glaucoma:
        if conf >= 0.9:
            risk_level = "HIGH"
        elif conf >= 0.7:
            risk_level = "MODERATE"
        else:
            risk_level = "LOW-MODERATE"
    else:
        if conf >= 0.9:
            risk_level = "LOW"
        else:
            risk_level = "REQUIRES EVALUATION"
    
    return {
        "success": True,
        "primary_model": model_name,
        "model_results": results,
        "consensus": consensus,
        "risk_assessment": {
            "level": risk_level,
            "is_glaucoma": is_glaucoma,
            "confidence": conf
        }
    }
