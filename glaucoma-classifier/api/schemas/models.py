"""
Pydantic models for API request and response schemas
"""
from pydantic import BaseModel, Field
from typing import List, Dict, Optional
from datetime import datetime


class PredictionResult(BaseModel):
    """Single prediction result"""
    class_name: str = Field(..., description="Predicted class name (Normal/Glaucoma)")
    class_id: int = Field(..., description="Predicted class ID (0=Normal, 1=Glaucoma)")
    confidence: float = Field(..., ge=0, le=1, description="Prediction confidence score")
    probabilities: Dict[str, float] = Field(..., description="Probability for each class")


class PredictionResponse(BaseModel):
    """Response for single image prediction"""
    success: bool = Field(default=True)
    model_name: str = Field(..., description="Model used for prediction")
    prediction: PredictionResult
    gradcam_available: bool = Field(default=True, description="Whether Grad-CAM is available")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")
    timestamp: datetime = Field(default_factory=datetime.now)


class BatchPredictionItem(BaseModel):
    """Single item in batch prediction"""
    filename: str
    prediction: PredictionResult


class BatchPredictionResponse(BaseModel):
    """Response for batch prediction"""
    success: bool = Field(default=True)
    model_name: str
    total_images: int
    predictions: List[BatchPredictionItem]
    summary: Dict[str, int] = Field(..., description="Count of each class")
    processing_time_ms: float
    timestamp: datetime = Field(default_factory=datetime.now)


class ModelComparisonResult(BaseModel):
    """Result from a single model in comparison"""
    model_name: str
    prediction: PredictionResult
    
    
class ComparisonResponse(BaseModel):
    """Response for model comparison endpoint"""
    success: bool = Field(default=True)
    results: List[ModelComparisonResult]
    consensus: str = Field(..., description="Whether models agree")
    consensus_class: Optional[str] = Field(None, description="Consensus class if models agree")
    processing_time_ms: float
    timestamp: datetime = Field(default_factory=datetime.now)


class ModelInfo(BaseModel):
    """Information about a single model"""
    name: str
    display_name: str
    description: str
    architecture: str
    parameters: int
    input_shape: List[int]
    is_loaded: bool
    accuracy: Optional[float] = None
    
    
class ModelListResponse(BaseModel):
    """Response for listing available models"""
    success: bool = Field(default=True)
    models: List[ModelInfo]
    total_models: int


class PatientInfo(BaseModel):
    """Patient information for report"""
    name: Optional[str] = None
    age: Optional[str] = None
    patient_id: Optional[str] = None
    scan_date: Optional[str] = None


class ReportRequest(BaseModel):
    """Request for generating a report"""
    model_name: str = Field(default="custom_cnn", description="Primary model for report")
    include_comparison: bool = Field(default=True, description="Include multi-model comparison")
    patient_info: Optional[PatientInfo] = None


class HealthResponse(BaseModel):
    """Health check response"""
    status: str = Field(default="healthy")
    version: str = Field(default="1.0.0")
    models_loaded: int
    timestamp: datetime = Field(default_factory=datetime.now)


class ErrorResponse(BaseModel):
    """Error response"""
    success: bool = Field(default=False)
    error: str
    detail: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.now)
