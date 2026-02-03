"""
FastAPI Main Application

Glaucoma Classification System API
Provides endpoints for image prediction, model comparison, and report generation.
"""
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

from config import API_HOST, API_PORT, ASSETS_DIR
from api.routes import predict_router, report_router

# Create FastAPI app
app = FastAPI(
    title="Glaucoma Classification API",
    description="""
    ## AI-Powered Glaucoma Screening System
    
    This API provides endpoints for analyzing retinal fundus images to detect signs of glaucoma.
    
    ### Features
    - **Single Image Prediction**: Classify a single retinal image
    - **Batch Prediction**: Process multiple images at once
    - **Model Comparison**: Compare results from multiple AI models
    - **Grad-CAM Visualization**: Understand what the AI is looking at
    - **PDF Report Generation**: Generate professional medical reports
    
    ### Models Available
    - **Custom CNN (GlaucomaNet)**: Lightweight model designed for this task
    - **ResNet50**: Transfer learning with ResNet50
    - **EfficientNetB0**: Efficient and accurate transfer learning model
    
    ### Disclaimer
    This system is for screening purposes only and does not replace professional medical diagnosis.
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(predict_router)
app.include_router(report_router)

# Mount static files (if assets directory exists)
if ASSETS_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")


@app.get("/", tags=["root"])
async def root():
    """Root endpoint with API information"""
    return {
        "name": "Glaucoma Classification API",
        "version": "1.0.0",
        "description": "AI-powered glaucoma screening from retinal fundus images",
        "documentation": "/docs",
        "health": "/api/v1/health"
    }


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler"""
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": "Internal server error",
            "detail": str(exc)
        }
    )


def start_server():
    """Start the API server"""
    uvicorn.run(
        "api.main:app",
        host=API_HOST,
        port=API_PORT,
        reload=True
    )


if __name__ == "__main__":
    start_server()
