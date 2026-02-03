"""
API Routes
"""
from .predict import router as predict_router
from .report import router as report_router

__all__ = ["predict_router", "report_router"]
