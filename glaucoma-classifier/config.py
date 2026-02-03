"""
Configuration settings for Glaucoma Classification System
"""
import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models" / "saved_models"
ASSETS_DIR = BASE_DIR / "assets"

# Create directories if they don't exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_DIR.mkdir(parents=True, exist_ok=True)
(DATA_DIR / "raw").mkdir(exist_ok=True)
(DATA_DIR / "processed").mkdir(exist_ok=True)

# Image settings
IMAGE_SIZE = (224, 224)
CHANNELS = 3
INPUT_SHAPE = (*IMAGE_SIZE, CHANNELS)

# Model settings
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.0001
VALIDATION_SPLIT = 0.2
RANDOM_SEED = 42

# Class labels
CLASS_NAMES = ["Normal", "Glaucoma"]
NUM_CLASSES = len(CLASS_NAMES)

# Model paths
MODEL_PATHS = {
    "custom_cnn": MODELS_DIR / "custom_cnn.h5",
    "resnet50": MODELS_DIR / "resnet50.h5",
    "efficientnet": MODELS_DIR / "efficientnet.h5",
}

# API settings
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", 8000))

# Streamlit settings
STREAMLIT_PORT = int(os.getenv("STREAMLIT_PORT", 8501))

# Color scheme for UI
COLORS = {
    "primary": "#64ffda",
    "secondary": "#0a192f",
    "accent": "#00bcd4",
    "success": "#4caf50",
    "danger": "#f44336",
    "warning": "#ff9800",
    "text": "#e6f1ff",
    "text_secondary": "#8892b0",
}
