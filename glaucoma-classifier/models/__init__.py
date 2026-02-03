"""
Model architectures for Glaucoma Classification
"""
from .architectures.custom_cnn import create_custom_cnn
from .architectures.resnet_model import create_resnet50_model
from .architectures.efficientnet_model import create_efficientnet_model

__all__ = [
    "create_custom_cnn",
    "create_resnet50_model",
    "create_efficientnet_model",
]
