"""
EfficientNetB0 Transfer Learning Model for Glaucoma Classification

Uses pre-trained EfficientNetB0 from ImageNet with custom classification head.
EfficientNet provides excellent accuracy with fewer parameters.
"""
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
from typing import Tuple, Optional

import sys
sys.path.append("../..")
from config import INPUT_SHAPE, NUM_CLASSES


def create_efficientnet_model(
    input_shape: Tuple[int, int, int] = INPUT_SHAPE,
    num_classes: int = NUM_CLASSES,
    weights: str = "imagenet",
    freeze_base: bool = False,
    fine_tune_from: Optional[int] = 200,
    dropout_rate: float = 0.5,
    name: str = "EfficientNet_Glaucoma"
) -> models.Model:
    """
    Create an EfficientNetB0-based model for glaucoma classification
    
    Architecture:
    - EfficientNetB0 base (pre-trained on ImageNet)
    - Global Average Pooling
    - Dense layers with dropout
    - Softmax output
    
    Args:
        input_shape: Input image shape
        num_classes: Number of output classes
        weights: Pre-trained weights to use ("imagenet" or None)
        freeze_base: Whether to freeze all base layers
        fine_tune_from: Layer index to start fine-tuning from (if not freeze_base)
        dropout_rate: Dropout rate for regularization
        name: Model name
    
    Returns:
        Keras model
    """
    # Load pre-trained EfficientNetB0
    base_model = EfficientNetB0(
        weights=weights,
        include_top=False,
        input_shape=input_shape
    )
    
    # Freeze layers based on configuration
    if freeze_base:
        base_model.trainable = False
    elif fine_tune_from is not None:
        # Freeze layers before fine_tune_from
        for layer in base_model.layers[:fine_tune_from]:
            layer.trainable = False
        for layer in base_model.layers[fine_tune_from:]:
            layer.trainable = True
    
    # Build model
    inputs = layers.Input(shape=input_shape, name="input_image")
    
    # EfficientNet has its own preprocessing built-in
    # But we can still apply rescaling
    x = inputs
    
    # Base model
    x = base_model(x, training=not freeze_base)
    
    # Classification head
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    
    x = layers.Dense(512, name="dense1")(x)
    x = layers.BatchNormalization(name="dense1_bn")(x)
    x = layers.ReLU(name="dense1_relu")(x)
    x = layers.Dropout(dropout_rate, name="dense1_dropout")(x)
    
    x = layers.Dense(256, name="dense2")(x)
    x = layers.BatchNormalization(name="dense2_bn")(x)
    x = layers.ReLU(name="dense2_relu")(x)
    x = layers.Dropout(dropout_rate * 0.6, name="dense2_dropout")(x)
    
    # Output layer
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    
    # Create model
    model = models.Model(inputs=inputs, outputs=outputs, name=name)
    
    return model


def get_trainable_params_info(model: models.Model) -> dict:
    """Get information about trainable parameters"""
    trainable_count = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    non_trainable_count = sum([tf.keras.backend.count_params(w) for w in model.non_trainable_weights])
    
    return {
        "trainable": trainable_count,
        "non_trainable": non_trainable_count,
        "total": trainable_count + non_trainable_count
    }


if __name__ == "__main__":
    # Test model creation
    model = create_efficientnet_model()
    model.summary()
    
    # Show trainable params
    params_info = get_trainable_params_info(model)
    print(f"\nTrainable parameters: {params_info['trainable']:,}")
    print(f"Non-trainable parameters: {params_info['non_trainable']:,}")
    print(f"Total parameters: {params_info['total']:,}")
