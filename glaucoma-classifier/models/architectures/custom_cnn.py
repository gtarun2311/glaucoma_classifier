"""
Custom CNN Architecture for Glaucoma Classification

A lightweight 4-block CNN architecture designed specifically for 
retinal fundus image classification with batch normalization and dropout.
"""
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from typing import Tuple

import sys
sys.path.append("../..")
from config import INPUT_SHAPE, NUM_CLASSES


def conv_block(
    x: tf.Tensor,
    filters: int,
    kernel_size: Tuple[int, int] = (3, 3),
    strides: Tuple[int, int] = (1, 1),
    use_batch_norm: bool = True,
    dropout_rate: float = 0.0,
    name: str = None
) -> tf.Tensor:
    """
    Convolutional block with optional batch normalization and dropout
    """
    prefix = f"{name}_" if name else ""
    
    x = layers.Conv2D(
        filters=filters,
        kernel_size=kernel_size,
        strides=strides,
        padding="same",
        kernel_regularizer=regularizers.l2(0.001),
        name=f"{prefix}conv"
    )(x)
    
    if use_batch_norm:
        x = layers.BatchNormalization(name=f"{prefix}bn")(x)
    
    x = layers.ReLU(name=f"{prefix}relu")(x)
    
    if dropout_rate > 0:
        x = layers.Dropout(dropout_rate, name=f"{prefix}dropout")(x)
    
    return x


def create_custom_cnn(
    input_shape: Tuple[int, int, int] = INPUT_SHAPE,
    num_classes: int = NUM_CLASSES,
    dropout_rate: float = 0.5,
    name: str = "GlaucomaNet"
) -> models.Model:
    """
    Create a custom CNN model for glaucoma classification
    
    Architecture:
    - 4 convolutional blocks with increasing filters (32 -> 64 -> 128 -> 256)
    - Each block: Conv2D -> BatchNorm -> ReLU -> MaxPool
    - Global Average Pooling
    - Dense layers with dropout
    - Softmax output
    
    Args:
        input_shape: Input image shape (height, width, channels)
        num_classes: Number of output classes
        dropout_rate: Dropout rate for regularization
        name: Model name
    
    Returns:
        Compiled Keras model
    """
    inputs = layers.Input(shape=input_shape, name="input_image")
    
    # Block 1: 32 filters
    x = conv_block(inputs, filters=32, name="block1_conv1")
    x = conv_block(x, filters=32, name="block1_conv2")
    x = layers.MaxPooling2D(pool_size=(2, 2), name="block1_pool")(x)
    
    # Block 2: 64 filters
    x = conv_block(x, filters=64, name="block2_conv1")
    x = conv_block(x, filters=64, name="block2_conv2")
    x = layers.MaxPooling2D(pool_size=(2, 2), name="block2_pool")(x)
    
    # Block 3: 128 filters
    x = conv_block(x, filters=128, name="block3_conv1")
    x = conv_block(x, filters=128, name="block3_conv2")
    x = layers.MaxPooling2D(pool_size=(2, 2), name="block3_pool")(x)
    
    # Block 4: 256 filters
    x = conv_block(x, filters=256, name="block4_conv1")
    x = conv_block(x, filters=256, dropout_rate=0.3, name="block4_conv2")
    x = layers.MaxPooling2D(pool_size=(2, 2), name="block4_pool")(x)
    
    # Global Average Pooling
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    
    # Dense layers
    x = layers.Dense(512, kernel_regularizer=regularizers.l2(0.001), name="dense1")(x)
    x = layers.BatchNormalization(name="dense1_bn")(x)
    x = layers.ReLU(name="dense1_relu")(x)
    x = layers.Dropout(dropout_rate, name="dense1_dropout")(x)
    
    x = layers.Dense(256, kernel_regularizer=regularizers.l2(0.001), name="dense2")(x)
    x = layers.BatchNormalization(name="dense2_bn")(x)
    x = layers.ReLU(name="dense2_relu")(x)
    x = layers.Dropout(dropout_rate * 0.6, name="dense2_dropout")(x)
    
    # Output layer
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    
    # Create model
    model = models.Model(inputs=inputs, outputs=outputs, name=name)
    
    return model


def get_model_summary(model: models.Model) -> str:
    """Get model summary as string"""
    stringlist = []
    model.summary(print_fn=lambda x: stringlist.append(x))
    return "\n".join(stringlist)


if __name__ == "__main__":
    # Test model creation
    model = create_custom_cnn()
    model.summary()
    
    # Count parameters
    total_params = model.count_params()
    print(f"\nTotal parameters: {total_params:,}")
