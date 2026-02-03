"""
Image preprocessing pipeline for retinal fundus images
"""
import cv2
import numpy as np
from PIL import Image
import tensorflow as tf
from typing import Tuple, Union, Optional
import io

import sys
sys.path.append("..")
from config import IMAGE_SIZE, CHANNELS


def apply_clahe(image: np.ndarray, clip_limit: float = 2.0, tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
    """
    Apply Contrast Limited Adaptive Histogram Equalization (CLAHE)
    to enhance retinal vessel visibility
    """
    # Convert to LAB color space
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    
    # Split channels
    l, a, b = cv2.split(lab)
    
    # Apply CLAHE to L channel
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_clahe = clahe.apply(l)
    
    # Merge channels back
    lab_clahe = cv2.merge([l_clahe, a, b])
    
    # Convert back to RGB
    enhanced = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2RGB)
    
    return enhanced


def remove_black_borders(image: np.ndarray, threshold: int = 10) -> np.ndarray:
    """
    Remove black borders commonly found in fundus images
    """
    # Convert to grayscale for border detection
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    
    # Find non-black pixels
    coords = np.column_stack(np.where(gray > threshold))
    
    if len(coords) == 0:
        return image
    
    # Get bounding box
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    
    # Crop image
    cropped = image[y_min:y_max+1, x_min:x_max+1]
    
    return cropped


def normalize_image(image: np.ndarray) -> np.ndarray:
    """
    Normalize image to [0, 1] range
    """
    return image.astype(np.float32) / 255.0


def denormalize_image(image: np.ndarray) -> np.ndarray:
    """
    Denormalize image from [0, 1] to [0, 255]
    """
    return (image * 255).astype(np.uint8)


def preprocess_image(
    image: Union[np.ndarray, Image.Image],
    target_size: Tuple[int, int] = IMAGE_SIZE,
    apply_enhancement: bool = True,
    remove_borders: bool = True,
    normalize: bool = True
) -> np.ndarray:
    """
    Complete preprocessing pipeline for a single image
    
    Args:
        image: Input image as numpy array or PIL Image
        target_size: Target size for resizing
        apply_enhancement: Whether to apply CLAHE enhancement
        remove_borders: Whether to remove black borders
        normalize: Whether to normalize to [0, 1]
    
    Returns:
        Preprocessed image as numpy array
    """
    # Convert PIL Image to numpy array if needed
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    # Ensure RGB format
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    
    # Remove black borders
    if remove_borders:
        image = remove_black_borders(image)
    
    # Resize to target size
    image = cv2.resize(image, target_size, interpolation=cv2.INTER_LANCZOS4)
    
    # Apply CLAHE enhancement
    if apply_enhancement:
        image = apply_clahe(image)
    
    # Normalize
    if normalize:
        image = normalize_image(image)
    
    return image


def load_and_preprocess(
    image_path: str,
    target_size: Tuple[int, int] = IMAGE_SIZE,
    apply_enhancement: bool = True
) -> np.ndarray:
    """
    Load an image from path and preprocess it
    
    Args:
        image_path: Path to the image file
        target_size: Target size for resizing
        apply_enhancement: Whether to apply CLAHE enhancement
    
    Returns:
        Preprocessed image as numpy array
    """
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image from {image_path}")
    
    # Convert BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Preprocess
    return preprocess_image(image, target_size, apply_enhancement)


def preprocess_from_bytes(
    image_bytes: bytes,
    target_size: Tuple[int, int] = IMAGE_SIZE,
    apply_enhancement: bool = True
) -> np.ndarray:
    """
    Preprocess image from bytes (useful for API uploads)
    """
    # Convert bytes to PIL Image
    image = Image.open(io.BytesIO(image_bytes))
    image = image.convert("RGB")
    
    return preprocess_image(np.array(image), target_size, apply_enhancement)


def create_augmentation_pipeline() -> tf.keras.Sequential:
    """
    Create a data augmentation pipeline using Keras layers
    """
    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomRotation(0.2),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomFlip("vertical"),
        tf.keras.layers.RandomBrightness(0.1),
        tf.keras.layers.RandomContrast(0.1),
    ], name="augmentation")
    
    return augmentation


def create_data_generator(
    data_dir: str,
    batch_size: int = 32,
    target_size: Tuple[int, int] = IMAGE_SIZE,
    validation_split: float = 0.2,
    subset: str = "training",
    augment: bool = True,
    seed: int = 42
) -> tf.data.Dataset:
    """
    Create a TensorFlow data generator from directory
    
    Expected directory structure:
    data_dir/
        Normal/
            image1.jpg
            image2.jpg
        Glaucoma/
            image1.jpg
            image2.jpg
    """
    dataset = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=validation_split,
        subset=subset,
        seed=seed,
        image_size=target_size,
        batch_size=batch_size,
        label_mode="categorical"
    )
    
    # Normalize images
    normalization = tf.keras.layers.Rescaling(1./255)
    
    if augment and subset == "training":
        augmentation = create_augmentation_pipeline()
        dataset = dataset.map(
            lambda x, y: (augmentation(normalization(x), training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE
        )
    else:
        dataset = dataset.map(
            lambda x, y: (normalization(x), y),
            num_parallel_calls=tf.data.AUTOTUNE
        )
    
    # Optimize performance
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    
    return dataset
