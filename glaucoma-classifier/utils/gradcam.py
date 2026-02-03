"""
Grad-CAM (Gradient-weighted Class Activation Mapping) Implementation

Provides visual explanations for CNN predictions by highlighting
important regions in the input image.
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import Model
import cv2
from typing import Tuple, Optional, List, Union
from PIL import Image

import sys
sys.path.append("..")
from config import IMAGE_SIZE


class GradCAM:
    """
    Grad-CAM implementation for model explainability
    
    Generates heatmaps showing which parts of the image
    contributed most to the model's prediction.
    """
    
    def __init__(self, model: Model, layer_name: Optional[str] = None):
        """
        Initialize Grad-CAM
        
        Args:
            model: Keras model to explain
            layer_name: Name of the convolutional layer to use.
                       If None, automatically finds the last conv layer.
        """
        self.model = model
        self.layer_name = layer_name or self._find_last_conv_layer()
        
        # Create gradient model
        self.grad_model = self._create_grad_model()
    
    def _find_last_conv_layer(self) -> str:
        """Find the last convolutional layer in the model"""
        for layer in reversed(self.model.layers):
            # Check for Conv2D layers
            if isinstance(layer, tf.keras.layers.Conv2D):
                return layer.name
            # Also check inside nested models (e.g., base models)
            if hasattr(layer, 'layers'):
                for nested_layer in reversed(layer.layers):
                    if isinstance(nested_layer, tf.keras.layers.Conv2D):
                        return f"{layer.name}/{nested_layer.name}"
        
        raise ValueError("Could not find any convolutional layer in the model")
    
    def _create_grad_model(self) -> Model:
        """Create a model that outputs both predictions and conv layer activations"""
        # Try to find the layer
        try:
            conv_layer = self.model.get_layer(self.layer_name)
        except ValueError:
            # Layer might be inside a nested model
            for layer in self.model.layers:
                if hasattr(layer, 'get_layer'):
                    try:
                        conv_layer = layer.get_layer(self.layer_name.split('/')[-1])
                        break
                    except ValueError:
                        continue
            else:
                raise ValueError(f"Layer {self.layer_name} not found")
        
        # Create gradient model
        grad_model = Model(
            inputs=self.model.inputs,
            outputs=[conv_layer.output, self.model.output]
        )
        
        return grad_model
    
    def compute_heatmap(
        self,
        image: np.ndarray,
        class_idx: Optional[int] = None,
        eps: float = 1e-8
    ) -> np.ndarray:
        """
        Compute Grad-CAM heatmap for an image
        
        Args:
            image: Input image (should be preprocessed and normalized)
            class_idx: Target class index. If None, uses predicted class.
            eps: Small constant for numerical stability
        
        Returns:
            Heatmap as numpy array (same size as input image)
        """
        # Ensure image has batch dimension
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)
        
        # Convert to tensor
        image_tensor = tf.cast(image, tf.float32)
        
        # Compute gradients
        with tf.GradientTape() as tape:
            tape.watch(image_tensor)
            conv_outputs, predictions = self.grad_model(image_tensor)
            
            if class_idx is None:
                class_idx = tf.argmax(predictions[0])
            
            class_channel = predictions[:, class_idx]
        
        # Get gradients of the class output w.r.t. conv layer output
        grads = tape.gradient(class_channel, conv_outputs)
        
        # Global average pooling of gradients
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        # Weight the conv outputs by the pooled gradients
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        
        # Apply ReLU
        heatmap = tf.maximum(heatmap, 0)
        
        # Normalize
        heatmap = heatmap / (tf.reduce_max(heatmap) + eps)
        
        return heatmap.numpy()
    
    def overlay_heatmap(
        self,
        image: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.4,
        colormap: int = cv2.COLORMAP_JET
    ) -> np.ndarray:
        """
        Overlay heatmap on original image
        
        Args:
            image: Original image (normalized or unnormalized)
            heatmap: Grad-CAM heatmap
            alpha: Transparency of heatmap overlay
            colormap: OpenCV colormap to use
        
        Returns:
            Image with heatmap overlay
        """
        # Ensure image is in correct format
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        
        # Resize heatmap to match image size
        heatmap_resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
        
        # Convert heatmap to RGB
        heatmap_colored = cv2.applyColorMap(
            np.uint8(255 * heatmap_resized), colormap
        )
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        # Overlay
        overlaid = cv2.addWeighted(image, 1 - alpha, heatmap_colored, alpha, 0)
        
        return overlaid
    
    def generate_explanation(
        self,
        image: np.ndarray,
        class_idx: Optional[int] = None,
        return_heatmap: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Generate complete Grad-CAM explanation
        
        Args:
            image: Input image (preprocessed)
            class_idx: Target class index
            return_heatmap: Whether to also return the raw heatmap
        
        Returns:
            Overlay image, and optionally the raw heatmap
        """
        heatmap = self.compute_heatmap(image, class_idx)
        overlay = self.overlay_heatmap(image, heatmap)
        
        if return_heatmap:
            return overlay, heatmap
        return overlay


def get_gradcam_for_models(
    models_dict: dict,
    image: np.ndarray,
    layer_names: Optional[dict] = None
) -> dict:
    """
    Generate Grad-CAM explanations for multiple models
    
    Args:
        models_dict: Dict of model_name -> model
        image: Input image
        layer_names: Optional dict of model_name -> layer_name
    
    Returns:
        Dict of model_name -> (overlay, heatmap, prediction)
    """
    results = {}
    
    for model_name, model in models_dict.items():
        layer_name = layer_names.get(model_name) if layer_names else None
        
        # Create Grad-CAM instance
        gradcam = GradCAM(model, layer_name)
        
        # Get prediction
        pred = model.predict(np.expand_dims(image, axis=0), verbose=0)[0]
        class_idx = np.argmax(pred)
        confidence = pred[class_idx]
        
        # Generate explanation
        overlay, heatmap = gradcam.generate_explanation(
            image, class_idx, return_heatmap=True
        )
        
        results[model_name] = {
            "overlay": overlay,
            "heatmap": heatmap,
            "prediction": class_idx,
            "confidence": confidence,
            "probabilities": pred
        }
    
    return results


def create_side_by_side_comparison(
    original: np.ndarray,
    gradcam_results: dict,
    class_names: List[str]
) -> np.ndarray:
    """
    Create a side-by-side comparison image
    
    Args:
        original: Original image
        gradcam_results: Results from get_gradcam_for_models
        class_names: List of class names
    
    Returns:
        Combined comparison image
    """
    # Ensure original is uint8
    if original.max() <= 1.0:
        original = (original * 255).astype(np.uint8)
    
    # Resize all images to same size
    target_size = (224, 224)
    original_resized = cv2.resize(original, target_size)
    
    # Create list of images with labels
    images = [original_resized]
    
    for model_name, result in gradcam_results.items():
        overlay = cv2.resize(result["overlay"], target_size)
        
        # Add text label
        label = f"{model_name}: {class_names[result['prediction']]} ({result['confidence']:.1%})"
        cv2.putText(overlay, label, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.4, (255, 255, 255), 1, cv2.LINE_AA)
        
        images.append(overlay)
    
    # Concatenate horizontally
    comparison = np.hstack(images)
    
    return comparison
