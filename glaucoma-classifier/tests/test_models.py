"""
Tests for model architectures
"""
import pytest
import numpy as np
import tensorflow as tf

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from config import INPUT_SHAPE, NUM_CLASSES
from models.architectures import (
    create_custom_cnn,
    create_resnet50_model,
    create_efficientnet_model
)


class TestCustomCNN:
    """Tests for custom CNN architecture"""
    
    def test_model_creation(self):
        """Test that model can be created"""
        model = create_custom_cnn()
        assert model is not None
        assert isinstance(model, tf.keras.Model)
    
    def test_input_shape(self):
        """Test model accepts correct input shape"""
        model = create_custom_cnn()
        assert model.input_shape == (None, *INPUT_SHAPE)
    
    def test_output_shape(self):
        """Test model outputs correct shape"""
        model = create_custom_cnn()
        assert model.output_shape == (None, NUM_CLASSES)
    
    def test_prediction(self):
        """Test model can make predictions"""
        model = create_custom_cnn()
        
        # Create random input
        x = np.random.rand(1, *INPUT_SHAPE).astype(np.float32)
        
        # Get prediction
        pred = model.predict(x, verbose=0)
        
        assert pred.shape == (1, NUM_CLASSES)
        assert np.allclose(pred.sum(), 1.0, atol=1e-5)  # Softmax sums to 1
        assert np.all(pred >= 0) and np.all(pred <= 1)


class TestResNet50:
    """Tests for ResNet50 model"""
    
    def test_model_creation(self):
        """Test that model can be created"""
        model = create_resnet50_model()
        assert model is not None
        assert isinstance(model, tf.keras.Model)
    
    def test_input_shape(self):
        """Test model accepts correct input shape"""
        model = create_resnet50_model()
        assert model.input_shape == (None, *INPUT_SHAPE)
    
    def test_output_shape(self):
        """Test model outputs correct shape"""
        model = create_resnet50_model()
        assert model.output_shape == (None, NUM_CLASSES)
    
    def test_prediction(self):
        """Test model can make predictions"""
        model = create_resnet50_model()
        
        x = np.random.rand(1, *INPUT_SHAPE).astype(np.float32)
        pred = model.predict(x, verbose=0)
        
        assert pred.shape == (1, NUM_CLASSES)
        assert np.allclose(pred.sum(), 1.0, atol=1e-5)


class TestEfficientNet:
    """Tests for EfficientNet model"""
    
    def test_model_creation(self):
        """Test that model can be created"""
        model = create_efficientnet_model()
        assert model is not None
        assert isinstance(model, tf.keras.Model)
    
    def test_input_shape(self):
        """Test model accepts correct input shape"""
        model = create_efficientnet_model()
        assert model.input_shape == (None, *INPUT_SHAPE)
    
    def test_output_shape(self):
        """Test model outputs correct shape"""
        model = create_efficientnet_model()
        assert model.output_shape == (None, NUM_CLASSES)
    
    def test_prediction(self):
        """Test model can make predictions"""
        model = create_efficientnet_model()
        
        x = np.random.rand(1, *INPUT_SHAPE).astype(np.float32)
        pred = model.predict(x, verbose=0)
        
        assert pred.shape == (1, NUM_CLASSES)
        assert np.allclose(pred.sum(), 1.0, atol=1e-5)


class TestModelConsistency:
    """Test consistency across all models"""
    
    def test_all_models_same_io_shape(self):
        """Test all models have same input/output shapes"""
        models = [
            create_custom_cnn(),
            create_resnet50_model(),
            create_efficientnet_model()
        ]
        
        input_shapes = [m.input_shape for m in models]
        output_shapes = [m.output_shape for m in models]
        
        # All input shapes should be the same
        assert all(s == input_shapes[0] for s in input_shapes)
        
        # All output shapes should be the same
        assert all(s == output_shapes[0] for s in output_shapes)
    
    def test_all_models_produce_valid_probabilities(self):
        """Test all models produce valid probability distributions"""
        models = [
            create_custom_cnn(),
            create_resnet50_model(),
            create_efficientnet_model()
        ]
        
        x = np.random.rand(5, *INPUT_SHAPE).astype(np.float32)
        
        for model in models:
            pred = model.predict(x, verbose=0)
            
            # Check shape
            assert pred.shape == (5, NUM_CLASSES)
            
            # Check valid probabilities
            assert np.all(pred >= 0)
            assert np.all(pred <= 1)
            
            # Check sums to 1
            row_sums = pred.sum(axis=1)
            assert np.allclose(row_sums, 1.0, atol=1e-5)


# Run tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
