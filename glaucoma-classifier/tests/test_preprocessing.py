"""
Tests for image preprocessing utilities
"""
import pytest
import numpy as np
from PIL import Image
import io

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from config import IMAGE_SIZE
from utils.preprocessing import (
    preprocess_image,
    apply_clahe,
    normalize_image,
    denormalize_image,
    preprocess_from_bytes
)


@pytest.fixture
def sample_rgb_image():
    """Create a sample RGB image"""
    return np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)


@pytest.fixture
def sample_grayscale_image():
    """Create a sample grayscale image"""
    return np.random.randint(0, 255, (300, 400), dtype=np.uint8)


@pytest.fixture
def sample_image_bytes():
    """Create sample image as bytes"""
    img = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
    pil_img = Image.fromarray(img)
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    buffer.seek(0)
    return buffer.read()


class TestPreprocessImage:
    """Tests for preprocess_image function"""
    
    def test_output_shape(self, sample_rgb_image):
        """Test output has correct shape"""
        result = preprocess_image(sample_rgb_image)
        assert result.shape == (*IMAGE_SIZE, 3)
    
    def test_normalized_output(self, sample_rgb_image):
        """Test output is normalized to [0, 1]"""
        result = preprocess_image(sample_rgb_image, normalize=True)
        assert result.min() >= 0
        assert result.max() <= 1
    
    def test_unnormalized_output(self, sample_rgb_image):
        """Test unnormalized output stays in [0, 255]"""
        result = preprocess_image(sample_rgb_image, normalize=False)
        assert result.max() <= 255
    
    def test_grayscale_conversion(self, sample_grayscale_image):
        """Test grayscale images are converted to RGB"""
        result = preprocess_image(sample_grayscale_image)
        assert result.shape == (*IMAGE_SIZE, 3)
    
    def test_pil_image_input(self, sample_rgb_image):
        """Test PIL Image input is handled correctly"""
        pil_img = Image.fromarray(sample_rgb_image)
        result = preprocess_image(pil_img)
        assert result.shape == (*IMAGE_SIZE, 3)
    
    def test_rgba_image(self):
        """Test RGBA images are converted correctly"""
        rgba_img = np.random.randint(0, 255, (300, 400, 4), dtype=np.uint8)
        result = preprocess_image(rgba_img)
        assert result.shape == (*IMAGE_SIZE, 3)


class TestCLAHE:
    """Tests for CLAHE enhancement"""
    
    def test_clahe_output_shape(self, sample_rgb_image):
        """Test CLAHE maintains shape"""
        result = apply_clahe(sample_rgb_image)
        assert result.shape == sample_rgb_image.shape
    
    def test_clahe_output_range(self, sample_rgb_image):
        """Test CLAHE output is in valid range"""
        result = apply_clahe(sample_rgb_image)
        assert result.min() >= 0
        assert result.max() <= 255


class TestNormalization:
    """Tests for normalization functions"""
    
    def test_normalize(self, sample_rgb_image):
        """Test normalize function"""
        result = normalize_image(sample_rgb_image)
        assert result.min() >= 0
        assert result.max() <= 1
        assert result.dtype == np.float32
    
    def test_denormalize(self):
        """Test denormalize function"""
        normalized = np.random.rand(100, 100, 3).astype(np.float32)
        result = denormalize_image(normalized)
        assert result.min() >= 0
        assert result.max() <= 255
        assert result.dtype == np.uint8
    
    def test_normalize_denormalize_roundtrip(self, sample_rgb_image):
        """Test normalize -> denormalize preserves values"""
        normalized = normalize_image(sample_rgb_image)
        denormalized = denormalize_image(normalized)
        
        # Allow for small rounding errors
        np.testing.assert_array_almost_equal(
            sample_rgb_image.astype(float),
            denormalized.astype(float),
            decimal=0
        )


class TestPreprocessFromBytes:
    """Tests for preprocessing from bytes"""
    
    def test_from_bytes(self, sample_image_bytes):
        """Test preprocessing from bytes"""
        result = preprocess_from_bytes(sample_image_bytes)
        assert result.shape == (*IMAGE_SIZE, 3)
        assert result.min() >= 0
        assert result.max() <= 1


# Run tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
