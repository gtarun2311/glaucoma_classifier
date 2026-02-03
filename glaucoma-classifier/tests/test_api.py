"""
API Tests for Glaucoma Classification System
"""
import pytest
import io
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from api.main import app


@pytest.fixture
def client():
    """Create test client"""
    return TestClient(app)


@pytest.fixture
def sample_image():
    """Create a sample test image"""
    # Create a random RGB image
    img_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    img = Image.fromarray(img_array)
    
    # Save to bytes
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    buffer.seek(0)
    
    return buffer


class TestHealthEndpoint:
    """Test health check endpoint"""
    
    def test_health_check(self, client):
        """Test that health endpoint returns 200"""
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data
        assert "models_loaded" in data


class TestRootEndpoint:
    """Test root endpoint"""
    
    def test_root(self, client):
        """Test root endpoint returns API info"""
        response = client.get("/")
        assert response.status_code == 200
        
        data = response.json()
        assert "name" in data
        assert "version" in data
        assert "documentation" in data


class TestModelsEndpoint:
    """Test models listing endpoint"""
    
    def test_list_models(self, client):
        """Test that models endpoint returns available models"""
        response = client.get("/api/v1/models")
        assert response.status_code == 200
        
        data = response.json()
        assert data["success"] == True
        assert "models" in data
        assert len(data["models"]) == 3  # custom_cnn, resnet50, efficientnet
        
        # Check model info structure
        for model in data["models"]:
            assert "name" in model
            assert "display_name" in model
            assert "description" in model
            assert "input_shape" in model


class TestPredictionEndpoint:
    """Test prediction endpoints"""
    
    def test_predict_single_image(self, client, sample_image):
        """Test single image prediction"""
        response = client.post(
            "/api/v1/predict",
            files={"file": ("test.png", sample_image, "image/png")},
            params={"model_name": "custom_cnn"}
        )
        
        assert response.status_code == 200
        
        data = response.json()
        assert data["success"] == True
        assert "prediction" in data
        assert "model_name" in data
        assert data["model_name"] == "custom_cnn"
        
        prediction = data["prediction"]
        assert "class_name" in prediction
        assert "class_id" in prediction
        assert "confidence" in prediction
        assert "probabilities" in prediction
        
        # Check valid class
        assert prediction["class_name"] in ["Normal", "Glaucoma"]
        assert prediction["class_id"] in [0, 1]
        assert 0 <= prediction["confidence"] <= 1
    
    def test_predict_invalid_file(self, client):
        """Test prediction with invalid file type"""
        # Create a text file instead of image
        text_buffer = io.BytesIO(b"This is not an image")
        
        response = client.post(
            "/api/v1/predict",
            files={"file": ("test.txt", text_buffer, "text/plain")}
        )
        
        assert response.status_code == 400
    
    def test_compare_models(self, client, sample_image):
        """Test model comparison endpoint"""
        response = client.post(
            "/api/v1/predict/compare",
            files={"file": ("test.png", sample_image, "image/png")}
        )
        
        assert response.status_code == 200
        
        data = response.json()
        assert data["success"] == True
        assert "results" in data
        assert "consensus" in data
        assert len(data["results"]) >= 1


class TestGradCAMEndpoint:
    """Test Grad-CAM endpoint"""
    
    def test_gradcam_generation(self, client, sample_image):
        """Test Grad-CAM image generation"""
        response = client.post(
            "/api/v1/gradcam",
            files={"file": ("test.png", sample_image, "image/png")},
            params={"model_name": "custom_cnn", "overlay": True}
        )
        
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/png"


class TestReportEndpoints:
    """Test report generation endpoints"""
    
    def test_preview_analysis(self, client, sample_image):
        """Test analysis preview endpoint"""
        response = client.post(
            "/api/v1/report/preview",
            files={"file": ("test.png", sample_image, "image/png")},
            data={"model_name": "custom_cnn"}
        )
        
        assert response.status_code == 200
        
        data = response.json()
        assert data["success"] == True
        assert "model_results" in data
        assert "consensus" in data
        assert "risk_assessment" in data
    
    def test_generate_report(self, client, sample_image):
        """Test PDF report generation"""
        response = client.post(
            "/api/v1/report/generate",
            files={"file": ("test.png", sample_image, "image/png")},
            data={
                "model_name": "custom_cnn",
                "include_comparison": True,
                "patient_name": "Test Patient",
                "patient_age": "45"
            }
        )
        
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/pdf"


class TestBatchPrediction:
    """Test batch prediction endpoint"""
    
    def test_batch_prediction(self, client):
        """Test batch prediction with multiple images"""
        # Create multiple test images
        images = []
        for i in range(3):
            img_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            img = Image.fromarray(img_array)
            buffer = io.BytesIO()
            img.save(buffer, format="PNG")
            buffer.seek(0)
            images.append(("files", (f"test_{i}.png", buffer, "image/png")))
        
        response = client.post(
            "/api/v1/predict/batch",
            files=images,
            params={"model_name": "custom_cnn"}
        )
        
        assert response.status_code == 200
        
        data = response.json()
        assert data["success"] == True
        assert "predictions" in data
        assert "total_images" in data
        assert "summary" in data


# Run tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
