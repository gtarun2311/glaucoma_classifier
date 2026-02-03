# 🔬 Glaucoma Classification System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109-green.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30-red.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

**AI-Powered Retinal Fundus Analysis for Early Glaucoma Detection**

[Features](#-features) • [Demo](#-demo) • [Installation](#-installation) • [Usage](#-usage) • [API](#-api-documentation) • [Models](#-model-architectures)

</div>

---

## 📋 Overview

Glaucoma is a leading cause of irreversible blindness worldwide, affecting over 70 million people. Early detection is crucial for preventing vision loss. This project implements a **deep learning-based classification system** that analyzes retinal fundus images to screen for glaucoma.

### Key Highlights

- 🧠 **Multiple AI Models**: Custom CNN, ResNet50, and EfficientNetB0 for robust predictions
- 🔍 **Explainable AI**: Grad-CAM visualizations show what the AI focuses on
- 📊 **Multi-Model Comparison**: Cross-validate predictions across different architectures
- 📄 **Professional Reports**: Generate downloadable PDF medical reports
- 🌐 **REST API**: Production-ready FastAPI backend for integration
- 🎨 **Modern UI**: Beautiful dark-themed Streamlit interface

---

## ✨ Features

### 🖼️ Image Analysis
- Retinal fundus image preprocessing with CLAHE enhancement
- Automatic noise reduction and feature enhancement
- Support for various image formats (JPG, PNG, BMP, TIFF)

### 🤖 Deep Learning Models
| Model | Parameters | Description |
|-------|------------|-------------|
| **GlaucomaNet** | ~2.5M | Custom lightweight CNN designed for this task |
| **ResNet50** | ~25M | Transfer learning with ImageNet pre-training |
| **EfficientNetB0** | ~5.5M | Efficient architecture with compound scaling |

### 🔍 Explainability
- **Grad-CAM Visualizations**: Understand model decisions
- **Attention Heatmaps**: See which regions influence predictions
- **Multi-model attention comparison**: Compare focus areas across models

### 📄 Report Generation
- Professional PDF reports with clinical styling
- Patient information integration
- Grad-CAM visualizations included
- Multi-model comparison tables
- Clinical recommendations

---

## 🎬 Demo

### Streamlit Interface
```
┌─────────────────────────────────────────────────────────────┐
│  🔬 Glaucoma Classification System                          │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  📤 Upload Retinal Fundus Image                             │
│  ┌─────────────────────────────────────────────┐           │
│  │                                             │           │
│  │         [Drag and drop image here]          │           │
│  │                                             │           │
│  └─────────────────────────────────────────────┘           │
│                                                             │
│  📊 Results                    🔍 Grad-CAM                  │
│  ┌──────────────────┐         ┌──────────────────┐         │
│  │   ✅ NORMAL      │         │  [Heatmap Image] │         │
│  │   95.3% conf     │         │                  │         │
│  └──────────────────┘         └──────────────────┘         │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

---

## 🚀 Installation

### Prerequisites
- Python 3.10+
- pip or conda
- 8GB+ RAM recommended
- GPU (optional, for faster inference)

### Quick Start

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/glaucoma-classifier.git
cd glaucoma-classifier
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Download dataset** (optional, for training)
```bash
# Download ACRIMA dataset from:
# https://figshare.com/s/c2d31f850af14c5b5232

# Place images in:
# data/raw/Normal/
# data/raw/Glaucoma/
```

### Docker Installation

```bash
# Build and run with Docker Compose
docker-compose up --build

# Or build manually
docker build -t glaucoma-classifier .
docker run -p 8000:8000 -p 8501:8501 glaucoma-classifier
```

---

## 📖 Usage

### Running the Streamlit App

```bash
streamlit run app/streamlit_app.py
```

Then open your browser at `http://localhost:8501`

### Running the API Server

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

API documentation available at `http://localhost:8000/docs`

### Training Models

```bash
# Train all models
python models/train.py --model all --data-dir data/processed --epochs 50

# Train specific model
python models/train.py --model custom_cnn --epochs 30

# With custom settings
python models/train.py \
    --model resnet50 \
    --data-dir data/processed \
    --epochs 50 \
    --batch-size 32 \
    --learning-rate 0.0001
```

### Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_api.py -v

# Run with coverage
pytest tests/ --cov=. --cov-report=html
```

---

## 🔌 API Documentation

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/v1/health` | Health check |
| `GET` | `/api/v1/models` | List available models |
| `POST` | `/api/v1/predict` | Single image prediction |
| `POST` | `/api/v1/predict/batch` | Batch prediction |
| `POST` | `/api/v1/predict/compare` | Compare all models |
| `POST` | `/api/v1/gradcam` | Generate Grad-CAM |
| `POST` | `/api/v1/report/generate` | Generate PDF report |
| `POST` | `/api/v1/report/preview` | Preview analysis |

### Example: Single Prediction

```python
import requests

url = "http://localhost:8000/api/v1/predict"
files = {"file": open("fundus_image.jpg", "rb")}
params = {"model_name": "custom_cnn"}

response = requests.post(url, files=files, params=params)
result = response.json()

print(f"Prediction: {result['prediction']['class_name']}")
print(f"Confidence: {result['prediction']['confidence']:.1%}")
```

### Example: Generate Report

```python
import requests

url = "http://localhost:8000/api/v1/report/generate"
files = {"file": open("fundus_image.jpg", "rb")}
data = {
    "model_name": "custom_cnn",
    "include_comparison": True,
    "patient_name": "John Doe",
    "patient_age": "45"
}

response = requests.post(url, files=files, data=data)

with open("report.pdf", "wb") as f:
    f.write(response.content)
```

---

## 🧠 Model Architectures

### Custom CNN (GlaucomaNet)

```
Input (224x224x3)
    │
    ▼
┌─────────────────┐
│ Conv Block 1    │  32 filters
│ Conv → BN → ReLU│
│ MaxPool 2x2     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Conv Block 2    │  64 filters
│ Conv → BN → ReLU│
│ MaxPool 2x2     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Conv Block 3    │  128 filters
│ Conv → BN → ReLU│
│ MaxPool 2x2     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Conv Block 4    │  256 filters
│ Conv → BN → ReLU│
│ MaxPool 2x2     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Global Avg Pool │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Dense 512       │
│ BN → ReLU       │
│ Dropout 0.5     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Dense 256       │
│ BN → ReLU       │
│ Dropout 0.3     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Output (Softmax)│  2 classes
└─────────────────┘
```

### Transfer Learning Models

**ResNet50** and **EfficientNetB0** use pre-trained ImageNet weights with custom classification heads:

- Base model (frozen or fine-tuned)
- Global Average Pooling
- Dense (512) → BatchNorm → ReLU → Dropout
- Dense (256) → BatchNorm → ReLU → Dropout
- Softmax Output

---

## 📁 Project Structure

```
glaucoma-classifier/
├── 📁 api/                      # FastAPI backend
│   ├── main.py                  # API entry point
│   ├── routes/
│   │   ├── predict.py           # Prediction endpoints
│   │   └── report.py            # Report endpoints
│   └── schemas/
│       └── models.py            # Pydantic schemas
│
├── 📁 app/                      # Streamlit frontend
│   ├── streamlit_app.py         # Main app
│   ├── components/
│   │   ├── sidebar.py           # Settings sidebar
│   │   ├── upload.py            # Image upload
│   │   ├── results.py           # Results display
│   │   └── gradcam_viewer.py    # Grad-CAM display
│   └── styles/
│       └── theme.css            # Custom dark theme
│
├── 📁 models/                   # Model definitions
│   ├── train.py                 # Training script
│   ├── architectures/
│   │   ├── custom_cnn.py        # GlaucomaNet
│   │   ├── resnet_model.py      # ResNet50
│   │   └── efficientnet_model.py# EfficientNetB0
│   └── saved_models/            # Trained weights
│
├── 📁 utils/                    # Utilities
│   ├── preprocessing.py         # Image preprocessing
│   ├── gradcam.py               # Grad-CAM implementation
│   ├── metrics.py               # Evaluation metrics
│   └── report_generator.py      # PDF generation
│
├── 📁 data/                     # Dataset directory
│   ├── raw/                     # Original images
│   └── processed/               # Preprocessed images
│
├── 📁 tests/                    # Test suite
│   ├── test_api.py              # API tests
│   ├── test_models.py           # Model tests
│   └── test_preprocessing.py    # Preprocessing tests
│
├── config.py                    # Configuration
├── requirements.txt             # Dependencies
├── Dockerfile                   # Docker image
├── docker-compose.yml           # Docker Compose
└── README.md                    # This file
```

---

## 📊 Dataset

This project is designed to work with the **ACRIMA dataset**:

- **705 fundus images** (396 glaucomatous, 309 normal)
- High-resolution color fundus photographs
- Publicly available for research

**Download**: [ACRIMA Dataset on Figshare](https://figshare.com/s/c2d31f850af14c5b5232)

### Preparing the Dataset

```bash
# After downloading, organize as:
data/
├── raw/
│   ├── Normal/
│   │   ├── Im001.jpg
│   │   ├── Im002.jpg
│   │   └── ...
│   └── Glaucoma/
│       ├── Im001.jpg
│       ├── Im002.jpg
│       └── ...
```

---

## 🔧 Configuration

Edit `config.py` to customize:

```python
# Image settings
IMAGE_SIZE = (224, 224)
CHANNELS = 3

# Training settings
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.0001
VALIDATION_SPLIT = 0.2

# Server settings
API_HOST = "0.0.0.0"
API_PORT = 8000
STREAMLIT_PORT = 8501
```

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## ⚠️ Disclaimer

**This system is for educational and screening purposes only.** It does NOT constitute a medical diagnosis. The results should be reviewed and validated by a qualified healthcare professional. AI predictions may be affected by image quality, patient-specific factors, and other variables. Always consult with an ophthalmologist for definitive diagnosis and treatment.

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- ACRIMA dataset creators for the fundus image dataset
- TensorFlow and Keras teams for the deep learning framework
- FastAPI and Streamlit teams for the web frameworks
- The medical imaging research community

---

<div align="center">

**Built with ❤️ for early glaucoma detection**

[⬆ Back to Top](#-glaucoma-classification-system)

</div>
