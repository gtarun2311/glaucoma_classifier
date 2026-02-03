"""
Glaucoma Classification System - Streamlit Application

A modern, dark-themed web interface for AI-powered glaucoma screening
from retinal fundus images.
"""
import sys
from pathlib import Path
import io

import streamlit as st
import numpy as np
from PIL import Image

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from config import CLASS_NAMES, MODELS_DIR, IMAGE_SIZE
from utils.preprocessing import preprocess_image
from utils.gradcam import GradCAM
from utils.report_generator import ReportGenerator

# Import components
from app.components import (
    render_sidebar,
    render_upload_section,
    render_results,
    render_gradcam
)
from app.components.results import render_comparison_results, render_recommendations
from app.components.gradcam_viewer import render_multi_model_gradcam

# Page configuration
st.set_page_config(
    page_title="GlaucomaAI - Retinal Screening",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load custom CSS
def load_css():
    css_file = Path(__file__).parent / "styles" / "theme.css"
    if css_file.exists():
        with open(css_file) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    
    # Additional inline styles for better compatibility
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600;700&display=swap');
    
    .stApp {
        background: linear-gradient(135deg, #0a192f 0%, #112240 50%, #0a192f 100%);
    }
    
    .main .block-container {
        padding-top: 2rem;
        max-width: 1200px;
    }
    
    h1, h2, h3 {
        font-family: 'IBM Plex Sans', sans-serif !important;
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0a192f 0%, #112240 100%);
    }
    </style>
    """, unsafe_allow_html=True)


# Cache model loading
@st.cache_resource
def load_model(model_name: str):
    """Load and cache the model"""
    import tensorflow as tf
    
    model_path = MODELS_DIR / f"{model_name}.h5"
    
    if model_path.exists():
        return tf.keras.models.load_model(str(model_path))
    else:
        # Return a freshly created model (not trained)
        from models.architectures import (
            create_custom_cnn,
            create_resnet50_model,
            create_efficientnet_model
        )
        
        if model_name == "custom_cnn":
            return create_custom_cnn()
        elif model_name == "resnet50":
            return create_resnet50_model()
        elif model_name == "efficientnet":
            return create_efficientnet_model()
        else:
            raise ValueError(f"Unknown model: {model_name}")


def main():
    """Main application entry point"""
    
    # Load CSS
    load_css()
    
    # Render sidebar and get settings
    settings = render_sidebar()
    
    # Main content area
    st.markdown("""
    <div style="text-align: center; padding: 1rem 0 2rem 0;">
        <h1 style="
            font-size: 3rem; 
            background: linear-gradient(90deg, #64ffda, #00bcd4);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.5rem;
        ">
            🔬 Glaucoma Classification System
        </h1>
        <p style="color: #8892b0; font-size: 1.1rem;">
            AI-Powered Retinal Fundus Analysis for Early Glaucoma Detection
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Upload section
    upload_result = render_upload_section()
    
    if upload_result is not None:
        image_array, image_bytes = upload_result
        
        # Process button
        st.markdown("<br>", unsafe_allow_html=True)
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            analyze_button = st.button(
                "🔍 Analyze Image",
                use_container_width=True,
                type="primary"
            )
        
        if analyze_button:
            with st.spinner("🔄 Analyzing image... This may take a moment."):
                
                # Preprocess image
                processed_image = preprocess_image(image_array)
                
                # Load primary model
                model = load_model(settings["model"])
                
                # Get prediction
                predictions = model.predict(
                    np.expand_dims(processed_image, axis=0),
                    verbose=0
                )[0]
                
                prediction = int(np.argmax(predictions))
                confidence = float(predictions[prediction])
                
                st.markdown("---")
                
                # Results section
                render_results(
                    prediction=prediction,
                    confidence=confidence,
                    probabilities=predictions,
                    model_name=settings["model"],
                    class_names=CLASS_NAMES
                )
                
                # Grad-CAM visualization
                if settings["show_gradcam"]:
                    try:
                        gradcam = GradCAM(model)
                        gradcam_overlay = gradcam.generate_explanation(processed_image)
                        
                        st.markdown("---")
                        render_gradcam(
                            original_image=processed_image,
                            gradcam_overlay=gradcam_overlay,
                            model_name=settings["model"]
                        )
                    except Exception as e:
                        st.warning(f"Could not generate Grad-CAM visualization: {str(e)}")
                
                # Multi-model comparison
                if settings["compare_models"]:
                    st.markdown("---")
                    
                    model_results = {}
                    gradcam_results = {}
                    
                    for m_name in ["custom_cnn", "resnet50", "efficientnet"]:
                        try:
                            m = load_model(m_name)
                            preds = m.predict(
                                np.expand_dims(processed_image, axis=0),
                                verbose=0
                            )[0]
                            
                            m_pred = int(np.argmax(preds))
                            model_results[m_name] = {
                                "prediction": m_pred,
                                "confidence": float(preds[m_pred]),
                                "probabilities": preds
                            }
                            
                            # Generate Grad-CAM for comparison
                            if settings["show_gradcam"]:
                                try:
                                    gc = GradCAM(m)
                                    gradcam_results[m_name] = gc.generate_explanation(processed_image)
                                except:
                                    pass
                                    
                        except Exception:
                            continue
                    
                    if model_results:
                        render_comparison_results(model_results, CLASS_NAMES)
                        
                        if gradcam_results and len(gradcam_results) > 1:
                            st.markdown("---")
                            render_multi_model_gradcam(processed_image, gradcam_results)
                
                # Recommendations
                st.markdown("---")
                render_recommendations(prediction, confidence)
                
                # PDF Report generation
                if settings["generate_pdf"]:
                    st.markdown("---")
                    st.markdown("### 📄 Download Report")
                    
                    try:
                        # Prepare images for report
                        original_for_report = (processed_image * 255).astype(np.uint8) if processed_image.max() <= 1.0 else processed_image.astype(np.uint8)
                        
                        # Get Grad-CAM for report
                        try:
                            gradcam = GradCAM(model)
                            gradcam_for_report = gradcam.generate_explanation(processed_image)
                        except:
                            gradcam_for_report = original_for_report
                        
                        # Prepare model results for report
                        report_model_results = None
                        if settings["compare_models"] and model_results:
                            report_model_results = model_results
                        
                        # Generate PDF
                        generator = ReportGenerator()
                        pdf_bytes = generator.generate_report(
                            original_image=original_for_report,
                            gradcam_image=gradcam_for_report,
                            prediction=prediction,
                            confidence=confidence,
                            model_name=settings["model"],
                            model_results=report_model_results,
                            patient_info=settings.get("patient_info")
                        )
                        
                        # Download button
                        col1, col2, col3 = st.columns([1, 2, 1])
                        with col2:
                            st.download_button(
                                label="📥 Download PDF Report",
                                data=pdf_bytes,
                                file_name="glaucoma_screening_report.pdf",
                                mime="application/pdf",
                                use_container_width=True
                            )
                        
                        st.success("✅ Report generated successfully!")
                        
                    except Exception as e:
                        st.error(f"Failed to generate PDF report: {str(e)}")
    
    # Footer
    st.markdown("""
    <div style="
        text-align: center;
        padding: 2rem 0;
        margin-top: 3rem;
        border-top: 1px solid rgba(100, 255, 218, 0.1);
        color: #495670;
        font-size: 0.85rem;
    ">
        <p style="margin: 0;">
            <strong style="color: #8892b0;">Glaucoma Classification System v1.0</strong>
        </p>
        <p style="margin: 0.5rem 0 0 0;">
            Built with TensorFlow, FastAPI, and Streamlit | 
            For screening purposes only - not a medical diagnosis
        </p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
