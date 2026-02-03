"""
Sidebar component for model selection and settings
"""
import streamlit as st
from typing import Dict, Tuple


def render_sidebar() -> Dict:
    """
    Render the sidebar with model selection and settings
    
    Returns:
        Dict containing all sidebar settings
    """
    with st.sidebar:
        # Logo/Title
        st.markdown("""
        <div style="text-align: center; padding: 1rem 0;">
            <h1 style="font-size: 1.5rem; margin: 0;">🔬 GlaucomaAI</h1>
            <p style="font-size: 0.8rem; margin-top: 0.5rem;">AI-Powered Eye Screening</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Model Selection
        st.markdown("### 🤖 Model Selection")
        
        model_options = {
            "custom_cnn": "GlaucomaNet (Custom CNN)",
            "resnet50": "ResNet50 (Transfer Learning)",
            "efficientnet": "EfficientNetB0 (Efficient)"
        }
        
        selected_model = st.selectbox(
            "Choose Classification Model",
            options=list(model_options.keys()),
            format_func=lambda x: model_options[x],
            help="Select the deep learning model for classification"
        )
        
        # Model info expander
        with st.expander("ℹ️ Model Information"):
            model_info = {
                "custom_cnn": {
                    "name": "GlaucomaNet",
                    "params": "~2.5M",
                    "desc": "Custom lightweight CNN designed specifically for retinal image classification. Fast and efficient."
                },
                "resnet50": {
                    "name": "ResNet50",
                    "params": "~25M",
                    "desc": "Deep residual network pre-trained on ImageNet. Excellent feature extraction capabilities."
                },
                "efficientnet": {
                    "name": "EfficientNetB0",
                    "params": "~5.5M",
                    "desc": "Efficient architecture with compound scaling. Great balance of accuracy and speed."
                }
            }
            
            info = model_info[selected_model]
            st.markdown(f"**{info['name']}**")
            st.markdown(f"Parameters: {info['params']}")
            st.markdown(f"_{info['desc']}_")
        
        st.markdown("---")
        
        # Analysis Settings
        st.markdown("### ⚙️ Analysis Settings")
        
        # Confidence threshold
        confidence_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.5,
            max_value=0.99,
            value=0.7,
            step=0.01,
            help="Minimum confidence for positive classification"
        )
        
        # Enable comparison mode
        compare_models = st.checkbox(
            "Compare All Models",
            value=True,
            help="Run prediction on all models for comparison"
        )
        
        # Enable Grad-CAM
        show_gradcam = st.checkbox(
            "Show Grad-CAM Visualization",
            value=True,
            help="Display AI attention heatmap"
        )
        
        st.markdown("---")
        
        # Report Settings
        st.markdown("### 📄 Report Settings")
        
        generate_pdf = st.checkbox(
            "Generate PDF Report",
            value=True,
            help="Create downloadable PDF report"
        )
        
        if generate_pdf:
            st.markdown("**Patient Information (Optional)**")
            patient_name = st.text_input("Patient Name", placeholder="John Doe")
            patient_age = st.text_input("Patient Age", placeholder="45")
            patient_id = st.text_input("Patient ID", placeholder="PAT-001")
        else:
            patient_name = None
            patient_age = None
            patient_id = None
        
        st.markdown("---")
        
        # About section
        with st.expander("📖 About"):
            st.markdown("""
            **Glaucoma Classification System v1.0**
            
            This AI-powered system analyzes retinal fundus images 
            to screen for signs of glaucoma.
            
            **Features:**
            - Multiple deep learning models
            - Grad-CAM explainability
            - PDF report generation
            - Multi-model comparison
            
            **Disclaimer:**
            This tool is for screening purposes only 
            and does not replace professional medical diagnosis.
            """)
        
        # Footer
        st.markdown("""
        <div style="text-align: center; padding-top: 1rem; font-size: 0.7rem; color: #8892b0;">
            © 2024 GlaucomaAI<br>
            Built with ❤️ using Streamlit
        </div>
        """, unsafe_allow_html=True)
    
    return {
        "model": selected_model,
        "confidence_threshold": confidence_threshold,
        "compare_models": compare_models,
        "show_gradcam": show_gradcam,
        "generate_pdf": generate_pdf,
        "patient_info": {
            "name": patient_name,
            "age": patient_age,
            "patient_id": patient_id
        } if generate_pdf else None
    }
