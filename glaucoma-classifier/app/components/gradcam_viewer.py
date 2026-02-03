"""
Grad-CAM visualization component
"""
import streamlit as st
import numpy as np
from typing import Dict, Optional
from PIL import Image


def render_gradcam(
    original_image: np.ndarray,
    gradcam_overlay: np.ndarray,
    model_name: str = "Model"
) -> None:
    """
    Render Grad-CAM visualization with original image comparison
    
    Args:
        original_image: Original fundus image
        gradcam_overlay: Grad-CAM overlay image
        model_name: Name of the model used
    """
    st.markdown("### 🔍 Grad-CAM Visualization")
    
    st.markdown("""
    <p style="color: #8892b0; margin-bottom: 1rem;">
        Grad-CAM (Gradient-weighted Class Activation Mapping) shows which regions 
        of the image the AI focused on when making its prediction. 
        <strong style="color: #f44336;">Warmer colors (red/yellow)</strong> indicate 
        areas of higher importance.
    </p>
    """, unsafe_allow_html=True)
    
    # Side-by-side comparison
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div style="text-align: center; margin-bottom: 0.5rem;">
            <span style="color: #64ffda; font-weight: 600;">Original Image</span>
        </div>
        """, unsafe_allow_html=True)
        
        # Ensure correct format
        if original_image.max() <= 1.0:
            display_original = (original_image * 255).astype(np.uint8)
        else:
            display_original = original_image.astype(np.uint8)
        
        st.image(display_original, use_container_width=True)
    
    with col2:
        st.markdown(f"""
        <div style="text-align: center; margin-bottom: 0.5rem;">
            <span style="color: #64ffda; font-weight: 600;">AI Attention Map</span>
        </div>
        """, unsafe_allow_html=True)
        
        # Ensure correct format
        if gradcam_overlay.max() <= 1.0:
            display_gradcam = (gradcam_overlay * 255).astype(np.uint8)
        else:
            display_gradcam = gradcam_overlay.astype(np.uint8)
        
        st.image(display_gradcam, use_container_width=True)
    
    # Interpretation guide
    with st.expander("📖 How to Interpret Grad-CAM"):
        st.markdown("""
        **Understanding the Heatmap:**
        
        The Grad-CAM visualization uses a color gradient to show importance:
        
        - 🔴 **Red/Yellow regions**: High importance - these areas strongly influenced the prediction
        - 🟢 **Green regions**: Moderate importance
        - 🔵 **Blue regions**: Low importance - minimal influence on the decision
        
        **For Glaucoma Detection:**
        
        The model typically focuses on:
        - **Optic disc** - Looking for cupping and disc damage
        - **Neuroretinal rim** - Checking for thinning
        - **Peripapillary region** - Assessing nerve fiber layer
        
        **Note:** A well-trained model should show attention primarily around 
        the optic disc area, which is the key region for glaucoma diagnosis.
        """)
    
    # Color scale legend
    st.markdown("""
    <div style="
        display: flex;
        justify-content: center;
        align-items: center;
        margin: 1rem 0;
        padding: 0.5rem;
        background: rgba(17, 34, 64, 0.5);
        border-radius: 8px;
    ">
        <span style="color: #8892b0; margin-right: 1rem;">Importance:</span>
        <div style="
            width: 200px;
            height: 20px;
            background: linear-gradient(90deg, #0000ff, #00ffff, #00ff00, #ffff00, #ff0000);
            border-radius: 4px;
        "></div>
        <span style="color: #8892b0; margin-left: 0.5rem;">Low</span>
        <span style="color: #8892b0; margin: 0 0.5rem;">→</span>
        <span style="color: #8892b0;">High</span>
    </div>
    """, unsafe_allow_html=True)


def render_multi_model_gradcam(
    original_image: np.ndarray,
    gradcam_results: Dict[str, np.ndarray]
) -> None:
    """
    Render Grad-CAM visualizations from multiple models
    
    Args:
        original_image: Original fundus image
        gradcam_results: Dict of model_name -> gradcam_overlay
    """
    st.markdown("### 🔍 Multi-Model Attention Maps")
    
    st.markdown("""
    <p style="color: #8892b0;">
        Compare how different models focus on different regions of the image.
    </p>
    """, unsafe_allow_html=True)
    
    model_display_names = {
        "custom_cnn": "GlaucomaNet",
        "resnet50": "ResNet50",
        "efficientnet": "EfficientNet"
    }
    
    # Create columns for each model
    num_models = len(gradcam_results) + 1  # +1 for original
    cols = st.columns(num_models)
    
    # Original image in first column
    with cols[0]:
        st.markdown("""
        <div style="text-align: center; margin-bottom: 0.5rem;">
            <span style="color: #64ffda; font-weight: 600; font-size: 0.85rem;">Original</span>
        </div>
        """, unsafe_allow_html=True)
        
        if original_image.max() <= 1.0:
            display_img = (original_image * 255).astype(np.uint8)
        else:
            display_img = original_image.astype(np.uint8)
        
        st.image(display_img, use_container_width=True)
    
    # Grad-CAM from each model
    for i, (model_name, gradcam_img) in enumerate(gradcam_results.items(), 1):
        with cols[i]:
            display_name = model_display_names.get(model_name, model_name)
            st.markdown(f"""
            <div style="text-align: center; margin-bottom: 0.5rem;">
                <span style="color: #64ffda; font-weight: 600; font-size: 0.85rem;">{display_name}</span>
            </div>
            """, unsafe_allow_html=True)
            
            if gradcam_img.max() <= 1.0:
                display_img = (gradcam_img * 255).astype(np.uint8)
            else:
                display_img = gradcam_img.astype(np.uint8)
            
            st.image(display_img, use_container_width=True)
