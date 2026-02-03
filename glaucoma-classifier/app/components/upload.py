"""
Image upload component
"""
import streamlit as st
from PIL import Image
import numpy as np
from typing import Optional, Tuple
import io


def render_upload_section() -> Optional[Tuple[np.ndarray, bytes]]:
    """
    Render the image upload section
    
    Returns:
        Tuple of (preprocessed image array, original bytes) or None if no image uploaded
    """
    st.markdown("""
    <div style="text-align: center; margin-bottom: 2rem;">
        <h2>📤 Upload Retinal Fundus Image</h2>
        <p style="color: #8892b0;">
            Upload a high-quality retinal fundus photograph for AI-powered glaucoma screening
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose an image file",
        type=["jpg", "jpeg", "png", "bmp", "tiff"],
        help="Supported formats: JPG, PNG, BMP, TIFF",
        label_visibility="collapsed"
    )
    
    if uploaded_file is not None:
        # Read image bytes
        image_bytes = uploaded_file.read()
        
        # Display preview
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.markdown("""
            <div style="text-align: center; margin: 1rem 0;">
                <p style="color: #64ffda; font-weight: 600;">📸 Image Preview</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Display image
            image = Image.open(io.BytesIO(image_bytes))
            st.image(image, use_container_width=True)
            
            # Image info
            st.markdown(f"""
            <div style="text-align: center; margin-top: 1rem; font-size: 0.85rem; color: #8892b0;">
                <strong>File:</strong> {uploaded_file.name}<br>
                <strong>Size:</strong> {image.size[0]} × {image.size[1]} pixels<br>
                <strong>Format:</strong> {image.format or 'Unknown'}
            </div>
            """, unsafe_allow_html=True)
        
        # Convert to numpy array
        image_array = np.array(image.convert("RGB"))
        
        return image_array, image_bytes
    
    else:
        # Show placeholder
        st.markdown("""
        <div style="
            text-align: center; 
            padding: 3rem; 
            border: 2px dashed rgba(100, 255, 218, 0.3);
            border-radius: 12px;
            background: rgba(17, 34, 64, 0.5);
            margin: 1rem 0;
        ">
            <div style="font-size: 3rem; margin-bottom: 1rem;">👁️</div>
            <p style="color: #8892b0; margin: 0;">
                Drag and drop your retinal image here<br>
                or click to browse files
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        # Sample images info
        with st.expander("ℹ️ What kind of images should I upload?"):
            st.markdown("""
            **Recommended Image Types:**
            - Retinal fundus photographs
            - Color fundus images from fundus cameras
            - High-resolution images (at least 224×224 pixels)
            
            **Image Quality Tips:**
            - Ensure good focus and lighting
            - Avoid images with excessive glare or artifacts
            - Center the optic disc in the image if possible
            
            **Note:** This system works best with standard fundus photography 
            images typically taken during routine eye examinations.
            """)
        
        return None


def render_sample_images():
    """
    Render sample images section for demo purposes
    """
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; margin: 1rem 0;">
        <h4>🖼️ Don't have an image? Try a sample:</h4>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("📷 Load Normal Sample", use_container_width=True):
            st.session_state["use_sample"] = "normal"
            st.rerun()
    
    with col2:
        if st.button("📷 Load Glaucoma Sample", use_container_width=True):
            st.session_state["use_sample"] = "glaucoma"
            st.rerun()
