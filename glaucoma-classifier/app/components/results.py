"""
Results display component
"""
import streamlit as st
import numpy as np
from typing import Dict, List, Optional
import plotly.graph_objects as go
import plotly.express as px


def render_confidence_bar(confidence: float, is_glaucoma: bool) -> None:
    """Render a custom confidence bar"""
    color = "#f44336" if is_glaucoma else "#4caf50"
    label = "Glaucoma" if is_glaucoma else "Normal"
    
    st.markdown(f"""
    <div style="margin: 1rem 0;">
        <div style="display: flex; justify-content: space-between; margin-bottom: 0.5rem;">
            <span style="color: #e6f1ff; font-weight: 600;">{label}</span>
            <span style="color: {color}; font-weight: 700;">{confidence:.1%}</span>
        </div>
        <div style="
            background: #112240;
            border-radius: 20px;
            overflow: hidden;
            height: 24px;
        ">
            <div style="
                width: {confidence * 100}%;
                height: 100%;
                background: linear-gradient(90deg, {color}, {color}aa);
                border-radius: 20px;
                transition: width 0.5s ease-out;
            "></div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_results(
    prediction: int,
    confidence: float,
    probabilities: np.ndarray,
    model_name: str,
    class_names: List[str]
) -> None:
    """
    Render the prediction results
    
    Args:
        prediction: Predicted class index
        confidence: Prediction confidence
        probabilities: Array of class probabilities
        model_name: Name of the model used
        class_names: List of class names
    """
    is_glaucoma = prediction == 1
    
    # Main result card
    if is_glaucoma:
        result_color = "#f44336"
        result_bg = "rgba(244, 67, 54, 0.1)"
        result_icon = "⚠️"
        risk_text = "HIGH RISK" if confidence >= 0.9 else "MODERATE RISK" if confidence >= 0.7 else "ELEVATED RISK"
    else:
        result_color = "#4caf50"
        result_bg = "rgba(76, 175, 80, 0.1)"
        result_icon = "✅"
        risk_text = "LOW RISK" if confidence >= 0.9 else "MONITOR RECOMMENDED"
    
    st.markdown(f"""
    <div style="
        background: {result_bg};
        border-left: 4px solid {result_color};
        border-radius: 12px;
        padding: 2rem;
        margin: 1.5rem 0;
        text-align: center;
    ">
        <div style="font-size: 3rem; margin-bottom: 1rem;">{result_icon}</div>
        <h2 style="color: {result_color}; margin: 0; font-size: 2rem;">
            {class_names[prediction].upper()}
        </h2>
        <p style="color: #8892b0; margin: 0.5rem 0;">
            Confidence: <strong style="color: {result_color};">{confidence:.1%}</strong>
        </p>
        <p style="
            color: {result_color}; 
            margin-top: 1rem; 
            padding: 0.5rem 1rem; 
            background: rgba(0,0,0,0.2); 
            border-radius: 20px;
            display: inline-block;
            font-weight: 600;
        ">
            {risk_text}
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Model info
    model_display_names = {
        "custom_cnn": "GlaucomaNet (Custom CNN)",
        "resnet50": "ResNet50",
        "efficientnet": "EfficientNetB0"
    }
    
    st.markdown(f"""
    <p style="text-align: center; color: #8892b0; font-size: 0.9rem;">
        Analyzed using: <strong style="color: #64ffda;">{model_display_names.get(model_name, model_name)}</strong>
    </p>
    """, unsafe_allow_html=True)
    
    # Probability breakdown
    st.markdown("### 📊 Probability Distribution")
    
    col1, col2 = st.columns(2)
    
    with col1:
        render_confidence_bar(float(probabilities[0]), is_glaucoma=False)
    
    with col2:
        render_confidence_bar(float(probabilities[1]), is_glaucoma=True)
    
    # Gauge chart
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=float(probabilities[1]) * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Glaucoma Risk Score", 'font': {'color': '#e6f1ff'}},
        number={'suffix': '%', 'font': {'color': '#e6f1ff'}},
        gauge={
            'axis': {'range': [0, 100], 'tickcolor': '#8892b0'},
            'bar': {'color': result_color},
            'bgcolor': '#112240',
            'borderwidth': 2,
            'bordercolor': '#1d3557',
            'steps': [
                {'range': [0, 30], 'color': 'rgba(76, 175, 80, 0.3)'},
                {'range': [30, 70], 'color': 'rgba(255, 152, 0, 0.3)'},
                {'range': [70, 100], 'color': 'rgba(244, 67, 54, 0.3)'}
            ],
            'threshold': {
                'line': {'color': '#64ffda', 'width': 4},
                'thickness': 0.75,
                'value': float(probabilities[1]) * 100
            }
        }
    ))
    
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': '#e6f1ff'},
        height=300,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    
    st.plotly_chart(fig, use_container_width=True)


def render_comparison_results(
    model_results: Dict[str, Dict],
    class_names: List[str]
) -> None:
    """
    Render comparison results from multiple models
    
    Args:
        model_results: Dict of model_name -> {prediction, confidence, probabilities}
        class_names: List of class names
    """
    st.markdown("### 🔄 Multi-Model Comparison")
    
    model_display_names = {
        "custom_cnn": "GlaucomaNet",
        "resnet50": "ResNet50",
        "efficientnet": "EfficientNet"
    }
    
    # Check consensus
    predictions = [r["prediction"] for r in model_results.values()]
    consensus = len(set(predictions)) == 1
    
    if consensus:
        st.success(f"✅ **All models agree:** {class_names[predictions[0]]}")
    else:
        st.warning("⚠️ **Models disagree** - Further evaluation recommended")
    
    # Model cards
    cols = st.columns(len(model_results))
    
    for i, (model_name, result) in enumerate(model_results.items()):
        with cols[i]:
            is_glaucoma = result["prediction"] == 1
            color = "#f44336" if is_glaucoma else "#4caf50"
            
            st.markdown(f"""
            <div style="
                background: rgba(17, 34, 64, 0.8);
                border: 1px solid rgba(100, 255, 218, 0.2);
                border-radius: 12px;
                padding: 1.5rem;
                text-align: center;
            ">
                <h4 style="color: #64ffda; margin: 0 0 1rem 0; font-size: 1rem;">
                    {model_display_names.get(model_name, model_name)}
                </h4>
                <p style="
                    color: {color}; 
                    font-size: 1.2rem; 
                    font-weight: 700;
                    margin: 0;
                ">
                    {class_names[result["prediction"]]}
                </p>
                <p style="color: #8892b0; margin: 0.5rem 0 0 0; font-size: 0.9rem;">
                    {result["confidence"]:.1%} confident
                </p>
            </div>
            """, unsafe_allow_html=True)
    
    # Comparison bar chart
    st.markdown("#### Confidence Comparison")
    
    models = list(model_results.keys())
    glaucoma_probs = [model_results[m]["probabilities"][1] for m in models]
    normal_probs = [model_results[m]["probabilities"][0] for m in models]
    
    fig = go.Figure(data=[
        go.Bar(
            name='Normal',
            x=[model_display_names.get(m, m) for m in models],
            y=[p * 100 for p in normal_probs],
            marker_color='#4caf50'
        ),
        go.Bar(
            name='Glaucoma',
            x=[model_display_names.get(m, m) for m in models],
            y=[p * 100 for p in glaucoma_probs],
            marker_color='#f44336'
        )
    ])
    
    fig.update_layout(
        barmode='group',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': '#e6f1ff'},
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        xaxis=dict(
            gridcolor='rgba(100, 255, 218, 0.1)',
            title=None
        ),
        yaxis=dict(
            gridcolor='rgba(100, 255, 218, 0.1)',
            title="Probability (%)",
            range=[0, 100]
        ),
        height=350,
        margin=dict(l=20, r=20, t=40, b=20)
    )
    
    st.plotly_chart(fig, use_container_width=True)


def render_recommendations(prediction: int, confidence: float) -> None:
    """Render clinical recommendations"""
    st.markdown("### 💡 Recommendations")
    
    is_glaucoma = prediction == 1
    
    if is_glaucoma:
        if confidence >= 0.9:
            urgency = "🔴 **High Priority**"
            recommendations = [
                "Immediate referral to an ophthalmologist",
                "Comprehensive eye examination required",
                "Intraocular pressure (IOP) measurement",
                "Visual field testing (perimetry)",
                "Optical coherence tomography (OCT)"
            ]
        else:
            urgency = "🟠 **Moderate Priority**"
            recommendations = [
                "Schedule ophthalmologist consultation within 2 weeks",
                "Additional imaging may be required",
                "Monitor for vision changes",
                "Consider family history assessment"
            ]
    else:
        if confidence >= 0.9:
            urgency = "🟢 **Routine**"
            recommendations = [
                "Continue regular eye examinations (annually)",
                "Maintain healthy lifestyle for eye health",
                "No immediate intervention required",
                "Report any vision changes promptly"
            ]
        else:
            urgency = "🟡 **Follow-up Recommended**"
            recommendations = [
                "Schedule follow-up examination",
                "Consider additional screening tests",
                "Establish baseline measurements",
                "Monitor for any changes"
            ]
    
    st.markdown(f"**Priority Level:** {urgency}")
    
    for rec in recommendations:
        st.markdown(f"- {rec}")
    
    # Disclaimer
    st.markdown("""
    <div style="
        background: rgba(255, 152, 0, 0.1);
        border-left: 4px solid #ff9800;
        padding: 1rem;
        border-radius: 8px;
        margin-top: 1rem;
    ">
        <p style="color: #ff9800; margin: 0; font-weight: 600;">⚠️ Important Disclaimer</p>
        <p style="color: #8892b0; margin: 0.5rem 0 0 0; font-size: 0.9rem;">
            This AI analysis is for screening purposes only and does not constitute a medical diagnosis. 
            Please consult with a qualified healthcare professional for proper evaluation and treatment.
        </p>
    </div>
    """, unsafe_allow_html=True)
