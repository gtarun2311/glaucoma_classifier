"""
PDF Report Generator for Glaucoma Classification Results

Generates professional medical-style reports with:
- Patient information
- Fundus image analysis
- Grad-CAM visualization
- Model predictions and confidence scores
- Clinical recommendations
"""
import io
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, List, Tuple

import numpy as np
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image as RLImage,
    Table, TableStyle, PageBreak, HRFlowable
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY

import sys
sys.path.append("..")
from config import CLASS_NAMES, COLORS


class ReportGenerator:
    """
    Generate PDF reports for glaucoma classification results
    """
    
    def __init__(self):
        self.styles = self._create_styles()
        
    def _create_styles(self) -> Dict:
        """Create custom styles for the report"""
        styles = getSampleStyleSheet()
        
        # Title style
        styles.add(ParagraphStyle(
            name="ReportTitle",
            parent=styles["Heading1"],
            fontSize=24,
            textColor=colors.HexColor("#0a192f"),
            alignment=TA_CENTER,
            spaceAfter=20
        ))
        
        # Subtitle style
        styles.add(ParagraphStyle(
            name="ReportSubtitle",
            parent=styles["Normal"],
            fontSize=12,
            textColor=colors.HexColor("#8892b0"),
            alignment=TA_CENTER,
            spaceAfter=30
        ))
        
        # Section header style
        styles.add(ParagraphStyle(
            name="SectionHeader",
            parent=styles["Heading2"],
            fontSize=14,
            textColor=colors.HexColor("#0a192f"),
            spaceBefore=20,
            spaceAfter=10,
            borderPadding=5
        ))
        
        # Body text style
        styles.add(ParagraphStyle(
            name="BodyText",
            parent=styles["Normal"],
            fontSize=10,
            textColor=colors.HexColor("#333333"),
            alignment=TA_JUSTIFY,
            spaceAfter=10,
            leading=14
        ))
        
        # Result style (for diagnosis)
        styles.add(ParagraphStyle(
            name="ResultNormal",
            parent=styles["Normal"],
            fontSize=16,
            textColor=colors.HexColor("#4caf50"),
            alignment=TA_CENTER,
            spaceBefore=10,
            spaceAfter=10
        ))
        
        styles.add(ParagraphStyle(
            name="ResultGlaucoma",
            parent=styles["Normal"],
            fontSize=16,
            textColor=colors.HexColor("#f44336"),
            alignment=TA_CENTER,
            spaceBefore=10,
            spaceAfter=10
        ))
        
        # Disclaimer style
        styles.add(ParagraphStyle(
            name="Disclaimer",
            parent=styles["Normal"],
            fontSize=8,
            textColor=colors.HexColor("#666666"),
            alignment=TA_JUSTIFY,
            spaceBefore=20,
            spaceAfter=10
        ))
        
        return styles
    
    def _numpy_to_image(self, arr: np.ndarray, max_width: int = 250) -> RLImage:
        """Convert numpy array to ReportLab Image"""
        # Ensure correct format
        if arr.max() <= 1.0:
            arr = (arr * 255).astype(np.uint8)
        
        # Convert to PIL Image
        pil_img = Image.fromarray(arr)
        
        # Save to bytes buffer
        buffer = io.BytesIO()
        pil_img.save(buffer, format="PNG")
        buffer.seek(0)
        
        # Create ReportLab Image
        img = RLImage(buffer, width=max_width, height=max_width)
        
        return img
    
    def _create_header(self) -> List:
        """Create report header"""
        elements = []
        
        # Title
        elements.append(Paragraph(
            "Glaucoma Screening Report",
            self.styles["ReportTitle"]
        ))
        
        # Subtitle with date
        date_str = datetime.now().strftime("%B %d, %Y at %H:%M")
        elements.append(Paragraph(
            f"AI-Assisted Retinal Fundus Analysis | Generated: {date_str}",
            self.styles["ReportSubtitle"]
        ))
        
        # Horizontal line
        elements.append(HRFlowable(
            width="100%",
            thickness=2,
            color=colors.HexColor("#64ffda"),
            spaceBefore=10,
            spaceAfter=20
        ))
        
        return elements
    
    def _create_patient_section(self, patient_info: Optional[Dict] = None) -> List:
        """Create patient information section"""
        elements = []
        
        elements.append(Paragraph("Patient Information", self.styles["SectionHeader"]))
        
        if patient_info:
            data = [
                ["Name:", patient_info.get("name", "Not provided")],
                ["Age:", patient_info.get("age", "Not provided")],
                ["ID:", patient_info.get("patient_id", "Not provided")],
                ["Date of Scan:", patient_info.get("scan_date", datetime.now().strftime("%Y-%m-%d"))],
            ]
        else:
            data = [
                ["Name:", "Not provided"],
                ["Age:", "Not provided"],
                ["ID:", "N/A"],
                ["Date of Scan:", datetime.now().strftime("%Y-%m-%d")],
            ]
        
        table = Table(data, colWidths=[100, 300])
        table.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#333333")),
            ("ALIGN", (0, 0), (0, -1), "LEFT"),
            ("ALIGN", (1, 0), (1, -1), "LEFT"),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ]))
        
        elements.append(table)
        elements.append(Spacer(1, 20))
        
        return elements
    
    def _create_analysis_section(
        self,
        original_image: np.ndarray,
        gradcam_image: np.ndarray
    ) -> List:
        """Create image analysis section with original and Grad-CAM"""
        elements = []
        
        elements.append(Paragraph("Fundus Image Analysis", self.styles["SectionHeader"]))
        
        # Create images
        orig_img = self._numpy_to_image(original_image, max_width=200)
        gradcam_img = self._numpy_to_image(gradcam_image, max_width=200)
        
        # Create table with images
        image_table = Table([
            [orig_img, gradcam_img],
            [
                Paragraph("Original Fundus Image", self.styles["BodyText"]),
                Paragraph("AI Attention Map (Grad-CAM)", self.styles["BodyText"])
            ]
        ], colWidths=[220, 220])
        
        image_table.setStyle(TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 10),
        ]))
        
        elements.append(image_table)
        elements.append(Spacer(1, 10))
        
        # Add interpretation note
        elements.append(Paragraph(
            "<b>Interpretation:</b> The Grad-CAM visualization highlights regions that the AI model "
            "focused on when making its prediction. Warmer colors (red/yellow) indicate areas of "
            "higher importance to the classification decision, typically corresponding to the "
            "optic disc and surrounding nerve fiber layer.",
            self.styles["BodyText"]
        ))
        
        return elements
    
    def _create_results_section(
        self,
        prediction: int,
        confidence: float,
        model_name: str
    ) -> List:
        """Create classification results section"""
        elements = []
        
        elements.append(Paragraph("Classification Result", self.styles["SectionHeader"]))
        
        # Diagnosis result
        diagnosis = CLASS_NAMES[prediction]
        is_glaucoma = prediction == 1
        
        result_style = "ResultGlaucoma" if is_glaucoma else "ResultNormal"
        elements.append(Paragraph(
            f"<b>Diagnosis: {diagnosis.upper()}</b>",
            self.styles[result_style]
        ))
        
        # Confidence score
        confidence_text = f"Confidence Score: {confidence:.1%}"
        elements.append(Paragraph(confidence_text, self.styles["BodyText"]))
        
        # Model info
        elements.append(Paragraph(f"Model Used: {model_name}", self.styles["BodyText"]))
        
        elements.append(Spacer(1, 10))
        
        # Risk assessment
        if is_glaucoma:
            if confidence >= 0.9:
                risk_level = "HIGH"
                risk_color = "#f44336"
            elif confidence >= 0.7:
                risk_level = "MODERATE"
                risk_color = "#ff9800"
            else:
                risk_level = "LOW-MODERATE"
                risk_color = "#ff9800"
        else:
            if confidence >= 0.9:
                risk_level = "LOW"
                risk_color = "#4caf50"
            else:
                risk_level = "REQUIRES FURTHER EVALUATION"
                risk_color = "#ff9800"
        
        elements.append(Paragraph(
            f"<font color='{risk_color}'><b>Risk Level: {risk_level}</b></font>",
            self.styles["BodyText"]
        ))
        
        return elements
    
    def _create_comparison_section(
        self,
        model_results: Dict[str, Dict]
    ) -> List:
        """Create model comparison section"""
        elements = []
        
        elements.append(Paragraph("Multi-Model Analysis", self.styles["SectionHeader"]))
        
        elements.append(Paragraph(
            "The following table shows predictions from multiple AI models for cross-validation:",
            self.styles["BodyText"]
        ))
        
        # Create comparison table
        header = ["Model", "Prediction", "Confidence", "Normal %", "Glaucoma %"]
        data = [header]
        
        for model_name, result in model_results.items():
            probs = result["probabilities"]
            prediction = CLASS_NAMES[result["prediction"]]
            confidence = f"{result['confidence']:.1%}"
            normal_pct = f"{probs[0]:.1%}"
            glaucoma_pct = f"{probs[1]:.1%}"
            
            data.append([model_name, prediction, confidence, normal_pct, glaucoma_pct])
        
        table = Table(data, colWidths=[100, 80, 80, 80, 80])
        table.setStyle(TableStyle([
            # Header style
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0a192f")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 10),
            ("ALIGN", (0, 0), (-1, 0), "CENTER"),
            
            # Body style
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 1), (-1, -1), 9),
            ("ALIGN", (0, 1), (-1, -1), "CENTER"),
            ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f5f5f5")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f5f5")]),
            
            # Grid
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
        ]))
        
        elements.append(table)
        elements.append(Spacer(1, 15))
        
        # Consensus analysis
        predictions = [r["prediction"] for r in model_results.values()]
        if all(p == predictions[0] for p in predictions):
            consensus = "All models agree on the diagnosis."
        else:
            consensus = "Models show disagreement. Further clinical evaluation recommended."
        
        elements.append(Paragraph(
            f"<b>Consensus:</b> {consensus}",
            self.styles["BodyText"]
        ))
        
        return elements
    
    def _create_recommendations_section(self, prediction: int, confidence: float) -> List:
        """Create clinical recommendations section"""
        elements = []
        
        elements.append(Paragraph("Clinical Recommendations", self.styles["SectionHeader"]))
        
        is_glaucoma = prediction == 1
        
        if is_glaucoma:
            recommendations = [
                "Immediate referral to an ophthalmologist for comprehensive eye examination",
                "Intraocular pressure (IOP) measurement",
                "Visual field testing (perimetry)",
                "Optical coherence tomography (OCT) of the optic nerve",
                "Gonioscopy examination",
                "Regular follow-up appointments every 3-6 months"
            ]
        else:
            recommendations = [
                "Regular eye examinations recommended (annually for adults over 40)",
                "Continue monitoring for any changes in vision",
                "Maintain a healthy lifestyle to support eye health",
                "Report any sudden changes in vision immediately",
                "Consider baseline visual field testing for future reference"
            ]
        
        for i, rec in enumerate(recommendations, 1):
            elements.append(Paragraph(f"{i}. {rec}", self.styles["BodyText"]))
        
        return elements
    
    def _create_footer(self) -> List:
        """Create report footer with disclaimer"""
        elements = []
        
        elements.append(HRFlowable(
            width="100%",
            thickness=1,
            color=colors.HexColor("#cccccc"),
            spaceBefore=30,
            spaceAfter=10
        ))
        
        disclaimer = """
        <b>DISCLAIMER:</b> This report is generated by an AI-assisted screening system and is intended 
        for preliminary assessment only. It does NOT constitute a medical diagnosis. The results should 
        be reviewed and validated by a qualified healthcare professional. AI predictions may be affected 
        by image quality, patient-specific factors, and other variables. Always consult with an 
        ophthalmologist for definitive diagnosis and treatment recommendations.
        """
        
        elements.append(Paragraph(disclaimer, self.styles["Disclaimer"]))
        
        # Footer info
        elements.append(Paragraph(
            f"Report generated by Glaucoma Classification System v1.0 | "
            f"© {datetime.now().year} AI Medical Imaging",
            self.styles["Disclaimer"]
        ))
        
        return elements
    
    def generate_report(
        self,
        original_image: np.ndarray,
        gradcam_image: np.ndarray,
        prediction: int,
        confidence: float,
        model_name: str,
        model_results: Optional[Dict[str, Dict]] = None,
        patient_info: Optional[Dict] = None,
        output_path: Optional[str] = None
    ) -> bytes:
        """
        Generate a complete PDF report
        
        Args:
            original_image: Original fundus image
            gradcam_image: Grad-CAM overlay image
            prediction: Predicted class (0=Normal, 1=Glaucoma)
            confidence: Prediction confidence score
            model_name: Name of the model used
            model_results: Optional dict of all model results for comparison
            patient_info: Optional patient information
            output_path: Optional file path to save the PDF
        
        Returns:
            PDF as bytes
        """
        # Create buffer for PDF
        buffer = io.BytesIO()
        
        # Create document
        doc = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            rightMargin=40,
            leftMargin=40,
            topMargin=40,
            bottomMargin=40
        )
        
        # Build content
        elements = []
        
        # Add sections
        elements.extend(self._create_header())
        elements.extend(self._create_patient_section(patient_info))
        elements.extend(self._create_analysis_section(original_image, gradcam_image))
        elements.extend(self._create_results_section(prediction, confidence, model_name))
        
        if model_results and len(model_results) > 1:
            elements.extend(self._create_comparison_section(model_results))
        
        elements.extend(self._create_recommendations_section(prediction, confidence))
        elements.extend(self._create_footer())
        
        # Build PDF
        doc.build(elements)
        
        # Get PDF bytes
        pdf_bytes = buffer.getvalue()
        buffer.close()
        
        # Save to file if path provided
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "wb") as f:
                f.write(pdf_bytes)
        
        return pdf_bytes


# Convenience function
def generate_report(
    original_image: np.ndarray,
    gradcam_image: np.ndarray,
    prediction: int,
    confidence: float,
    model_name: str,
    model_results: Optional[Dict] = None,
    patient_info: Optional[Dict] = None,
    output_path: Optional[str] = None
) -> bytes:
    """
    Generate a PDF report (convenience function)
    """
    generator = ReportGenerator()
    return generator.generate_report(
        original_image=original_image,
        gradcam_image=gradcam_image,
        prediction=prediction,
        confidence=confidence,
        model_name=model_name,
        model_results=model_results,
        patient_info=patient_info,
        output_path=output_path
    )
