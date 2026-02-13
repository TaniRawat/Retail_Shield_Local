"""
Retail Shield AI - Local GPU-Powered Detection Dashboard
Runs YOLOv8 model with Gradio UI for real-time loss prevention
"""

import gradio as gr
import torch
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO
import os
from pathlib import Path

# ============================================================================
# CONFIGURATION
# ============================================================================

# Model path - supports multiple locations
MODEL_PATHS = [
    "retail_deployment/best.pt",           # Primary location
    "best.pt",                               # Root folder
    "retail_models/retail_m_20260206_044446/weights/epoch21.pt",  # Training checkpoint
]

# Find which model exists
MODEL_PATH = None
for path in MODEL_PATHS:
    if os.path.exists(path):
        MODEL_PATH = path
        print(f"✓ Found model at: {path}")
        break

if MODEL_PATH is None:
    print("⚠ Warning: No model found. Searched:")
    for path in MODEL_PATHS:
        print(f"   - {path}")
    print("Please ensure best.pt exists in one of the expected locations.")

# Device selection (GPU if available, else CPU)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

print(f"\n{'='*60}")
print(f"Retail Shield AI - Initializing")
print(f"{'='*60}")
print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
print(f"Running on: {GPU_NAME}")
print(f"{'='*60}\n")


# ============================================================================
# MODEL LOADING & INITIALIZATION
# ============================================================================

class RetailShieldDetector:
    """YOLO-based retail anomaly detector with risk assessment"""
    
    def __init__(self, model_path):
        self.model_path = model_path
        self.model = None
        self.device = DEVICE
        self.load_model()
    
    def load_model(self):
        """Load YOLOv8 model with GPU acceleration"""
        if self.model_path and os.path.exists(self.model_path):
            try:
                self.model = YOLO(self.model_path)
                self.model.to(self.device)
                print(f"✓ Model loaded successfully from {self.model_path}")
            except Exception as e:
                print(f"✗ Error loading model: {e}")
                self.model = None
        else:
            print(f"✗ Model path not found: {self.model_path}")
            self.model = None
    
    def detect(self, image):
        """Run inference on image"""
        if self.model is None:
            return None, "Model not loaded. Check model path.", []
        
        try:
            # Convert PIL to numpy if needed
            if isinstance(image, Image.Image):
                image_np = np.array(image)
            else:
                image_np = image
            
            # Run inference
            results = self.model(image_np, conf=0.25)
            
            return results[0], None, results[0].boxes.data.tolist()
        except Exception as e:
            return None, f"Detection error: {str(e)}", []
    
    def calculate_risk_score(self, detections, image_size):
        """Assess risk based on detection patterns"""
        if not detections:
            return 0.0, "No anomalies detected"
        
        num_detections = len(detections)
        
        # Risk scoring logic
        if num_detections == 0:
            risk = 0.0
            status = "✓ Safe - No anomalies detected"
        elif num_detections <= 2:
            risk = 0.3
            status = f"⚠ Low Risk - {num_detections} anomaly detected"
        elif num_detections <= 5:
            risk = 0.6
            status = f"⚠ Medium Risk - {num_detections} anomalies detected"
        else:
            risk = 0.9
            status = f"🚨 High Risk - {num_detections} anomalies detected"
        
        return risk, status


# Initialize detector
detector = RetailShieldDetector(MODEL_PATH)


# ============================================================================
# IMAGE PROCESSING & VISUALIZATION
# ============================================================================

def draw_detections(image, results):
    """Draw bounding boxes and labels on image"""
    if results is None:
        return image, "Failed to process image"
    
    image_np = np.array(image)
    
    # Get boxes and labels
    boxes = results.boxes.xyxy.cpu().numpy()
    confs = results.boxes.conf.cpu().numpy()
    classes = results.boxes.cls.cpu().numpy() if results.boxes.cls is not None else []
    
    # Class names from model
    class_names = results.names if hasattr(results, 'names') else {}
    
    # Draw each detection
    for box, conf, cls in zip(boxes, confs, classes):
        x1, y1, x2, y2 = map(int, box)
        
        # Drawing colors
        color = (0, 255, 0) if conf > 0.7 else (255, 165, 0) if conf > 0.5 else (255, 0, 0)
        thickness = 2
        
        # Draw rectangle
        cv2.rectangle(image_np, (x1, y1), (x2, y2), color, thickness)
        
        # Draw label
        class_name = class_names.get(int(cls), f"Class {int(cls)}")
        label = f"{class_name}: {conf:.2f}"
        
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        label_ymin = max(y1, label_size[1] + 4)
        cv2.rectangle(image_np, (x1, label_ymin - label_size[1] - 4), 
                     (x1 + label_size[0], label_ymin), color, -1)
        cv2.putText(image_np, label, (x1, label_ymin - 2), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    return Image.fromarray(image_np), f"Detected {len(boxes)} objects"


# ============================================================================
# GRADIO INTERFACE FUNCTIONS
# ============================================================================

def process_image(image, confidence_threshold):
    """Main processing function"""
    if image is None:
        return None, "Please upload an image", 0.0, "No image provided", "No detections"
    
    # Run detection
    results, error, detections = detector.detect(image)
    
    if error:
        return image, error, 0.0, "Error", "Failed to process"
    
    # Draw detections
    annotated_image, detection_msg = draw_detections(image, results)
    
    # Calculate risk
    risk_score, risk_status = detector.calculate_risk_score(detections, image.size)
    
    # Generate detection details
    if detections:
        detail_text = f"Detections: {len(detections)}\n"
        for i, det in enumerate(detections[:5], 1):
            x1, y1, x2, y2, conf, cls = det
            detail_text += f"{i}. Confidence: {conf:.1%}\n"
    else:
        detail_text = "No anomalies detected"
    
    return annotated_image, detection_msg, risk_score, risk_status, detail_text


def get_system_info():
    """Return system information"""
    info = f"""
    **System Information:**
    - PyTorch Version: {torch.__version__}
    - CUDA Available: {torch.cuda.is_available()}
    - Device: {GPU_NAME}
    - Model Path: {MODEL_PATH if MODEL_PATH else 'Not found'}
    """
    return info


# ============================================================================
# GRADIO INTERFACE DESIGN
# ============================================================================

def create_interface():
    """Create the Gradio interface with modern styling"""
    
    with gr.Blocks(title="Retail Shield AI", theme=gr.themes.Soft()) as demo:
        
        # Header
        gr.Markdown("""
        # 🛡️ Retail Shield AI
        **GPU-Powered Loss Prevention Detection System**
        
        Real-time anomaly detection for retail environments using YOLOv8
        """)
        
        # System status
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown(f"""
                ### ✓ System Status
                - **Device**: {GPU_NAME}
                - **PyTorch**: {torch.__version__}
                - **CUDA**: {'Enabled' if torch.cuda.is_available() else 'Disabled'}
                - **Model**: {'Loaded' if detector.model else 'Not Found'}
                """)
        
        # Main interface
        with gr.Row():
            # Input column
            with gr.Column(scale=1):
                gr.Markdown("### 📤 Input")
                image_input = gr.Image(
                    label="Upload Retail Image",
                    type="pil",
                    sources=["upload", "webcam"]
                )
                
                confidence_slider = gr.Slider(
                    minimum=0.1,
                    maximum=0.99,
                    value=0.5,
                    step=0.05,
                    label="Confidence Threshold",
                    info="Higher = fewer false positives"
                )
                
                process_btn = gr.Button(
                    "🔍 Analyze Image",
                    variant="primary",
                    size="lg"
                )
            
            # Output column
            with gr.Column(scale=2):
                gr.Markdown("### 📊 Results")
                
                # Detection visualization
                annotated_output = gr.Image(
                    label="Detection Results",
                    type="pil"
                )
                
                detection_info = gr.Textbox(
                    label="Detection Summary",
                    interactive=False,
                    lines=2
                )
                
                # Risk assessment
                with gr.Row():
                    risk_gauge = gr.Number(
                        label="Risk Score (0-1)",
                        interactive=False
                    )
                    
                    risk_status = gr.Textbox(
                        label="Risk Assessment",
                        interactive=False
                    )
                
                # Detailed detections
                detection_details = gr.Textbox(
                    label="Detection Details",
                    interactive=False,
                    lines=5
                )
        
        # Examples section
        gr.Markdown("### 📸 Try with Sample Images")
        gr.Examples(
            examples=[
                [Image.new('RGB', (224, 224), color='white')],
            ],
            inputs=[image_input],
            label="Examples (upload your own retail images)"
        )
        
        # Footer
        with gr.Row():
            gr.Markdown("""
            ---
            ### 📋 Instructions
            1. Upload a retail store image (or use webcam)
            2. Adjust confidence threshold if needed
            3. Click "Analyze Image"
            4. Review detection results and risk assessment
            
            **Best Results**: Clear, well-lit retail environment photos
            """)
        
        # Connect button to processing function
        process_btn.click(
            fn=process_image,
            inputs=[image_input, confidence_slider],
            outputs=[annotated_output, detection_info, risk_gauge, risk_status, detection_details]
        )
        
        # Add info tab
        with gr.Tab("System Info"):
            gr.Markdown(get_system_info())
            
            gr.Markdown("### Model Information")
            if detector.model:
                gr.Markdown(f"""
                - **Model Type**: YOLOv8
                - **Input Size**: 640x640
                - **Architecture**: Ultralytics YOLOv8
                """)
    
    return demo


# ============================================================================
# LAUNCH APPLICATION
# ============================================================================

if __name__ == "__main__":
    print("🚀 Launching Retail Shield AI...")
    print(f"GPU Device: {GPU_NAME}")
    print(f"Model Status: {'Loaded ✓' if detector.model else 'Not Found ✗'}\n")
    
    demo = create_interface()
    
    # Launch with auto-open
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=True,  # Create public link for 72 hours
        show_error=True,
        debug=True
    )
