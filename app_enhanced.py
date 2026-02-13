"""
Retail Shield AI - Enhanced Detection with Multiple Models & Advanced Features
GPU-Powered Loss Prevention Dashboard with Accuracy Optimizations
"""

import gradio as gr
import torch
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance
from ultralytics import YOLO
import os
from pathlib import Path
from typing import Tuple, List
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

# Model selection (can swap between versions)
AVAILABLE_MODELS = {
    "YOLOv8m (Default - Balanced)": "retail_deployment/best.pt",
    "YOLOv8l (Recommended - Better Accuracy)": "yolov8l.pt",
    "YOLOv8x (Best Accuracy)": "yolov8x.pt",
    "YOLOv9m (Latest Architecture)": "yolov9m.pt",
    "YOLOv10m (Newest)": "yolov10m.pt",
    "Training Checkpoint": "retail_models/retail_m_20260206_044446/weights/epoch21.pt",
}

# Device selection
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

print(f"\n{'='*70}")
print(f"🛡️ Retail Shield AI - Enhanced Detection System")
print(f"{'='*70}")
print(f"Device: {GPU_NAME}")
print(f"PyTorch: {torch.__version__}")
print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
print(f"{'='*70}\n")


# ============================================================================
# IMAGE PREPROCESSING - ENHANCED
# ============================================================================

class ImagePreprocessor:
    """Advanced image preprocessing for better detection"""
    
    @staticmethod
    def apply_clahe(image_np):
        """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)"""
        # Convert to LAB for better contrast enhancement
        if len(image_np.shape) == 3:
            lab = cv2.cvtColor(image_np, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            
            # Apply CLAHE to L channel
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            
            enhanced = cv2.merge([l, a, b])
            return cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)
        return image_np
    
    @staticmethod
    def normalize_image(image_np):
        """Normalize image for consistent detection"""
        return np.clip(image_np / 255.0 * 255.0, 0, 255).astype(np.uint8)
    
    @staticmethod
    def enhance_sharpness(image_np):
        """Enhance image sharpness"""
        pil_img = Image.fromarray(image_np)
        enhancer = ImageEnhance.Sharpness(pil_img)
        enhanced_img = enhancer.enhance(1.5)  # 1.5x sharpness
        return np.array(enhanced_img)
    
    @staticmethod
    def enhance_contrast(image_np):
        """Enhance image contrast"""
        pil_img = Image.fromarray(image_np)
        enhancer = ImageEnhance.Contrast(pil_img)
        enhanced_img = enhancer.enhance(1.2)  # 1.2x contrast
        return np.array(enhanced_img)
    
    @staticmethod
    def preprocess(image_np, enable_clahe=True, enable_sharpness=True):
        """Apply optimized preprocessing pipeline"""
        if enable_clahe:
            image_np = ImagePreprocessor.apply_clahe(image_np)
        
        if enable_sharpness:
            image_np = ImagePreprocessor.enhance_sharpness(image_np)
        
        image_np = ImagePreprocessor.enhance_contrast(image_np)
        image_np = ImagePreprocessor.normalize_image(image_np)
        
        return image_np


# ============================================================================
# NMS POST-PROCESSING - ENHANCED
# ============================================================================

class DetectionPostProcessor:
    """Advanced post-processing for detections"""
    
    @staticmethod
    def apply_nms(boxes, scores, classes, iou_threshold=0.5):
        """Custom NMS implementation for better filtering"""
        if len(boxes) == 0:
            return boxes, scores, classes
        
        # Sort by confidence
        sorted_indices = np.argsort(scores)[::-1]
        boxes = boxes[sorted_indices]
        scores = scores[sorted_indices]
        classes = classes[sorted_indices]
        
        keep = []
        while len(boxes) > 0:
            keep.append(0)
            
            if len(boxes) == 1:
                break
            
            # Calculate IoU with first box
            ious = DetectionPostProcessor._calculate_iou(boxes[0], boxes[1:])
            
            # Keep boxes with low IoU
            low_iou_indices = np.where(ious < iou_threshold)[0] + 1
            
            boxes = boxes[low_iou_indices]
            scores = scores[low_iou_indices]
            classes = classes[low_iou_indices]
        
        return sorted_indices[keep], scores[keep], classes[keep]
    
    @staticmethod
    def _calculate_iou(box1, boxes):
        """Calculate Intersection over Union"""
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        
        inter_xmin = np.maximum(x1_min, x2_min)
        inter_ymin = np.maximum(y1_min, y2_min)
        inter_xmax = np.minimum(x1_max, x2_max)
        inter_ymax = np.minimum(y1_max, y2_max)
        
        inter_area = np.clip(inter_xmax - inter_xmin, 0, None) * \
                     np.clip(inter_ymax - inter_ymin, 0, None)
        
        box1_area = (x1_max - x1_min) * (y1_max - y1_min)
        boxes_area = (x2_max - x2_min) * (y2_max - y2_min)
        
        union_area = box1_area + boxes_area - inter_area
        
        return inter_area / (union_area + 1e-6)
    
    @staticmethod
    def filter_by_size(boxes, scores, classes, min_area=64):
        """Filter out very small detections"""
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        valid = areas >= min_area
        
        return boxes[valid], scores[valid], classes[valid]
    
    @staticmethod
    def apply_class_confidence_filter(boxes, scores, classes, class_thresholds):
        """Use different confidence thresholds per class"""
        valid = np.array([scores[i] >= class_thresholds.get(int(classes[i]), 0.5) 
                         for i in range(len(scores))])
        
        return boxes[valid], scores[valid], classes[valid]


# ============================================================================
# ENHANCED MODEL MANAGER
# ============================================================================

class EnhancedDetector:
    """YOLO detector with advanced features"""
    
    def __init__(self, model_path=None):
        self.model_path = model_path or "retail_deployment/best.pt"
        self.model = None
        self.device = DEVICE
        self.preprocessor = ImagePreprocessor()
        self.postprocessor = DetectionPostProcessor()
        self.load_model()
    
    def load_model(self):
        """Load YOLO model with error handling"""
        if not os.path.exists(self.model_path):
            # Try to download if it's a YOLO variant
            if self.model_path.startswith("yolo"):
                print(f"Downloading model: {self.model_path}...")
        
        try:
            self.model = YOLO(self.model_path)
            self.model.to(self.device)
            print(f"✓ Model loaded: {self.model_path}")
        except Exception as e:
            print(f"✗ Error loading model: {e}")
            self.model = None
    
    def switch_model(self, model_path):
        """Switch to different model"""
        self.model_path = model_path
        self.load_model()
    
    def detect(self, image, conf=0.5, iou=0.45, enable_preprocessing=True, 
               enable_nms=True, min_area=64):
        """Enhanced detection with preprocessing and post-processing"""
        
        if self.model is None:
            return None, "Model not loaded", []
        
        try:
            # Convert PIL to numpy
            image_np = np.array(image) if isinstance(image, Image.Image) else image
            
            # Preprocessing
            if enable_preprocessing:
                image_np = self.preprocessor.preprocess(image_np, 
                                                       enable_clahe=True,
                                                       enable_sharpness=True)
            
            # Inference
            results = self.model(image_np, conf=conf, iou=iou)
            
            if len(results) == 0:
                return None, "No detections", []
            
            result = results[0]
            
            # Extract boxes, scores, classes
            boxes = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()
            
            # Post-processing
            if enable_nms:
                # Filter by size
                boxes, scores, classes = self.postprocessor.filter_by_size(
                    boxes, scores, classes, min_area=min_area
                )
                
                # Additional NMS
                if len(boxes) > 0:
                    keep_idx, scores, classes = self.postprocessor.apply_nms(
                        boxes, scores, classes, iou_threshold=iou
                    )
                    boxes = boxes[keep_idx]
            
            return result, None, list(zip(boxes, scores, classes))
        
        except Exception as e:
            return None, f"Detection error: {str(e)}", []
    
    def get_model_info(self):
        """Get information about loaded model"""
        if self.model is None:
            return "No model loaded"
        
        info = f"""
        **Model Information:**
        - Path: {self.model_path}
        - Type: {self.model.model.__class__.__name__}
        - Parameters: {sum(p.numel() for p in self.model.model.parameters()) / 1e6:.1f}M
        - Classes: {len(self.model.names)}
        - Device: {self.device}
        """
        return info


# Initialize detector
detector = EnhancedDetector()


# ============================================================================
# DETECTION & VISUALIZATION
# ============================================================================

def draw_detections(image, result, detections, show_confidence=True):
    """Draw bounding boxes with enhanced visualization"""
    image_np = np.array(image)
    
    if not detections:
        return image, "No detections"
    
    boxes_drawn = 0
    
    for box, conf, cls in detections:
        x1, y1, x2, y2 = map(int, box)
        
        # Color based on confidence
        if conf > 0.8:
            color = (0, 255, 0)  # Green - high confidence
            thickness = 3
        elif conf > 0.6:
            color = (0, 255, 255)  # Yellow - medium confidence
            thickness = 2
        else:
            color = (255, 0, 0)  # Red - low confidence
            thickness = 2
        
        # Draw rectangle
        cv2.rectangle(image_np, (x1, y1), (x2, y2), color, thickness)
        
        # Get class name
        class_names = result.names if result else {}
        class_name = class_names.get(int(cls), f"Class {int(cls)}")
        
        # Draw label
        if show_confidence:
            label = f"{class_name}: {conf:.1%}"
        else:
            label = class_name
        
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
        label_ymin = max(y1, label_size[1] + 6)
        
        cv2.rectangle(image_np, (x1, label_ymin - label_size[1] - 8),
                     (x1 + label_size[0], label_ymin), color, -1)
        cv2.putText(image_np, label, (x1, label_ymin - 3),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        boxes_drawn += 1
    
    return Image.fromarray(image_np), f"Detected {boxes_drawn} objects"


def calculate_enhanced_risk(detections, image_size):
    """Enhanced risk scoring"""
    if not detections:
        return 0.0, "✓ Safe - No anomalies detected", "LOW"
    
    num_detections = len(detections)
    confidence_scores = [d[1] for d in detections]
    avg_confidence = np.mean(confidence_scores)
    
    # Advanced risk calculation
    if num_detections == 0:
        risk = 0.0
        status = "✓ Safe"
        level = "LOW"
    elif num_detections <= 2 and avg_confidence < 0.6:
        risk = 0.2
        status = "✓ Low Risk - Isolated detections"
        level = "LOW"
    elif num_detections <= 3 and avg_confidence < 0.7:
        risk = 0.4
        status = "⚠ Medium Risk - Multiple detections"
        level = "MEDIUM"
    elif num_detections <= 5:
        risk = 0.6
        status = "⚠ Medium-High Risk"
        level = "MEDIUM-HIGH"
    elif avg_confidence > 0.85:
        risk = 0.9
        status = "🚨 High Risk - Multiple high-confidence detections"
        level = "HIGH"
    else:
        risk = 0.8
        status = "🚨 High Risk"
        level = "CRITICAL"
    
    return risk, status, level


# ============================================================================
# GRADIO INTERFACE
# ============================================================================

def process_image(image, selected_model, confidence, enable_preprocessing,
                 enable_nms, show_confidence):
    """Main processing function"""
    
    if image is None:
        return None, "⚠ No image provided", 0.0, "No image", "No detections", "LOW"
    
    # Switch model if needed
    if selected_model and selected_model != detector.model_path:
        detector.switch_model(selected_model)
    
    # Run detection
    result, error, detections = detector.detect(
        image,
        conf=confidence,
        enable_preprocessing=enable_preprocessing,
        enable_nms=enable_nms
    )
    
    if error:
        return image, f"✗ {error}", 0.0, "Error", error, "ERROR"
    
    # Draw results
    annotated, detection_msg = draw_detections(image, result, detections, show_confidence)
    
    # Calculate risk
    risk_score, risk_status, risk_level = calculate_enhanced_risk(detections, image.size)
    
    # Generate details
    if detections:
        detail_text = f"**Detections: {len(detections)}**\n"
        detail_text += f"Average Confidence: {np.mean([d[1] for d in detections]):.1%}\n\n"
        for i, (box, conf, cls) in enumerate(detections[:8], 1):
            class_names = result.names if result else {}
            class_name = class_names.get(int(cls), f"Class {int(cls)}")
            detail_text += f"{i}. {class_name}: {conf:.1%}\n"
    else:
        detail_text = "✓ No anomalies detected"
    
    return annotated, detection_msg, risk_score, risk_status, detail_text, risk_level


def create_interface():
    """Create enhanced Gradio interface"""
    
    with gr.Blocks(title="🛡️ Retail Shield AI", theme=gr.themes.Soft()) as demo:
        
        # Header
        gr.Markdown("""
        # 🛡️ Retail Shield AI - Enhanced
        **GPU-Powered Loss Prevention Detection System**
        
        Advanced YOLO Detection with Preprocessing & Post-processing
        """)
        
        # System Status
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown(f"""
                ### ✓ System Status
                - **Device**: {GPU_NAME}
                - **PyTorch**: {torch.__version__}
                - **CUDA**: {'Enabled' if torch.cuda.is_available() else 'Disabled'}
                """)
            
            with gr.Column(scale=1):
                model_info = gr.Markdown(detector.get_model_info())
        
        # Main interface
        with gr.Row():
            # Input column
            with gr.Column(scale=1):
                gr.Markdown("### 📤 Input & Settings")
                
                image_input = gr.Image(
                    label="📸 Upload Retail Image",
                    type="pil",
                    sources=["upload", "webcam"]
                )
                
                # Model selection
                model_dropdown = gr.Dropdown(
                    choices=list(AVAILABLE_MODELS.keys()),
                    value="YOLOv8m (Default - Balanced)",
                    label="🤖 Model Selection",
                    info="Switch between different YOLO versions"
                )
                
                # Detection parameters
                with gr.Group(label="🔧 Detection Parameters"):
                    confidence = gr.Slider(
                        minimum=0.1,
                        maximum=0.95,
                        value=0.5,
                        step=0.05,
                        label="Confidence Threshold",
                        info="Higher = fewer false positives"
                    )
                    
                    enable_preprocessing = gr.Checkbox(
                        value=True,
                        label="✨ Enable Preprocessing (CLAHE)",
                        info="Enhances image contrast for better detection"
                    )
                    
                    enable_nms = gr.Checkbox(
                        value=True,
                        label="🎯 Enable NMS Post-processing",
                        info="Removes duplicate/overlapping detections"
                    )
                    
                    show_confidence = gr.Checkbox(
                        value=True,
                        label="📊 Show Confidence Scores"
                    )
                
                process_btn = gr.Button(
                    "🔍 Analyze Image",
                    variant="primary",
                    size="lg"
                )
            
            # Output column
            with gr.Column(scale=2):
                gr.Markdown("### 📊 Detection Results")
                
                annotated_output = gr.Image(
                    label="🎨 Detection Visualization",
                    type="pil"
                )
                
                detection_info = gr.Textbox(
                    label="Detection Summary",
                    interactive=False,
                    lines=2
                )
                
                # Risk assessment
                with gr.Row():
                    with gr.Column(scale=1):
                        risk_gauge = gr.Number(
                            label="📈 Risk Score (0-1)",
                            interactive=False
                        )
                    
                    with gr.Column(scale=1):
                        risk_level = gr.Textbox(
                            label="🎚️ Risk Level",
                            interactive=False
                        )
                
                risk_status = gr.Textbox(
                    label="⚠️ Risk Assessment",
                    interactive=False,
                    lines=2
                )
                
                # Detailed detections
                detection_details = gr.Markdown(
                    label="📋 Detection Details",
                    value="No detections yet"
                )
        
        # Tabs for additional info
        with gr.Tab("📚 Guide"):
            gr.Markdown("""
            ## 🎯 How to Get Better Detection
            
            ### 1. **Model Selection**
            - **YOLOv8m** (default): Fast, balanced accuracy
            - **YOLOv8l**: Better accuracy (~20% slower)
            - **YOLOv8x**: Best accuracy (~50% slower)
            - **YOLOv9m/10m**: Latest architecture, improved filtering
            
            ### 2. **Preprocessing**
            - **CLAHE**: Enhances low-light images
            - Improves detection of small objects
            - Slightly slower processing
            
            ### 3. **Post-processing**
            - **NMS**: Removes duplicate detections
            - **Size Filter**: Removes very small noise
            - Improves precision
            
            ### 4. **Confidence Threshold**
            - **0.3-0.4**: Catch more objects (more false positives)
            - **0.5**: Balanced (default)
            - **0.6-0.7**: Fewer false positives
            - **0.8+**: Only high-confidence detections
            
            ### ⭐ **Recommended Settings**
            - Model: YOLOv8l (best balance)
            - Confidence: 0.4-0.5
            - Preprocessing: ON
            - NMS: ON
            """)
        
        with gr.Tab("🔧 Advanced"):
            gr.Markdown(f"""
            ## System Information
            
            **Hardware:**
            - GPU: {GPU_NAME}
            - GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB
            
            **Software:**
            - PyTorch: {torch.__version__}
            - Ultralytics: Latest
            - Device: {DEVICE}
            
            **Available Models:**
            {chr(10).join([f'- {name}' for name in AVAILABLE_MODELS.keys()])}
            """)
        
        # Connect button
        process_btn.click(
            fn=process_image,
            inputs=[image_input, model_dropdown, confidence, 
                   enable_preprocessing, enable_nms, show_confidence],
            outputs=[annotated_output, detection_info, risk_gauge, 
                    risk_status, detection_details, risk_level]
        )
    
    return demo


# ============================================================================
# LAUNCH
# ============================================================================

if __name__ == "__main__":
    print("\n🚀 Launching Enhanced Retail Shield AI...")
    print(f"GPU: {GPU_NAME}")
    print(f"Model: {detector.model_path}")
    print(f"Status: {'Ready ✓' if detector.model else 'Error ✗'}\n")
    
    demo = create_interface()
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=True,
        show_error=True
    )
