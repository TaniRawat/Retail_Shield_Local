"""
FastAPI Backend for Retail Shield AI
Serves detection API for the Frontend
"""

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
import torch
import time
import json
import io
from typing import List, Dict, Any
import base64
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI
app = FastAPI(
    title="Retail Shield AI API",
    description="GPU-Powered Loss Prevention Detection System",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins (restrict in production)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# CONFIGURATION
# ============================================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = {
    "yolov8m": "retail_deployment/best.pt",
    "yolov8l": "yolov8l.pt",
    "yolov8x": "yolov8x.pt",
    "yolov10m": "yolov10m.pt",
    "yolov9m": "yolov9m.pt"
}

# Model cache
model_cache = {}

# Class colors for visualization
CLASS_COLORS = {
    'cash': (0, 255, 0),
    'hand': (255, 255, 0),
    'product': (0, 255, 255),
    'cashier': (255, 0, 255),
    'customer': (255, 107, 157),
    'scan': (196, 69, 105),
    'bag': (196, 69, 105),
    'payment': (248, 180, 0),
    'kiosk': (76, 175, 80),
    'counter': (33, 150, 243)
}

# ============================================================================
# IMAGE PREPROCESSING
# ============================================================================

class ImagePreprocessor:
    """Enhanced image preprocessing"""
    
    @staticmethod
    def apply_clahe(image):
        """Apply CLAHE for contrast enhancement"""
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            
            enhanced = cv2.merge([l, a, b])
            return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        return image
    
    @staticmethod
    def preprocess(image, enable_clahe=True):
        """Preprocess image"""
        if enable_clahe:
            image = ImagePreprocessor.apply_clahe(image)
        
        return image

# ============================================================================
# MODEL MANAGEMENT
# ============================================================================

def get_model(model_name: str):
    """Load or retrieve cached model"""
    if model_name not in model_cache:
        model_path = MODEL_PATH.get(model_name, MODEL_PATH['yolov8m'])
        logger.info(f"Loading model: {model_name} from {model_path}")
        
        try:
            model = YOLO(model_path)
            model.to(DEVICE)
            model_cache[model_name] = model
        except Exception as e:
            logger.error(f"Error loading model {model_name}: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Model loading error: {str(e)}")
    
    return model_cache[model_name]

# ============================================================================
# DETECTION
# ============================================================================

async def run_detection(
    image: np.ndarray,
    model_name: str = "yolov8m",
    confidence: float = 0.5,
    enable_preprocessing: bool = True,
    enable_nms: bool = True
) -> Dict[str, Any]:
    """Run detection on image"""
    
    start_time = time.time()
    
    # Load model
    model = get_model(model_name)
    
    # Preprocess
    if enable_preprocessing:
        image = ImagePreprocessor.preprocess(image, enable_clahe=True)
    
    # Run inference
    inf_start = time.time()
    results = model(image, conf=confidence, iou=0.45, verbose=False)
    inf_time = (time.time() - inf_start) * 1000
    
    # Extract detections
    detections = []
    result = results[0]
    
    if result.boxes is not None:
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()
        
        for box, score, cls in zip(boxes, scores, classes):
            class_name = result.names[int(cls)]
            detections.append({
                "class_name": class_name,
                "class_id": int(cls),
                "confidence": float(score),
                "bbox": {
                    "x1": float(box[0]),
                    "y1": float(box[1]),
                    "x2": float(box[2]),
                    "y2": float(box[3])
                }
            })
    
    # Draw annotations
    annotated_image = draw_boxes(image, detections, result.names)
    annotated_base64 = image_to_base64(annotated_image)
    
    processing_time = (time.time() - start_time) * 1000
    
    return {
        "detections": detections,
        "count": len(detections),
        "annotated_image": annotated_base64,
        "processing_time": f"{processing_time:.0f}",
        "inference_time": f"{inf_time:.0f}",
        "model": model_name,
        "device": DEVICE,
        "image_size": image.shape[:2]
    }

def draw_boxes(image: np.ndarray, detections: List[Dict], class_names: Dict) -> np.ndarray:
    """Draw bounding boxes on image"""
    image_copy = image.copy()
    
    for detection in detections:
        bbox = detection['bbox']
        x1, y1, x2, y2 = int(bbox['x1']), int(bbox['y1']), int(bbox['x2']), int(bbox['y2'])
        
        class_name = detection['class_name']
        confidence = detection['confidence']
        
        # Get color
        color = CLASS_COLORS.get(class_name, (255, 0, 0))
        
        # Determine thickness based on confidence
        thickness = 3 if confidence > 0.7 else 2
        
        # Draw box
        cv2.rectangle(image_copy, (x1, y1), (x2, y2), color, thickness)
        
        # Draw label
        label = f"{class_name}: {confidence:.1%}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        text_color = (255, 255, 255)
        
        text_size = cv2.getTextSize(label, font, font_scale, 2)[0]
        text_y = max(y1, text_size[1] + 4)
        
        # Background for text
        cv2.rectangle(image_copy,
                     (x1, text_y - text_size[1] - 4),
                     (x1 + text_size[0], text_y),
                     color, -1)
        
        # Text
        cv2.putText(image_copy, label, (x1, text_y - 2),
                   font, font_scale, text_color, 2)
    
    return image_copy

def image_to_base64(image: np.ndarray) -> str:
    """Convert image to base64 string"""
    _, buffer = cv2.imencode('.jpg', image)
    jpg_as_text = base64.b64encode(buffer).decode()
    return f"data:image/jpeg;base64,{jpg_as_text}"

# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Retail Shield AI API",
        "version": "1.0.0",
        "status": "running",
        "device": DEVICE,
        "available_models": list(MODEL_PATH.keys())
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "ok",
        "gpu_available": torch.cuda.is_available(),
        "device": DEVICE,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
        "gpu_memory": f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB" if torch.cuda.is_available() else "N/A"
    }

@app.get("/models")
async def list_models():
    """List available models"""
    return {
        "models": list(MODEL_PATH.keys()),
        "default": "yolov8m"
    }

@app.post("/api/detect")
async def detect(
    image: UploadFile = File(...),
    settings: str = None
):
    """
    Run detection on uploaded image
    
    Args:
        image: Image file (JPEG, PNG, etc)
        settings: JSON string with detection settings
    
    Returns:
        Detection results with annotated image
    """
    
    try:
        # Parse settings
        if settings:
            settings_dict = json.loads(settings)
        else:
            settings_dict = {
                "model": "yolov8m",
                "confidence": 0.5,
                "preprocessing": True,
                "nms": True
            }
        
        # Read image
        contents = await image.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image")
        
        # Run detection
        result = await run_detection(
            image=img,
            model_name=settings_dict.get("model", "yolov8m"),
            confidence=float(settings_dict.get("confidence", 0.5)),
            enable_preprocessing=bool(settings_dict.get("preprocessing", True)),
            enable_nms=bool(settings_dict.get("nms", True))
        )
        
        return JSONResponse(result)
    
    except Exception as e:
        logger.error(f"Detection error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Detection error: {str(e)}")

@app.get("/api/info")
async def model_info():
    """Get model information"""
    try:
        model = get_model("yolov8m")
        return {
            "model": "YOLOv8m",
            "classes": model.names,
            "num_classes": len(model.names),
            "device": DEVICE,
            "input_size": 640,
            "mAP50": 0.832
        }
    except Exception as e:
        logger.error(f"Info error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# ============================================================================
# STARTUP & SHUTDOWN
# ============================================================================

@app.on_event("startup")
async def startup_event():
    """Load models on startup"""
    logger.info("===== Retail Shield AI API Starting =====")
    logger.info(f"Device: {DEVICE}")
    logger.info(f"GPU Available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        logger.info(f"GPU Device: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Preload default model
    try:
        logger.info("Preloading default model (yolov8m)...")
        get_model("yolov8m")
        logger.info("✓ Model loaded successfully")
    except Exception as e:
        logger.error(f"✗ Error loading model: {str(e)}")

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("Retail Shield AI API Shutting Down")
    model_cache.clear()
    torch.cuda.empty_cache()

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    
    print("""
    ╔══════════════════════════════════════════════════════════╗
    ║     🛡️  RETAIL SHIELD AI - FASTAPI BACKEND SERVER       ║
    ╚══════════════════════════════════════════════════════════╝
    """)
    
    print(f"\n✓ Device: {DEVICE}")
    print(f"✓ Port: 8000")
    print(f"✓ API Docs: http://localhost:8000/docs")
    print(f"✓ Frontend: http://localhost:3000\n")
    
    uvicorn.run(
        "backend:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
