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
import requests
import asyncio

# MediaPipe for enhanced hand detection
try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    mp = None
    mp_python = None
    mp_vision = None

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================================
# ROBOFLOW API CONFIGURATION
# ============================================================================

ROBOFLOW_CONFIG = {
    "api_url": "https://serverless.roboflow.com",  # Use serverless endpoint
    "api_key": "kCrqBC7pQ5NHOmkhaUDw",
    "currency_model": "currency-detection-cgpjn/1",
    # Add more models here as needed
    "enabled": True
}

class RoboflowClient:
    """Client for Roboflow Inference API"""
    
    def __init__(self, api_url: str, api_key: str):
        self.api_url = api_url
        self.api_key = api_key
    
    def infer(self, image: np.ndarray, model_id: str, confidence: float = 0.5) -> Dict:
        """
        Run inference on image using Roboflow model
        
        Args:
            image: OpenCV image (BGR)
            model_id: Roboflow model ID (e.g., "currency-detection-cgpjn/1")
            confidence: Confidence threshold (0-1)
            
        Returns:
            Detection results dict
        """
        try:
            # Convert image to base64
            _, buffer = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 90])
            img_base64 = base64.b64encode(buffer).decode('utf-8')
            
            # Prepare request - confidence as percentage (0-100), use lower threshold
            url = f"{self.api_url}/{model_id}"
            conf_pct = max(10, int(confidence * 100))  # At least 10%
            params = {
                "api_key": self.api_key,
                "confidence": conf_pct
            }
            
            logger.info(f"Calling Roboflow API: {url} with confidence={conf_pct}%")
            
            # Send request - image as base64 in body
            response = requests.post(
                url,
                params=params,
                data=img_base64,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                timeout=15
            )
            
            logger.info(f"Roboflow response status: {response.status_code}")
            
            if response.status_code == 200:
                result = response.json()
                logger.info(f"Roboflow predictions: {len(result.get('predictions', []))}")
                if result.get('predictions'):
                    logger.info(f"First prediction: {result['predictions'][0]}")
                return result
            else:
                logger.error(f"Roboflow API error: {response.status_code} - {response.text}")
                return {"predictions": []}
                
        except Exception as e:
            logger.error(f"Roboflow inference error: {str(e)}")
            return {"predictions": []}

# Initialize Roboflow client
roboflow_client = RoboflowClient(
    api_url=ROBOFLOW_CONFIG["api_url"],
    api_key=ROBOFLOW_CONFIG["api_key"]
)

# ============================================================================
# MEDIAPIPE HAND DETECTOR
# ============================================================================

class MediaPipeHandDetector:
    """Enhanced hand detection using MediaPipe Tasks API"""
    
    def __init__(self):
        if not MEDIAPIPE_AVAILABLE:
            logger.warning("MediaPipe not available - hand detection disabled")
            self.detector = None
            return
        
        # Try to use the legacy solutions API first
        try:
            # Check if solutions module exists
            if hasattr(mp, 'solutions') and hasattr(mp.solutions, 'hands'):
                self.use_legacy = True
                self.mp_hands = mp.solutions.hands
                self.mp_drawing = mp.solutions.drawing_utils
                self.detector = self.mp_hands.Hands(
                    static_image_mode=True,
                    max_num_hands=4,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5
                )
                logger.info("✓ MediaPipe Hand Detector initialized (Legacy API)")
            else:
                # Use simple OpenCV-based hand detection as fallback
                self.use_legacy = False
                self.detector = "opencv"
                logger.info("✓ MediaPipe installed but using OpenCV skin detection fallback")
        except Exception as e:
            logger.warning(f"MediaPipe hand detection setup error: {e}")
            self.detector = None
    
    def detect(self, image: np.ndarray) -> List[Dict]:
        """
        Detect hands in image
        
        Args:
            image: OpenCV image (BGR)
            
        Returns:
            List of hand detections with bounding boxes
        """
        if self.detector is None:
            return []
        
        try:
            if self.use_legacy and hasattr(self, 'mp_hands'):
                return self._detect_mediapipe(image)
            else:
                return self._detect_skin(image)
        except Exception as e:
            logger.error(f"Hand detection error: {str(e)}")
            return []
    
    def _detect_mediapipe(self, image: np.ndarray) -> List[Dict]:
        """MediaPipe-based hand detection"""
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        
        results = self.detector.process(img_rgb)
        
        detections = []
        if results.multi_hand_landmarks:
            for hand_idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                x_coords = [lm.x for lm in hand_landmarks.landmark]
                y_coords = [lm.y for lm in hand_landmarks.landmark]
                
                x1 = max(0, min(x_coords) * w - 20)
                y1 = max(0, min(y_coords) * h - 20)
                x2 = min(w, max(x_coords) * w + 20)
                y2 = min(h, max(y_coords) * h + 20)
                
                hand_type = "Unknown"
                confidence = 0.8
                if results.multi_handedness:
                    hand_type = results.multi_handedness[hand_idx].classification[0].label
                    confidence = results.multi_handedness[hand_idx].classification[0].score
                
                detections.append({
                    "class_name": f"hand ({hand_type})",
                    "class_id": -1,
                    "confidence": float(confidence),
                    "bbox": {
                        "x1": float(x1),
                        "y1": float(y1),
                        "x2": float(x2),
                        "y2": float(y2)
                    },
                    "source": "mediapipe"
                })
        
        return detections
    
    def _detect_skin(self, image: np.ndarray) -> List[Dict]:
        """Simple skin-color based hand detection fallback"""
        h, w = image.shape[:2]
        
        # Convert to YCrCb color space for skin detection
        ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
        
        # Skin color range in YCrCb
        lower_skin = np.array([0, 135, 85])
        upper_skin = np.array([255, 180, 135])
        
        # Create mask
        skin_mask = cv2.inRange(ycrcb, lower_skin, upper_skin)
        
        # Morphological operations to clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        detections = []
        for contour in contours:
            area = cv2.contourArea(contour)
            # Filter by area (hands are usually medium-sized regions)
            if area > 3000 and area < (w * h * 0.5):
                x, y, cw, ch = cv2.boundingRect(contour)
                # Aspect ratio filter
                aspect = cw / ch if ch > 0 else 0
                if 0.3 < aspect < 3.0:
                    detections.append({
                        "class_name": "hand (skin)",
                        "class_id": -1,
                        "confidence": 0.6,
                        "bbox": {
                            "x1": float(x),
                            "y1": float(y),
                            "x2": float(x + cw),
                            "y2": float(y + ch)
                        },
                        "source": "skin_detection"
                    })
        
        return detections[:4]  # Limit to 4 hands max
    
    def close(self):
        """Release resources"""
        if self.detector and hasattr(self.detector, 'close'):
            self.detector.close()

# Initialize MediaPipe hand detector
hand_detector = MediaPipeHandDetector()

# ============================================================================
# GESTURE RECOGNIZER
# ============================================================================

# Gesture to retail behavior mapping
GESTURE_BEHAVIOR_MAP = {
    "Closed_Fist": {"behavior": "grabbing", "risk": "high", "description": "Hand grabbing object"},
    "Open_Palm": {"behavior": "reaching", "risk": "medium", "description": "Open hand reaching"},
    "Pointing_Up": {"behavior": "pointing", "risk": "low", "description": "Pointing gesture"},
    "Thumb_Up": {"behavior": "ok_sign", "risk": "low", "description": "Approval gesture"},
    "Thumb_Down": {"behavior": "rejection", "risk": "low", "description": "Rejection gesture"},
    "Victory": {"behavior": "peace_sign", "risk": "low", "description": "Peace/victory sign"},
    "ILoveYou": {"behavior": "greeting", "risk": "low", "description": "Greeting gesture"},
}

class GestureRecognizer:
    """
    Hand gesture recognition using MediaPipe Tasks API.
    Detects gestures like grabbing, pointing, open palm, etc.
    """
    
    def __init__(self, model_path: str = "models/gesture_recognizer.task"):
        self.recognizer = None
        self.model_path = model_path
        
        if not MEDIAPIPE_AVAILABLE:
            logger.warning("MediaPipe not available - gesture recognition disabled")
            return
        
        try:
            # Try to use MediaPipe Tasks API for gesture recognition
            if mp_vision and hasattr(mp_vision, 'GestureRecognizer'):
                import os
                if os.path.exists(model_path):
                    base_options = mp_python.BaseOptions(model_asset_path=model_path)
                    options = mp_vision.GestureRecognizerOptions(
                        base_options=base_options,
                        num_hands=2,
                        min_hand_detection_confidence=0.5,
                        min_hand_presence_confidence=0.5,
                        min_tracking_confidence=0.5
                    )
                    self.recognizer = mp_vision.GestureRecognizer.create_from_options(options)
                    logger.info("✓ MediaPipe Gesture Recognizer initialized")
                else:
                    logger.warning(f"Gesture model not found at {model_path}")
                    self._init_fallback()
            else:
                self._init_fallback()
        except Exception as e:
            logger.warning(f"Gesture recognizer init error: {e}")
            self._init_fallback()
    
    def _init_fallback(self):
        """Initialize fallback rule-based gesture detection"""
        self.recognizer = "fallback"
        logger.info("✓ Using fallback rule-based gesture detection")
    
    def recognize(self, image: np.ndarray, hand_landmarks: List = None) -> List[Dict]:
        """
        Recognize gestures in the image.
        
        Args:
            image: OpenCV image (BGR)
            hand_landmarks: Optional pre-detected hand landmarks
            
        Returns:
            List of gesture detections
        """
        if self.recognizer is None:
            return []
        
        try:
            if self.recognizer == "fallback":
                return self._fallback_gestures(image)
            else:
                return self._mediapipe_gestures(image)
        except Exception as e:
            logger.error(f"Gesture recognition error: {e}")
            return []
    
    def _mediapipe_gestures(self, image: np.ndarray) -> List[Dict]:
        """Use MediaPipe Tasks API for gesture recognition"""
        # Convert BGR to RGB
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        
        # Create MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        
        # Recognize gestures
        result = self.recognizer.recognize(mp_image)
        
        gestures = []
        if result.gestures:
            for i, gesture_list in enumerate(result.gestures):
                if gesture_list:
                    top_gesture = gesture_list[0]
                    gesture_name = top_gesture.category_name
                    confidence = top_gesture.score
                    
                    # Get hand landmarks for bounding box
                    bbox = {"x1": 0, "y1": 0, "x2": w, "y2": h}
                    if result.hand_landmarks and i < len(result.hand_landmarks):
                        landmarks = result.hand_landmarks[i]
                        x_coords = [lm.x * w for lm in landmarks]
                        y_coords = [lm.y * h for lm in landmarks]
                        bbox = {
                            "x1": max(0, min(x_coords) - 20),
                            "y1": max(0, min(y_coords) - 20),
                            "x2": min(w, max(x_coords) + 20),
                            "y2": min(h, max(y_coords) + 20)
                        }
                    
                    # Get behavior mapping
                    behavior_info = GESTURE_BEHAVIOR_MAP.get(gesture_name, {
                        "behavior": gesture_name.lower(),
                        "risk": "unknown",
                        "description": f"{gesture_name} gesture"
                    })
                    
                    gestures.append({
                        "gesture": gesture_name,
                        "behavior": behavior_info["behavior"],
                        "risk_level": behavior_info["risk"],
                        "description": behavior_info["description"],
                        "confidence": float(confidence),
                        "bbox": bbox,
                        "source": "mediapipe_gesture"
                    })
        
        return gestures
    
    def _fallback_gestures(self, image: np.ndarray) -> List[Dict]:
        """
        Rule-based gesture detection fallback.
        Analyzes hand shape to infer basic gestures.
        """
        # Use skin detection to find hands
        h, w = image.shape[:2]
        ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
        
        lower_skin = np.array([0, 135, 85])
        upper_skin = np.array([255, 180, 135])
        skin_mask = cv2.inRange(ycrcb, lower_skin, upper_skin)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)
        
        contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        gestures = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 3000 or area > (w * h * 0.4):
                continue
            
            # Analyze contour shape
            hull = cv2.convexHull(contour, returnPoints=False)
            if len(hull) < 3:
                continue
            
            try:
                defects = cv2.convexityDefects(contour, hull)
            except:
                continue
            
            if defects is None:
                continue
            
            # Count significant defects (fingers)
            finger_count = 0
            for i in range(defects.shape[0]):
                s, e, f, d = defects[i, 0]
                if d > 10000:  # Significant defect depth
                    finger_count += 1
            
            # Determine gesture based on finger count
            x, y, cw, ch = cv2.boundingRect(contour)
            bbox = {"x1": float(x), "y1": float(y), "x2": float(x+cw), "y2": float(y+ch)}
            
            if finger_count == 0:
                gesture = "Closed_Fist"
                behavior = "grabbing"
                risk = "high"
            elif finger_count == 1:
                gesture = "Pointing"
                behavior = "pointing"
                risk = "medium"
            elif finger_count >= 4:
                gesture = "Open_Palm"
                behavior = "reaching"
                risk = "medium"
            else:
                gesture = "Partial_Open"
                behavior = "handling"
                risk = "medium"
            
            gestures.append({
                "gesture": gesture,
                "behavior": behavior,
                "risk_level": risk,
                "description": f"{gesture.replace('_', ' ')} detected",
                "confidence": 0.6,
                "bbox": bbox,
                "source": "rule_based"
            })
        
        return gestures[:2]  # Max 2 gestures
    
    def close(self):
        """Release resources"""
        if self.recognizer and self.recognizer != "fallback":
            self.recognizer.close()

# Initialize gesture recognizer
gesture_recognizer = GestureRecognizer()

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def non_max_suppression(boxes, scores, iou_threshold=0.5):
    """Apply Non-Maximum Suppression to boxes"""
    if len(boxes) == 0:
        return np.array([], dtype=int)
    
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        
        w = np.maximum(0, xx2 - xx1)
        h = np.maximum(0, yy2 - yy1)
        
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    
    return np.array(keep, dtype=int)

def compute_iou(box1: Dict, box2: Dict) -> float:
    """Compute IoU between two bounding boxes"""
    x1 = max(box1["x1"], box2["x1"])
    y1 = max(box1["y1"], box2["y1"])
    x2 = min(box1["x2"], box2["x2"])
    y2 = min(box1["y2"], box2["y2"])
    
    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    
    box1_area = (box1["x2"] - box1["x1"]) * (box1["y2"] - box1["y1"])
    box2_area = (box2["x2"] - box2["x1"]) * (box2["y2"] - box2["y1"])
    
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0

def fuse_detections(detections: List[Dict], iou_threshold: float = 0.4) -> List[Dict]:
    """
    Fuse detections from multiple sources, removing duplicates.
    Gestures are kept separate from hand detections.
    Priority: YOLO > MediaPipe > Skin Detection > Roboflow > Gesture
    
    Args:
        detections: List of detection dicts with bbox, class_name, source
        iou_threshold: IoU threshold for considering boxes as duplicates
    
    Returns:
        Deduplicated list of detections
    """
    if len(detections) <= 1:
        return detections
    
    # Separate gesture detections (don't fuse these)
    gesture_dets = [d for d in detections if d.get("source") == "gesture"]
    other_dets = [d for d in detections if d.get("source") != "gesture"]
    
    # Sort by source priority and confidence
    source_priority = {"yolo": 0, "yolo_low_conf": 1, "mediapipe": 2, "roboflow": 3, "skin_detection": 4}
    
    sorted_dets = sorted(
        other_dets, 
        key=lambda d: (source_priority.get(d.get("source", ""), 5), -d["confidence"])
    )
    
    keep = []
    for det in sorted_dets:
        is_duplicate = False
        det_class = det["class_name"].lower()
        
        for kept in keep:
            kept_class = kept["class_name"].lower()
            
            # Check if same class type (both hands or both cash)
            both_hands = "hand" in det_class and "hand" in kept_class
            both_cash = "cash" in det_class and "cash" in kept_class
            
            if both_hands or both_cash:
                iou = compute_iou(det["bbox"], kept["bbox"])
                if iou > iou_threshold:
                    is_duplicate = True
                    # Update kept detection if new one has higher confidence
                    if det["confidence"] > kept["confidence"]:
                        kept.update({
                            "confidence": det["confidence"],
                            "source": f"{kept['source']}+{det['source']}"
                        })
                    break
        
        if not is_duplicate:
            keep.append(det)
    
    # Add gesture detections back (they don't get fused)
    keep.extend(gesture_dets)
    
    return keep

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
    "yolov8m-finetuned": "retail_deployment/finetuned.pt",  # Fine-tuned on your dataset
    "yolov8l": "yolov8l.pt",
    "yolov8x": "yolov8x.pt",
    "yolov10m": "yolov10m.pt",
    "yolov9m": "yolov9m.pt"
}

# Model cache
model_cache = {}

# Class colors for visualization - distinct colors for each class
CLASS_COLORS = {
    'cash': (0, 255, 0),       # Green - money is green!
    'hand': (255, 255, 0),     # Cyan - hands
    'product': (0, 165, 255),  # Orange - products
    'cashier': (255, 0, 255),  # Magenta - cashier
    'customer': (255, 107, 157), # Pink - customer
    'scan': (128, 0, 255),     # Purple - scanning action
    'bag': (0, 128, 255),      # Light blue - bags
    'payment': (248, 180, 0),  # Gold - payment action
    'kiosk': (76, 175, 80),    # Dark green - kiosk
    'counter': (33, 150, 243), # Blue - counter
    'class_10': (255, 128, 0)  # Orange-red - additional class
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
    enable_nms: bool = True,
    multi_scale: bool = False,  # Enable multi-scale for better accuracy
    high_accuracy: bool = False,  # High accuracy mode
    enable_currency_detection: bool = False  # Enable Roboflow currency model
) -> Dict[str, Any]:
    """Run detection on image with optional multi-scale inference"""
    
    start_time = time.time()
    logger.info(f"Starting detection: model={model_name}, conf={confidence}, high_accuracy={high_accuracy}, multi_scale={multi_scale}")
    logger.info(f"Image shape: {image.shape}")
    
    # Load model
    model = get_model(model_name)
    
    # Preprocess
    original_image = image.copy()  # Keep original for currency detection
    if enable_preprocessing:
        image = ImagePreprocessor.preprocess(image, enable_clahe=True)
    
    # Adjust settings for high accuracy mode - MUCH lower threshold
    if high_accuracy:
        confidence = min(confidence, 0.15)  # Very low threshold for high accuracy
        iou_threshold = 0.4
        logger.info(f"High accuracy mode: using confidence={confidence}")
    else:
        iou_threshold = 0.45
    
    inf_start = time.time()
    
    if multi_scale:
        # Multi-scale inference for better detection of small/large objects
        all_boxes = []
        all_scores = []
        all_classes = []
        
        scales = [480, 640, 800, 1024]  # Multiple image sizes for better coverage
        
        for scale in scales:
            # Use augment=True for test-time augmentation (helps with different orientations)
            results = model(image, conf=confidence * 0.7, iou=iou_threshold, 
                          imgsz=scale, verbose=False, augment=True)
            result = results[0]
            
            if result.boxes is not None and len(result.boxes) > 0:
                all_boxes.append(result.boxes.xyxy.cpu().numpy())
                all_scores.append(result.boxes.conf.cpu().numpy())
                all_classes.append(result.boxes.cls.cpu().numpy())
        
        # Merge results with NMS
        if all_boxes:
            boxes = np.vstack(all_boxes)
            scores = np.hstack(all_scores)
            classes = np.hstack(all_classes)
            
            # Apply NMS to merged detections
            keep = non_max_suppression(boxes, scores, iou_threshold=0.5)
            boxes = boxes[keep]
            scores = scores[keep]
            classes = classes[keep]
            
            # Filter by final confidence
            mask = scores >= confidence
            boxes = boxes[mask]
            scores = scores[mask]
            classes = classes[mask]
        else:
            boxes, scores, classes = np.array([]), np.array([]), np.array([])
        
        class_names = model.names
    else:
        # Standard single-scale inference
        results = model(image, conf=confidence, iou=iou_threshold, verbose=False)
        result = results[0]
        
        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()
            logger.info(f"YOLO detected {len(boxes)} objects")
        else:
            boxes, scores, classes = np.array([]), np.array([]), np.array([])
            logger.info("YOLO: No detections")
        
        class_names = result.names
    
    inf_time = (time.time() - inf_start) * 1000
    logger.info(f"YOLO inference time: {inf_time:.0f}ms, boxes: {len(boxes)}")
    
    # Extract detections from processed boxes
    detections = []
    
    if len(boxes) > 0:
        for box, score, cls in zip(boxes, scores, classes):
            cls_name = class_names[int(cls)] if isinstance(class_names, dict) else class_names[int(cls)]
            detections.append({
                "class_name": cls_name,
                "class_id": int(cls),
                "confidence": float(score),
                "bbox": {
                    "x1": float(box[0]),
                    "y1": float(box[1]),
                    "x2": float(box[2]),
                    "y2": float(box[3])
                },
                "source": "local"
            })
    
    # ================================================================
    # ROBOFLOW CURRENCY DETECTION (Enhanced cash detection)
    # ================================================================
    currency_detections = []
    if enable_currency_detection and ROBOFLOW_CONFIG["enabled"]:
        try:
            logger.info("Running Roboflow currency detection...")
            currency_result = roboflow_client.infer(
                original_image, 
                ROBOFLOW_CONFIG["currency_model"],
                confidence=confidence
            )
            
            if "predictions" in currency_result:
                for pred in currency_result["predictions"]:
                    # Convert Roboflow format to our format
                    x_center = pred.get("x", 0)
                    y_center = pred.get("y", 0)
                    width = pred.get("width", 0)
                    height = pred.get("height", 0)
                    
                    x1 = x_center - width / 2
                    y1 = y_center - height / 2
                    x2 = x_center + width / 2
                    y2 = y_center + height / 2
                    
                    currency_detections.append({
                        "class_name": f"💵 {pred.get('class', 'currency')}",
                        "class_id": 100 + len(currency_detections),  # Offset ID
                        "confidence": float(pred.get("confidence", 0)),
                        "bbox": {
                            "x1": float(x1),
                            "y1": float(y1),
                            "x2": float(x2),
                            "y2": float(y2)
                        },
                        "source": "roboflow_currency"
                    })
                    
            logger.info(f"Currency detections: {len(currency_detections)}")
        except Exception as e:
            logger.error(f"Currency detection error: {str(e)}")
    
    # Merge detections
    all_detections = detections + currency_detections
    
    # Draw annotations (include currency detections)
    annotated_image = draw_boxes(image, all_detections, class_names)
    annotated_base64 = image_to_base64(annotated_image)
    
    processing_time = (time.time() - start_time) * 1000
    
    return {
        "detections": all_detections,
        "count": len(all_detections),
        "local_count": len(detections),
        "currency_count": len(currency_detections),
        "annotated_image": annotated_base64,
        "processing_time": f"{processing_time:.0f}",
        "inference_time": f"{inf_time:.0f}",
        "model": model_name,
        "device": DEVICE,
        "image_size": image.shape[:2],
        "multi_scale": multi_scale,
        "high_accuracy": high_accuracy,
        "currency_detection": enable_currency_detection
    }

def draw_boxes(image: np.ndarray, detections: List[Dict], class_names: Dict) -> np.ndarray:
    """Draw bounding boxes on image with enhanced multi-source support"""
    image_copy = image.copy()
    
    for detection in detections:
        bbox = detection['bbox']
        x1, y1, x2, y2 = int(bbox['x1']), int(bbox['y1']), int(bbox['x2']), int(bbox['y2'])
        
        class_name = detection['class_name']
        confidence = detection['confidence']
        source = detection.get('source', 'local')
        
        # Get color based on source and class type
        if source == 'roboflow' or source == 'roboflow_currency' or '💵' in class_name:
            color = (0, 215, 255)  # Gold/Orange for currency
        elif source == 'mediapipe':
            color = (0, 255, 127)  # Spring green for mediapipe hands
        elif source == 'gesture':
            # Color by risk level from gesture info
            gesture_info = detection.get('gesture_info', {})
            risk = gesture_info.get('risk', 'low')
            if risk == 'high':
                color = (0, 0, 255)  # Red for high risk
            elif risk == 'medium':
                color = (0, 165, 255)  # Orange for medium risk
            else:
                color = (0, 255, 0)  # Green for low risk
        elif '🖐️' in class_name:
            # Fallback for gesture class names
            if 'grabbing' in class_name.lower() or 'concealing' in class_name.lower():
                color = (0, 0, 255)  # Red
            elif 'reaching' in class_name.lower() or 'pointing' in class_name.lower():
                color = (0, 165, 255)  # Orange
            else:
                color = (0, 255, 0)  # Green
        else:
            color = CLASS_COLORS.get(class_name, (255, 0, 0))
        
        # Determine thickness based on confidence
        thickness = 3 if confidence > 0.7 else 2
        
        # Draw box
        cv2.rectangle(image_copy, (x1, y1), (x2, y2), color, thickness)
        
        # Draw label (remove emoji for cleaner display in text)
        display_name = class_name.replace('💵 ', '').replace('🖐️ ', '') if ('💵' in class_name or '🖐️' in class_name) else class_name
        label = f"{display_name}: {confidence:.1%}"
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
    Run detection on uploaded image - Enhanced with multi-model fusion
    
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
            logger.info(f"Received settings: {settings_dict}")
        else:
            settings_dict = {
                "model": "yolov8m",
                "confidence": 0.35,  # Lower default like webcam
                "preprocessing": True,
                "nms": True,
                "multiScale": False,
                "highAccuracy": False,
                "currencyDetection": True,  # Enable by default
                "handDetection": True,
                "gestureRecognition": True
            }
            logger.info("Using default settings")
        
        # Read image
        contents = await image.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image")
        
        start_time = time.time()
        
        # Get model
        model_name = settings_dict.get("model", "yolov8m")
        model = get_model(model_name)
        
        # Base confidence threshold
        base_confidence = float(settings_dict.get("confidence", 0.35))
        high_accuracy = bool(settings_dict.get("highAccuracy", False))
        
        if high_accuracy:
            base_confidence = min(base_confidence, 0.15)
        
        # Preprocess image
        original_img = img.copy()
        if settings_dict.get("preprocessing", True):
            img = ImagePreprocessor.preprocess(img, enable_clahe=True)
        
        # ============ MULTI-MODEL DETECTION ============
        detections = []
        
        # 1. Normal YOLO detection
        multi_scale = bool(settings_dict.get("multiScale", False))
        
        if multi_scale:
            all_boxes, all_scores, all_classes = [], [], []
            scales = [480, 640, 800, 1024]
            
            for scale in scales:
                results = model(img, conf=base_confidence * 0.7, iou=0.45, 
                              imgsz=scale, verbose=False, augment=True)
                result = results[0]
                
                if result.boxes is not None and len(result.boxes) > 0:
                    all_boxes.append(result.boxes.xyxy.cpu().numpy())
                    all_scores.append(result.boxes.conf.cpu().numpy())
                    all_classes.append(result.boxes.cls.cpu().numpy())
            
            if all_boxes:
                boxes = np.vstack(all_boxes)
                scores = np.hstack(all_scores)
                classes = np.hstack(all_classes)
                
                keep = non_max_suppression(boxes, scores, iou_threshold=0.5)
                boxes, scores, classes = boxes[keep], scores[keep], classes[keep]
                
                mask = scores >= base_confidence
                boxes, scores, classes = boxes[mask], scores[mask], classes[mask]
            else:
                boxes, scores, classes = np.array([]), np.array([]), np.array([])
        else:
            results = model(img, conf=base_confidence, iou=0.45, verbose=False)
            result = results[0]
            
            if result.boxes is not None and len(result.boxes) > 0:
                boxes = result.boxes.xyxy.cpu().numpy()
                scores = result.boxes.conf.cpu().numpy()
                classes = result.boxes.cls.cpu().numpy()
            else:
                boxes, scores, classes = np.array([]), np.array([]), np.array([])
        
        # Add YOLO detections
        for box, score, cls in zip(boxes, scores, classes):
            cls_name = model.names[int(cls)]
            detections.append({
                "class_name": cls_name,
                "class_id": int(cls),
                "confidence": float(score),
                "bbox": {
                    "x1": float(box[0]),
                    "y1": float(box[1]),
                    "x2": float(box[2]),
                    "y2": float(box[3])
                },
                "source": "yolo"
            })
        
        # 2. Low-confidence detection for cash (class 0) if none found
        has_cash = any(d["class_name"] == "cash" for d in detections)
        if not has_cash:
            low_conf_results = model(img, conf=0.15, iou=0.45, verbose=False, imgsz=640)
            low_result = low_conf_results[0]
            
            if low_result.boxes is not None:
                lboxes = low_result.boxes.xyxy.cpu().numpy()
                lscores = low_result.boxes.conf.cpu().numpy()
                lclasses = low_result.boxes.cls.cpu().numpy()
                
                for box, score, cls in zip(lboxes, lscores, lclasses):
                    cls_name = model.names[int(cls)]
                    if cls_name == "cash" and float(score) >= 0.15:
                        detections.append({
                            "class_name": cls_name,
                            "class_id": int(cls),
                            "confidence": float(score),
                            "bbox": {
                                "x1": float(box[0]),
                                "y1": float(box[1]),
                                "x2": float(box[2]),
                                "y2": float(box[3])
                            },
                            "source": "yolo_low_conf"
                        })
        
        # 3. Roboflow Currency Detection
        use_currency = settings_dict.get("currencyDetection", True)
        if use_currency and ROBOFLOW_CONFIG.get("enabled", False):
            has_cash_now = any("cash" in d["class_name"].lower() for d in detections)
            if not has_cash_now:
                try:
                    robo_result = roboflow_client.infer(
                        original_img, 
                        ROBOFLOW_CONFIG["currency_model"], 
                        confidence=0.25
                    )
                    for pred in robo_result.get("predictions", []):
                        x, y, w, h = pred["x"], pred["y"], pred["width"], pred["height"]
                        detections.append({
                            "class_name": f"cash ({pred.get('class', 'currency')})",
                            "class_id": 0,
                            "confidence": float(pred["confidence"]),
                            "bbox": {
                                "x1": float(x - w/2),
                                "y1": float(y - h/2),
                                "x2": float(x + w/2),
                                "y2": float(y + h/2)
                            },
                            "source": "roboflow"
                        })
                except Exception as e:
                    logger.debug(f"Roboflow detection skipped: {e}")
        
        # 4. MediaPipe hand detection
        use_hand_detection = settings_dict.get("handDetection", True)
        if use_hand_detection and MEDIAPIPE_AVAILABLE and hand_detector.detector:
            hand_detections = hand_detector.detect(original_img)
            detections.extend(hand_detections)
        
        # 5. Gesture Recognition
        gestures = []
        use_gesture_recognition = settings_dict.get("gestureRecognition", True)
        if use_gesture_recognition and gesture_recognizer.recognizer:
            gestures = gesture_recognizer.recognize(original_img)
            
            for gesture in gestures:
                detections.append({
                    "class_name": f"🖐️ {gesture['behavior']}",
                    "class_id": -2,
                    "confidence": gesture["confidence"],
                    "bbox": gesture["bbox"],
                    "source": "gesture",
                    "gesture_info": {
                        "gesture": gesture["gesture"],
                        "behavior": gesture["behavior"],
                        "risk": gesture["risk_level"],
                        "description": gesture["description"]
                    }
                })
        
        # ============ SMART DEDUPLICATION ============
        detections = fuse_detections(detections)
        
        # ============ DRAW ANNOTATIONS ============
        annotated_image = draw_boxes(img, detections, model.names)
        annotated_base64 = image_to_base64(annotated_image)
        
        processing_time = (time.time() - start_time) * 1000
        
        return JSONResponse({
            "detections": detections,
            "count": len(detections),
            "annotated_image": annotated_base64,
            "processing_time": f"{processing_time:.0f}",
            "model": model_name,
            "device": DEVICE,
            "image_size": list(img.shape[:2]),
            "multi_scale": multi_scale,
            "high_accuracy": high_accuracy,
            "mediapipe_enabled": use_hand_detection and MEDIAPIPE_AVAILABLE,
            "gesture_recognition": use_gesture_recognition and gesture_recognizer.recognizer is not None,
            "currency_api": use_currency and ROBOFLOW_CONFIG.get("enabled", False),
            "gestures": gestures
        })
    
    except Exception as e:
        logger.error(f"Detection error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Detection error: {str(e)}")

@app.post("/api/detect/webcam")
async def detect_webcam(
    image: UploadFile = File(...),
    settings: str = None
):
    """
    Fast detection endpoint optimized for webcam/video streams.
    Enhanced with multi-model fusion and smart deduplication.
    
    Args:
        image: Frame from webcam/video (JPEG)
        settings: JSON string with detection settings
    
    Returns:
        Detection results (no annotated image for speed)
    """
    
    try:
        # Parse settings
        if settings:
            settings_dict = json.loads(settings)
        else:
            settings_dict = {
                "model": "yolov8m",
                "confidence": 0.35,
                "preprocessing": False,
                "fastMode": True,
                "handDetection": True,
                "currencyDetection": True
            }
        
        # Read image
        contents = await image.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image")
        
        start_time = time.time()
        
        # Get model
        model_name = settings_dict.get("model", "yolov8m")
        model = get_model(model_name)
        
        # Base confidence threshold
        base_confidence = float(settings_dict.get("confidence", 0.35))
        
        # ============ MULTI-THRESHOLD DETECTION ============
        # Run detection twice: normal threshold + lower threshold for cash/hand
        detections = []
        
        # 1. Normal detection
        results = model(img, conf=base_confidence, iou=0.45, verbose=False, imgsz=640)
        result = results[0]
        
        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()
            
            for box, score, cls in zip(boxes, scores, classes):
                cls_name = model.names[int(cls)]
                detections.append({
                    "class_name": cls_name,
                    "class_id": int(cls),
                    "confidence": float(score),
                    "bbox": {
                        "x1": float(box[0]),
                        "y1": float(box[1]),
                        "x2": float(box[2]),
                        "y2": float(box[3])
                    },
                    "source": "yolo"
                })
        
        # 2. Low-confidence detection for cash (class 0)
        # Only run if no cash detected yet
        has_cash = any(d["class_name"] == "cash" for d in detections)
        if not has_cash:
            low_conf_results = model(img, conf=0.15, iou=0.45, verbose=False, imgsz=640)
            low_result = low_conf_results[0]
            
            if low_result.boxes is not None:
                boxes = low_result.boxes.xyxy.cpu().numpy()
                scores = low_result.boxes.conf.cpu().numpy()
                classes = low_result.boxes.cls.cpu().numpy()
                
                for box, score, cls in zip(boxes, scores, classes):
                    cls_name = model.names[int(cls)]
                    # Only add cash detections not already found
                    if cls_name == "cash" and float(score) >= 0.15:
                        detections.append({
                            "class_name": cls_name,
                            "class_id": int(cls),
                            "confidence": float(score),
                            "bbox": {
                                "x1": float(box[0]),
                                "y1": float(box[1]),
                                "x2": float(box[2]),
                                "y2": float(box[3])
                            },
                            "source": "yolo_low_conf"
                        })
        
        # 3. Roboflow Currency Detection (if enabled and no cash found)
        use_currency = settings_dict.get("currencyDetection", True)
        if use_currency and ROBOFLOW_CONFIG.get("enabled", False):
            has_cash_now = any(d["class_name"] == "cash" for d in detections)
            if not has_cash_now:
                try:
                    robo_result = roboflow_client.infer(
                        img, 
                        ROBOFLOW_CONFIG["currency_model"], 
                        confidence=0.25
                    )
                    for pred in robo_result.get("predictions", []):
                        # Convert Roboflow format to our format
                        x, y, w, h = pred["x"], pred["y"], pred["width"], pred["height"]
                        detections.append({
                            "class_name": f"cash ({pred.get('class', 'currency')})",
                            "class_id": 0,
                            "confidence": float(pred["confidence"]),
                            "bbox": {
                                "x1": float(x - w/2),
                                "y1": float(y - h/2),
                                "x2": float(x + w/2),
                                "y2": float(y + h/2)
                            },
                            "source": "roboflow"
                        })
                except Exception as e:
                    logger.debug(f"Roboflow detection skipped: {e}")
        
        # 4. MediaPipe hand detection
        use_hand_detection = settings_dict.get("handDetection", True)
        if use_hand_detection and MEDIAPIPE_AVAILABLE and hand_detector.detector:
            hand_detections = hand_detector.detect(img)
            detections.extend(hand_detections)
        
        # 5. Gesture Recognition
        gestures = []
        use_gesture_recognition = settings_dict.get("gestureRecognition", True)
        if use_gesture_recognition and gesture_recognizer.recognizer:
            gestures = gesture_recognizer.recognize(img)
            
            # Add gesture info to detections for visualization
            for gesture in gestures:
                # Create detection entry for gesture visualization
                risk_colors = {"high": "red", "medium": "orange", "low": "green"}
                detections.append({
                    "class_name": f"🖐️ {gesture['behavior']}",
                    "class_id": -2,  # Special ID for gestures
                    "confidence": gesture["confidence"],
                    "bbox": gesture["bbox"],
                    "source": "gesture",
                    "gesture_info": {
                        "gesture": gesture["gesture"],
                        "behavior": gesture["behavior"],
                        "risk": gesture["risk_level"],
                        "description": gesture["description"]
                    }
                })
        
        # ============ SMART DEDUPLICATION ============
        # Remove duplicate/overlapping detections
        detections = fuse_detections(detections)
        
        processing_time = (time.time() - start_time) * 1000
        
        return JSONResponse({
            "detections": detections,
            "count": len(detections),
            "processing_time": f"{processing_time:.0f}",
            "model": model_name,
            "mediapipe_enabled": use_hand_detection and MEDIAPIPE_AVAILABLE,
            "currency_api": use_currency and ROBOFLOW_CONFIG.get("enabled", False),
            "gestures": gestures,
            "gesture_recognition": use_gesture_recognition and gesture_recognizer.recognizer is not None
        })
    
    except Exception as e:
        logger.error(f"Webcam detection error: {str(e)}")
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
            "mAP50": 0.897,
            "mediapipe_available": MEDIAPIPE_AVAILABLE,
            "gesture_recognition": gesture_recognizer.recognizer is not None,
            "gesture_model": "MediaPipe" if gesture_recognizer.recognizer != "fallback" else "Rule-based",
            "version": "3.1"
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
