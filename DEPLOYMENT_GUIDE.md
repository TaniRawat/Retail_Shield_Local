# 🛡️ Retail Shield AI - Deployment Guide

Complete guide for running the Retail Shield AI system locally with GPU acceleration.

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Frontend (React-style)                    │
│                    HTML/CSS/JavaScript @ :8001                   │
│  - Image upload (drag & drop)                                    │
│  - Model selection & configuration                               │
│  - Real-time detection results                                   │
│  - Risk scoring & alerts                                         │
└────────────────────┬────────────────────────────────────────────┘
                     │
    HTTP POST: /api/detect (JSON + Image)
                     │
                     ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Backend (FastAPI)                           │
│                   Python Server @ :8000                          │
│  - YOLOv8 inference engine                                       │
│  - GPU acceleration (CUDA)                                       │
│  - Image preprocessing (CLAHE)                                   │
│  - Bounding box drawing                                          │
│  - JSON response with detections                                 │
└─────────────────────────────────────────────────────────────────┘
                     │
                     ▼
        GPU Model Inference (RTX 4050)
     - Load YOLO model from retail_deployment/
     - Process image
     - Return detections + annotated image (base64)
```

## Prerequisites

- **OS**: Windows 10+ or Linux
- **Python**: 3.8 - 3.12
- **GPU**: NVIDIA GPU with CUDA support (RTX 4050 used for development)
- **VRAM**: Minimum 2GB, 6GB+ recommended
- **Storage**: 1GB free disk space

## Installation

### 1. Clone/Setup Project

```bash
cd c:\TanishqR\Wrk\Projects\Retail_Shield_Local
```

### 2. Create Virtual Environment

```bash
# Create environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate.bat

# Activate (Linux/Mac)
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

This installs:
- **PyTorch**: 2.7.1 with CUDA 11.8
- **Ultralytics**: YOLO framework
- **FastAPI**: Backend API framework
- **Uvicorn**: ASGI web server
- **OpenCV**: Image processing
- **Gradio**: Alternative testing interface

### 4. Verify GPU Setup

```bash
python -c "import torch; print(f'GPU: {torch.cuda.is_available()}'); print(f'Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"}')"
```

Expected output for RTX 4050:
```
GPU: True
Device: NVIDIA GeForce RTX 4050
```

## Running the System

### Option 1: Quick Start (One Command)

```bash
# Terminal 1 - Start Backend
start_backend.bat

# Terminal 2 - Start Frontend
start_frontend.bat

# Open browser
http://localhost:8001
```

### Option 2: Manual Startup

**Terminal 1 - Start Backend Server:**
```bash
# Activate venv
venv\Scripts\activate.bat

# Start FastAPI server
python backend\backend.py

# Server starts at: http://localhost:8000
# API Docs: http://localhost:8000/docs
```

Wait for output:
```
✓ Model loaded successfully
INFO:     Application startup complete [17:45:23]
INFO:     Uvicorn running on http://0.0.0.0:8000
```

**Terminal 2 - Start Frontend Server:**
```bash
# Start web server
start_frontend.bat

# Frontend at: http://localhost:8001
```

**Terminal 3 (Optional) - Gradio Testing Interface:**
```bash
venv\Scripts\activate.bat
python app_enhanced.py

# Gradio app at: http://localhost:7860
```

### Option 3: Using Gradio Only (For Testing)

```bash
python app_enhanced.py
```

- Gradio interface: http://localhost:7860
- No separate frontend/backend needed
- Good for quick testing, not for production

## API Documentation

### Backend Endpoints

**Health Check**
```
GET http://localhost:8000/health

Response:
{
  "status": "ok",
  "gpu_available": true,
  "device": "cuda",
  "gpu_name": "NVIDIA GeForce RTX 4050",
  "gpu_memory": "6.1 GB"
}
```

**List Available Models**
```
GET http://localhost:8000/models

Response:
{
  "models": ["yolov8m", "yolov8l", "yolov8x", "yolov10m", "yolov9m"],
  "default": "yolov8m"
}
```

**Run Detection**
```
POST http://localhost:8000/api/detect

Form Data:
- image: <file> (JPEG/PNG image)
- settings: {
    "model": "yolov8m",
    "confidence": 0.5,
    "preprocessing": true,
    "nms": true
  }

Response:
{
  "detections": [
    {
      "class_name": "cash",
      "class_id": 0,
      "confidence": 0.92,
      "bbox": {
        "x1": 100, "y1": 150,
        "x2": 300, "y2": 400
      }
    }
  ],
  "count": 3,
  "annotated_image": "data:image/jpeg;base64,...",
  "processing_time": "245ms",
  "inference_time": "87ms",
  "model": "yolov8m",
  "device": "cuda"
}
```

**Model Information**
```
GET http://localhost:8000/api/info

Response:
{
  "model": "YOLOv8m",
  "classes": {
    0: "cash",
    1: "hand",
    2: "product",
    ...
  },
  "num_classes": 10,
  "device": "cuda",
  "mAP50": 0.832
}
```

Interactive API docs: http://localhost:8000/docs

## Frontend Features

### Image Upload
- Drag & drop image
- Click to browse files
- Supports JPEG, PNG, WebP

### Detection Settings
- **Model Selection**: YOLOv8m, YOLOv8l, YOLOv8x, YOLOv10m, YOLOv9m
- **Confidence Threshold**: 0.1 - 0.95
- **Preprocessing**: Enable CLAHE contrast enhancement
- **NMS**: Non-maximum suppression for cleaner output

### Results Display
- **Annotated Image**: Bounding boxes with class labels and confidence
- **Detection List**: All detected objects with confidence scores
- **Risk Gauge**: Visual indicator of loss prevention risk (0-100%)
- **Alerts**: High-risk scenarios flagged
- **Class Distribution**: Bar chart of detected classes

### Risk Scoring Logic

High-Risk Scenarios (⚠️ Alert):
- Cash detected + Hand detected without Payment/Scan detected
- Product in bag without scan event

Medium-Risk Scenarios (⚠️ Warning):
- Multiple customers detected
- Unusual object combinations

Low-Risk / Normal:
- Standard checkout flow: Product → Scan → Payment

## Performance Metrics

### YOLOv8m (Default - Balanced)
- Model Size: 52 MB
- Parameters: 25.9M
- Inference Time: ~80-120ms on RTX 4050
- Throughput: 8-12 images/second
- VRAM: ~1.8GB

### YOLOv8l (Recommended - Better Accuracy)
- Model Size: 84 MB
- Parameters: 43.7M
- Inference Time: ~100-150ms on RTX 4050
- Throughput: 6-10 images/second
- VRAM: ~3.2GB

### YOLOv8x (Best Accuracy)
- Model Size: 131 MB
- Parameters: 68.2M
- Inference Time: ~120-180ms on RTX 4050
- Throughput: 5-8 images/second
- VRAM: ~4.5GB

## Troubleshooting

### "CUDA not available"
```bash
# Check PyTorch installation
python -c "import torch; print(torch.cuda.is_available())"

# Solution: Reinstall with CUDA support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### "Model not found"
```bash
# Check model file exists
dir retail_deployment\

# If missing, download from Roboflow/Ultralytics
yolo download model=yolov8m
```

### "Port already in use" (Port 8000/8001)
```bash
# Kill process using port 8000
netstat -ano | findstr :8000
taskkill /PID <PID> /F

# Or use different port in backend\backend.py
# Change: port=8000 to port=8888
```

### "Out of memory" errors
```bash
# Solution 1: Use smaller model
# Change in frontend or directly in script:
model = "yolov8m"  # Instead of yolov8x

# Solution 2: Reduce image size preprocessor
# In backend.py, modify run_detection:
image = cv2.resize(image, (640, 480))  # Reduce resolution

# Solution 3: Clear GPU cache between runs
python -c "import torch; torch.cuda.empty_cache()"
```

### "Connection refused" (8000/8001)
```bash
# Make sure backend is running:
python backend\backend.py

# Make sure frontend server is running:
start_frontend.bat

# Check ports in use:
netstat -ano | findstr :8000
netstat -ano | findstr :8001
```

## Development Workflow

### Quick Testing
```bash
python app_enhanced.py
```
- FastAPI backend not needed
- Gradio interface at http://localhost:7860
- Good for development, not production

### Full Stack Testing
```bash
# Terminal 1
python backend\backend.py

# Terminal 2
start_frontend.bat

# Open http://localhost:8001
```

### API Testing with cURL
```bash
# Send test image to API
curl -X POST "http://localhost:8000/api/detect" ^
  -F "image=@test_image.jpg" ^
  -F "settings={\"model\":\"yolov8m\",\"confidence\":0.5}"
```

### Python API Testing
```python
import requests
import json

with open('test_image.jpg', 'rb') as f:
    files = {'image': f}
    data = {
        'settings': json.dumps({
            'model': 'yolov8m',
            'confidence': 0.5,
            'preprocessing': True,
            'nms': True
        })
    }
    response = requests.post(
        'http://localhost:8000/api/detect',
        files=files,
        data=data
    )
    print(response.json())
```

## Next Steps

### 1. Model Fine-Tuning (2-3 Hours)
```bash
python fine_tune_scan_class.py
```
- Targets scan class improvement (0.533 → 0.70+ mAP50)
- Expected overall improvement: 0.832 → 0.87-0.88 mAP50

### 2. Production Deployment
- Docker containerization
- Cloud deployment (AWS/GCP/Azure)
- HTTPS/SSL configuration
- API authentication & rate limiting

### 3. Monitoring & Analytics
- Detection logging
- False positive tracking
- Performance monitoring
- Alerting system

## File Structure

```
Retail_Shield_Local/
├── backend/
│   └── backend.py           # FastAPI server
├── frontend/
│   ├── index.html          # Web interface
│   ├── styles.css          # Styling
│   └── script.js           # Frontend logic
├── retail_deployment/
│   ├── best.pt             # YOLOv8m model
│   ├── best.onnx           # ONNX export
│   └── model_config.json   # Model metadata
├── app.py                  # Original Gradio app
├── app_enhanced.py         # Enhanced Gradio
├── requirements.txt        # Python dependencies
├── start_backend.bat       # Backend launcher
├── start_frontend.bat      # Frontend launcher
└── DEPLOYMENT_GUIDE.md     # This file
```

## System Requirements Summary

| Component | Minimum | Recommended |
|-----------|---------|------------|
| RAM | 8 GB | 16 GB |
| VRAM (GPU) | 2 GB | 6+ GB |
| Storage | 1 GB | 5 GB |
| Python | 3.8 | 3.10 - 3.12 |
| CUDA | 11.8 | 11.8+ |
| PyTorch | 2.0+ | 2.7.1+ |

## Support & Documentation

- **YOLOv8 Docs**: https://docs.ultralytics.com/
- **FastAPI Docs**: https://fastapi.tiangolo.com/
- **PyTorch Docs**: https://pytorch.org/docs/

---

**Last Updated**: 2025  
**System**: Retail Shield AI v1.0  
**GPU**: NVIDIA RTX 4050 (tested)
