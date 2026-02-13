# 🚀 QUICK START - Retail Shield AI

Get the system running in 5 minutes!

## Step 1: Verify Setup (2 minutes)

```bash
# Make sure you're in the project directory
cd c:\TanishqR\Wrk\Projects\Retail_Shield_Local

# Activate virtual environment (Windows)
venv\Scripts\activate.bat

# Run verification script
python verify_system.py
```

**Expected output:**
```
✓ ALL CHECKS PASSED! 🎉

You can now run:
  1. Backend: python backend\backend.py
  2. Frontend: start_frontend.bat
  3. Or use: start_backend.bat & start_frontend.bat
```

---

## Step 2: Start Backend (1 minute)

**Option A: Using batch file**
```bash
start_backend.bat
```

**Option B: Manual**
```bash
venv\Scripts\activate.bat
python backend\backend.py
```

**Expected output:**
```
✓ Device: cuda
✓ Port: 8000
✓ Model loaded successfully
INFO:     Uvicorn running on http://0.0.0.0:8000
```

⏸️ **Keep this terminal running!**

---

## Step 3: Start Frontend (1 minute)

**Open a NEW terminal and run:**

```bash
start_frontend.bat
```

**Expected output:**
```
✓ Starting local web server for frontend...
Frontend URL: http://localhost:8001
API URL (backend): http://localhost:8000
```

⏸️ **Keep this terminal running!**

---

## Step 4: Open Browser (1 minute)

Visit: **http://localhost:8001**

You should see:
- ✓ Image upload area (drag & drop)
- ✓ Model selector dropdown
- ✓ Confidence slider
- ✓ Detection results area
- ✓ Risk gauge

---

## Testing Your Setup

### Test 1: Quick Detection

1. **Open**: http://localhost:8001
2. **Upload** any retail image with products, hands, or cash
3. **Click** "Detect"
4. **Expected**: Boxes drawn around detected objects

### Test 2: API Health Check

```bash
# Test if backend is responding
curl http://localhost:8000/health
```

Expected response:
```json
{
  "status": "ok",
  "gpu_available": true,
  "device": "cuda",
  "gpu_name": "NVIDIA GeForce RTX 4050",
  "gpu_memory": "6.1 GB"
}
```

### Test 3: Model Information

```bash
# Get model details and available classes
curl http://localhost:8000/api/info
```

---

## Troubleshooting Quick Fixes

### ❌ "Port 8000 already in use"
```bash
# Kill the process using port 8000
netstat -ano | findstr :8000
taskkill /PID <PID> /F
```

### ❌ "CUDA not available"
```bash
# Test GPU setup
python -c "import torch; print(torch.cuda.is_available())"

# Should print: True
```

### ❌ "Model file not found"
```bash
# Check if model exists
dir retail_deployment\best.pt

# If missing, use smaller model:
# In backend.py, change best.pt to yolov8m.pt
```

### ❌ "Import Error - FastAPI/Uvicorn not found"
```bash
# Reinstall dependencies
pip install -r requirements.txt --upgrade
```

---

## What's Running?

| Component | URL | Purpose |
|-----------|-----|---------|
| **Frontend** | http://localhost:8001 | Web interface for detection |
| **Backend API** | http://localhost:8000 | YOLOv8 inference server |
| **API Docs** | http://localhost:8000/docs | Interactive API documentation |
| **Gradio (Optional)** | http://localhost:7860 | Alternative test interface |

---

## Performance Expectations

### RTX 4050 (Test Hardware)
- **Processing Time**: 80-150ms per image
- **Throughput**: 6-12 images/second
- **GPU Memory**: ~2GB used (out of 6.4GB)

### Expected Accuracy
- **Model**: YOLOv8m
- **Overall mAP50**: 83.2%
- **Classes Detected**: 10 (cash, hand, product, scan, etc.)

---

## Next Steps

### 1. Improve Accuracy (Optional)
```bash
# Use better model (more accurate but slower)
# In frontend: Select "yolov8l" or "yolov8x" from dropdown
```

### 2. Fine-Tune Model (Advanced)
See `FINETUNING_ANALYSIS.md` for details

### 3. Deploy to Production
See `DEPLOYMENT_GUIDE.md` for Docker, cloud setup, etc.

---

## Video Testing

You can also test with video files:

```python
# Add this to JavaScript or create Python script
# to process video frame by frame and send to API
```

---

## System Architecture Diagram

```
┌─────────────────────────────┐
│   Browser @ localhost:8001  │
│   (Frontend - HTML/CSS/JS)  │
└──────────────┬──────────────┘
               │
               │ POST /api/detect
               │ (Image + Settings)
               ▼
┌─────────────────────────────┐
│ FastAPI @ localhost:8000    │
│ (Backend - YOLOv8 Inference)│
└──────────────┬──────────────┘
               │
               │ GPU Inference
               │ (CUDA 11.8)
               ▼
┌─────────────────────────────┐
│   RTX 4050 GPU              │
│   (Inference Engine)        │
└─────────────────────────────┘
```

---

## Common Issues & Solutions

| Issue | Solution |
|-------|----------|
| Slow detection | Use YOLOv8m (faster) instead of YOLOv8x |
| Missing detections | Lower confidence threshold to 0.3-0.4 |
| False positives | Increase confidence threshold to 0.7+ |
| GPU memory error | Switch to CPU (slower) or restart system |
| Blank results | Check if model file exists in retail_deployment/ |

---

## Need Help?

1. **Check DEPLOYMENT_GUIDE.md** - Full documentation
2. **Run verify_system.py** - Diagnose issues
3. **Check logs** - Terminal output shows detailed errors
4. **API Docs** - http://localhost:8000/docs (interactive)

---

## Success! 🎉

You now have a fully functional Retail Shield AI system running locally with:
- ✓ GPU acceleration (RTX 4050)
- ✓ Professional web frontend
- ✓ FastAPI backend
- ✓ Real-time object detection
- ✓ Loss prevention risk scoring

**Next**: Upload retail images and see the system detect cash, hands, products, and calculate risk scores!

---

**Ready?** Go to http://localhost:8001 and start detecting! 🚀
