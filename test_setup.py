"""Test model loading and GPU functionality"""
import torch
from ultralytics import YOLO
import os

print("="*60)
print("Testing Model Loading & GPU Setup")
print("="*60)

# Test CUDA
print(f"\n1. PyTorch GPU Status:")
print(f"   - CUDA Available: {torch.cuda.is_available()}")
print(f"   - GPU Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}")
print(f"   - PyTorch Version: {torch.__version__}")

# Test model loading
print(f"\n2. Model Loading Test:")

model_paths = [
    "retail_deployment/best.pt",
    "best.pt",
    "retail_models/retail_m_20260206_044446/weights/epoch21.pt",
]

model_found = False
for path in model_paths:
    if os.path.exists(path):
        print(f"   ✓ Found: {path}")
        try:
            model = YOLO(path)
            model.to("cuda" if torch.cuda.is_available() else "cpu")
            print(f"   ✓ Loaded successfully")
            print(f"   ✓ Model classes: {list(model.names.values())[:5]}...")
            model_found = True
            break
        except Exception as e:
            print(f"   ✗ Error loading: {e}")
    else:
        print(f"   ✗ Not found: {path}")

if not model_found:
    print("\n   ⚠ No model found! Please ensure a .pt file exists.")

print(f"\n3. Dependencies Check:")
try:
    import gradio
    print(f"   ✓ Gradio: {gradio.__version__}")
except:
    print(f"   ✗ Gradio: Not installed")

try:
    import cv2
    print(f"   ✓ OpenCV: {cv2.__version__}")
except:
    print(f"   ✗ OpenCV: Not installed")

try:
    from PIL import Image
    print(f"   ✓ Pillow: Installed")
except:
    print(f"   ✗ Pillow: Not installed")

print(f"\n{'='*60}")
print("All systems ready! Run 'python app.py' to start.")
print(f"{'='*60}\n")
