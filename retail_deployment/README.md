
# Retail Loss Prevention AI Model

## Model Information
- **mAP50 Score**: 0.832
- **Training Date**: 20260206_060835
- **Input Size**: 640x640 pixels
- **Classes**: 10 retail-related objects

## Quick Start
```python
from ultralytics import YOLO

# Load model
model = YOLO('best.pt')  # PyTorch format
# OR
# model = YOLO('best.onnx')  # ONNX format (faster inference)

# Run inference
results = model.predict('retail_scene.jpg', conf=0.5)
```
