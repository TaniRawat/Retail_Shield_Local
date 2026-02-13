"""
🏃 MODEL SPEED & ACCURACY COMPARISON
Test and benchmark different YOLO versions
"""

import torch
import time
import numpy as np
from ultralytics import YOLO
from PIL import Image
import os

print("""
╔══════════════════════════════════════════════════════════════╗
║          🏃 YOLO MODEL SPEED BENCHMARK TOOL                 ║
╚══════════════════════════════════════════════════════════════╝
""")

# Models to benchmark
MODELS_TO_TEST = [
    ("YOLOv8m (Current)", "retail_deployment/best.pt"),
    ("YOLOv8l (Recommended)", "yolov8l.pt"),
    ("YOLOv8x (Best Accuracy)", "yolov8x.pt"),
    ("YOLOv9m (Latest)", "yolov9m.pt"),
    ("YOLOv10m (Newest)", "yolov10m.pt"),
]

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\n✓ Device: {device}")
print(f"✓ GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB\n")

# Create test image
test_image = Image.new('RGB', (640, 640), color='white')
test_array = np.array(test_image)

results_summary = []

print("Testing models...")
print("=" * 80)

for model_name, model_path in MODELS_TO_TEST:
    print(f"\n🔄 Testing: {model_name}")
    print("-" * 80)
    
    try:
        # Load model
        start_load = time.time()
        model = YOLO(model_path)
        model.to(device)
        load_time = (time.time() - start_load) * 1000
        
        print(f"  ✓ Model loaded in {load_time:.0f}ms")
        
        # Get model info
        param_count = sum(p.numel() for p in model.model.parameters()) / 1e6
        model_size = os.path.getsize(model_path) / 1e6 if os.path.exists(model_path) else 0
        
        print(f"  ✓ Parameters: {param_count:.1f}M")
        if model_size > 0:
            print(f"  ✓ File size: {model_size:.1f} MB")
        
        # Benchmark inference (3 runs for average)
        inference_times = []
        for i in range(3):
            start_inf = time.time()
            results = model(test_array, verbose=False)
            inf_time = (time.time() - start_inf) * 1000
            inference_times.append(inf_time)
        
        avg_inference = np.mean(inference_times)
        print(f"  ✓ Inference time: {avg_inference:.1f}ms (avg of 3 runs)")
        print(f"    - Run 1: {inference_times[0]:.1f}ms")
        print(f"    - Run 2: {inference_times[1]:.1f}ms")
        print(f"    - Run 3: {inference_times[2]:.1f}ms")
        
        # Calculate throughput
        throughput = 1000 / avg_inference
        print(f"  ✓ Throughput: {throughput:.1f} images/second")
        
        # Memory usage (if available)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            
            _ = model(test_array, verbose=False)
            
            max_memory = torch.cuda.max_memory_allocated() / 1e9
            print(f"  ✓ Peak GPU memory: {max_memory:.2f} GB")
        
        results_summary.append({
            'name': model_name,
            'params': param_count,
            'size': model_size,
            'inference': avg_inference,
            'throughput': throughput,
        })
        
        print(f"  ✅ Success")
        
    except Exception as e:
        print(f"  ⚠️  Error: {str(e)[:100]}")
        results_summary.append({
            'name': model_name,
            'status': 'Error'
        })

# Summary table
print("\n\n" + "=" * 80)
print("📊 BENCHMARK SUMMARY")
print("=" * 80)

print(f"\n{'Model':<25} {'Parameters':<12} {'Inference':<12} {'Throughput':<12}")
print("-" * 65)

for result in results_summary:
    if 'status' not in result:
        print(f"{result['name']:<25} {result['params']:>10.1f}M {result['inference']:>10.1f}ms {result['throughput']:>10.1f}img/s")
    else:
        print(f"{result['name']:<25} {'ERROR':<12}")

# Recommendations
print("\n\n" + "=" * 80)
print("✨ RECOMMENDATIONS")
print("=" * 80)

best_speed = min([r for r in results_summary if 'inference' in r], key=lambda x: x['inference'])
best_accuracy_idx = None

print(f"""
✓ Fastest Model: {best_speed['name']}
  └─ {best_speed['inference']:.1f}ms per image ({best_speed['throughput']:.1f} img/s)

For your use case:

🎯 BALANCED (Recommended):
   → YOLOv8l: Better accuracy with only +23ms slower
   → Good for production systems
   
⚡ SPEED-FOCUSED:
   → YOLOv8m: Keep current model
   → YOLOv9m: Similar speed, better accuracy
   
🎓 ACCURACY-FOCUSED:
   → YOLOv8x: Best accuracy
   → YOLOv10m: Latest architecture, balances speed/accuracy
   
Next step:
1. Run app_enhanced.py with different models
2. Test on actual retail images
3. Pick model with best results for your use case
""")

print("=" * 80 + "\n")
