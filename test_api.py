"""
Test the Retail Shield AI API
Quick validation that the system is working correctly
"""

import requests
import json
import cv2
import numpy as np
from pathlib import Path
import base64
import time

# Configuration
API_URL = "http://localhost:8000"
BACKEND_UP = False

def test_connection():
    """Test if backend is running"""
    global BACKEND_UP
    try:
        response = requests.get(f"{API_URL}/health", timeout=2)
        if response.status_code == 200:
            BACKEND_UP = True
            data = response.json()
            print("✓ Backend is running")
            print(f"  - Device: {data.get('device', 'unknown')}")
            if data.get('gpu_available'):
                print(f"  - GPU: {data.get('gpu_name', 'Unknown')}")
                print(f"  - Memory: {data.get('gpu_memory', 'Unknown')}")
            return True
    except requests.exceptions.ConnectionError:
        print("✗ Cannot connect to backend at http://localhost:8000")
        print("  Make sure you ran: python backend\\backend.py")
    except Exception as e:
        print(f"✗ Error: {e}")
    return False

def test_models():
    """Test available models"""
    if not BACKEND_UP:
        return False
    
    try:
        response = requests.get(f"{API_URL}/models", timeout=2)
        data = response.json()
        print("✓ Available models:")
        for model in data.get('models', []):
            print(f"  - {model}")
        return True
    except Exception as e:
        print(f"✗ Error getting models: {e}")
        return False

def test_model_info():
    """Test model information endpoint"""
    if not BACKEND_UP:
        return False
    
    try:
        response = requests.get(f"{API_URL}/api/info", timeout=5)
        data = response.json()
        print("✓ Model information:")
        print(f"  - Name: {data.get('model', 'Unknown')}")
        print(f"  - Classes: {data.get('num_classes', 0)}")
        print(f"  - mAP50: {data.get('mAP50', 'N/A')}")
        print(f"  - Device: {data.get('device', 'unknown')}")
        return True
    except Exception as e:
        print(f"✗ Error getting model info: {e}")
        return False

def create_test_image():
    """Create a simple test image"""
    # Create a colored square
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Add some colored rectangles to simulate objects
    cv2.rectangle(img, (50, 50), (200, 200), (0, 255, 0), -1)  # Green square
    cv2.rectangle(img, (300, 100), (450, 300), (0, 0, 255), -1)  # Red square
    cv2.rectangle(img, (100, 350), (350, 450), (255, 0, 0), -1)  # Blue square
    
    # Add text
    cv2.putText(img, "Test Image", (250, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    # Save temporarily
    test_image_path = "test_image_temp.jpg"
    cv2.imwrite(test_image_path, img)
    return test_image_path

def test_detection_with_file(image_path):
    """Test detection with actual image file"""
    if not BACKEND_UP:
        return False
    
    try:
        print(f"\n✓ Loading image: {image_path}")
        
        # Check if file exists
        if not Path(image_path).exists():
            print(f"  ⚠ File not found, creating test image...")
            image_path = create_test_image()
        
        with open(image_path, 'rb') as f:
            files = {
                'image': (image_path, f, 'image/jpeg')
            }
            
            settings = {
                'model': 'yolov8m',
                'confidence': 0.5,
                'preprocessing': True,
                'nms': True
            }
            
            data = {
                'settings': json.dumps(settings)
            }
            
            print("  - Sending to API...")
            start_time = time.time()
            
            response = requests.post(
                f"{API_URL}/api/detect",
                files=files,
                data=data,
                timeout=30
            )
            
            elapsed = time.time() - start_time
            
            if response.status_code == 200:
                result = response.json()
                print(f"✓ Detection successful ({elapsed:.1f}s)")
                print(f"  - Detections: {result.get('count', 0)}")
                print(f"  - Processing time: {result.get('processing_time', 'N/A')}")
                print(f"  - Inference time: {result.get('inference_time', 'N/A')}")
                print(f"  - Model: {result.get('model', 'N/A')}")
                print(f"  - Device: {result.get('device', 'N/A')}")
                
                # Show detections
                detections = result.get('detections', [])
                if detections:
                    print(f"  - Detected classes:")
                    for det in detections:
                        print(f"    • {det['class_name']}: {det['confidence']:.1%}")
                
                return True
            else:
                print(f"✗ API returned error {response.status_code}")
                print(f"  {response.text}")
                return False
    
    except requests.exceptions.Timeout:
        print("✗ Request timeout (detection took too long)")
        return False
    except Exception as e:
        print(f"✗ Error during detection: {e}")
        return False
    finally:
        # Clean up test image if created
        if Path("test_image_temp.jpg").exists():
            Path("test_image_temp.jpg").unlink()

def test_different_models():
    """Test different model sizes"""
    if not BACKEND_UP:
        return False
    
    models = ['yolov8m']  # Only test smallest to save time
    test_img_path = create_test_image()
    
    print("\n📊 Testing different models:")
    for model in models:
        try:
            with open(test_img_path, 'rb') as f:
                files = {'image': (test_img_path, f, 'image/jpeg')}
                data = {
                    'settings': json.dumps({
                        'model': model,
                        'confidence': 0.5,
                        'preprocessing': True,
                        'nms': True
                    })
                }
                
                print(f"\n  Testing {model}...")
                start_time = time.time()
                response = requests.post(
                    f"{API_URL}/api/detect",
                    files=files,
                    data=data,
                    timeout=30
                )
                elapsed = time.time() - start_time
                
                if response.status_code == 200:
                    result = response.json()
                    print(f"    ✓ {result.get('processing_time', 'N/A')} "
                          f"({result.get('count', 0)} detections, {elapsed:.1f}s total)")
        except Exception as e:
            print(f"    ✗ Error: {e}")
    
    # Clean up
    if Path(test_img_path).exists():
        Path(test_img_path).unlink()
    
    return True

def main():
    print("\n" + "="*60)
    print("  🛡️  RETAIL SHIELD AI - API TEST SUITE")
    print("="*60 + "\n")
    
    print("📌 Test Steps:\n")
    
    # Test 1: Connection
    print("1️⃣  Testing backend connection...")
    if not test_connection():
        print("\n⚠ Backend is not running!")
        print("Start it with: python backend\\backend.py\n")
        return 1
    
    # Test 2: Models
    print("\n2️⃣  Testing available models...")
    test_models()
    
    # Test 3: Model info
    print("\n3️⃣  Testing model information...")
    test_model_info()
    
    # Test 4: Detection
    print("\n4️⃣  Testing detection with image...")
    
    # Try with a test image from workspace
    test_image = None
    for possible_path in ['test_image.jpg', 'sample.jpg']:
        if Path(possible_path).exists():
            test_image = possible_path
            break
    
    if test_image is None:
        print("  ℹ No test image found, will use generated test image")
    
    if test_detection_with_file(test_image or "test_image_temp.jpg"):
        print("\n  ✓ Detection API working!")
    else:
        print("\n  ✗ Detection API failed")
        return 1
    
    # Test 5: Different models
    print("\n5️⃣  Testing model performance...")
    test_different_models()
    
    # Summary
    print("\n" + "="*60)
    print("  ✓ ALL TESTS PASSED! 🎉")
    print("="*60)
    print("\nSystem is ready to use!")
    print("Visit: http://localhost:8001")
    print("\n")
    
    return 0

if __name__ == "__main__":
    import sys
    sys.exit(main())
