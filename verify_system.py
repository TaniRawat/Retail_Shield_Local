"""
Retail Shield AI - System Verification Script
Checks all components before running the application
"""

import sys
import subprocess
from pathlib import Path

def check_python():
    """Check Python version"""
    print("✓ Python version: {}.{}.{}".format(
        sys.version_info.major,
        sys.version_info.minor,
        sys.version_info.micro
    ))
    if sys.version_info < (3, 8):
        print("✗ Python 3.8+ required!")
        return False
    return True

def check_import(package, name=None):
    """Check if package is installed"""
    try:
        __import__(package)
        print(f"✓ {name or package} installed")
        return True
    except ImportError:
        print(f"✗ {name or package} NOT installed")
        return False

def check_torch():
    """Check PyTorch and CUDA"""
    try:
        import torch
        print(f"✓ PyTorch {torch.__version__}")
        
        if torch.cuda.is_available():
            print(f"✓ CUDA available: {torch.cuda.get_device_name(0)}")
            print(f"✓ GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
            return True
        else:
            print("⚠ GPU not available (CPU mode)")
            return True  # Not fatal
    except Exception as e:
        print(f"✗ PyTorch error: {e}")
        return False

def check_models():
    """Check if model files exist"""
    model_path = Path("retail_deployment/best.pt")
    if model_path.exists():
        size_mb = model_path.stat().st_size / 1e6
        print(f"✓ Model file found: best.pt ({size_mb:.1f} MB)")
        return True
    else:
        print("✗ Model file NOT found: retail_deployment/best.pt")
        return False

def check_files():
    """Check required files"""
    files_ok = True
    
    required_files = [
        "backend/backend.py",
        "frontend/index.html",
        "frontend/styles.css",
        "frontend/script.js",
        "app_enhanced.py",
        "requirements.txt"
    ]
    
    for file_path in required_files:
        if Path(file_path).exists():
            print(f"✓ {file_path}")
        else:
            print(f"✗ {file_path} NOT found")
            files_ok = False
    
    return files_ok

def check_port(port):
    """Check if port is available"""
    import socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    result = sock.connect_ex(('127.0.0.1', port))
    sock.close()
    
    if result != 0:
        print(f"✓ Port {port} available")
        return True
    else:
        print(f"⚠ Port {port} already in use")
        return False

def main():
    print("\n" + "="*60)
    print("  🛡️  RETAIL SHIELD AI - SYSTEM VERIFICATION")
    print("="*60 + "\n")
    
    checks = [
        ("Python Version", check_python),
        ("PyTorch & CUDA", check_torch),
        ("FastAPI", lambda: check_import("fastapi", "FastAPI")),
        ("Uvicorn", lambda: check_import("uvicorn", "Uvicorn")),
        ("OpenCV", lambda: check_import("cv2", "OpenCV")),
        ("Ultralytics", lambda: check_import("ultralytics", "Ultralytics")),
        ("Gradio", lambda: check_import("gradio", "Gradio")),
        ("NumPy", lambda: check_import("numpy", "NumPy")),
        ("PIL", lambda: check_import("PIL", "Pillow")),
        ("Model File", check_models),
        ("Project Files", check_files),
        ("Port 8000 Available", lambda: check_port(8000)),
        ("Port 8001 Available", lambda: check_port(8001)),
    ]
    
    results = []
    for check_name, check_func in checks:
        print(f"\n{check_name}:")
        try:
            result = check_func()
            results.append((check_name, result))
        except Exception as e:
            print(f"✗ Error: {e}")
            results.append((check_name, False))
    
    # Summary
    print("\n" + "="*60)
    print("  VERIFICATION SUMMARY")
    print("="*60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    print(f"\nPassed: {passed}/{total}")
    
    if passed == total:
        print("\n✓ ALL CHECKS PASSED! 🎉")
        print("\nYou can now run:")
        print("  1. Backend: python backend\\backend.py")
        print("  2. Frontend: start_frontend.bat")
        print("  3. Or use: start_backend.bat & start_frontend.bat")
        return 0
    else:
        print(f"\n✗ {total - passed} check(s) failed")
        print("\nFailed checks:")
        for check_name, result in results:
            if not result:
                print(f"  - {check_name}")
        return 1

if __name__ == "__main__":
    sys.exit(main())
