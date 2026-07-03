import cv2
import numpy as np
import torch
from PIL import Image

def test_imports():
    print(f"✅ OpenCV version: {cv2.__version__}")
    print(f"✅ NumPy version: {np.__version__}")
    print(f"✅ PyTorch version: {torch.__version__}")
    print(f"✅ Pillow version: {Image.__version__}")
    print("\n🎉 All imports successful! Environment is ready.")

if __name__ == "__main__":
    test_imports()