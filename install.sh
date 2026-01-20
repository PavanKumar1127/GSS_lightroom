#!/bin/bash
# Installation script that installs dependencies in correct order

echo "=== Installing Furniture AI Backend Dependencies ==="
echo ""

# Check if we're in the right directory
if [ ! -f "requirements.txt" ]; then
    echo "Error: requirements.txt not found. Please run from ai-backend directory."
    exit 1
fi

# Step 1: Core dependencies
echo "Step 1: Installing core dependencies..."
pip install fastapi==0.104.1 uvicorn[standard]==0.24.0 python-multipart==0.0.6 pillow==10.1.0 || exit 1

# Step 2: PyTorch
echo ""
echo "Step 2: Installing PyTorch..."
pip install torch==2.1.0 torchvision==0.16.0 || exit 1

# Step 3: Transformers and diffusers
echo ""
echo "Step 3: Installing transformers and diffusers..."
pip install transformers==4.35.0 diffusers==0.21.4 accelerate==0.24.1 safetensors==0.4.1 || exit 1

# Step 4: Computer vision
echo ""
echo "Step 4: Installing computer vision libraries..."
pip install opencv-python==4.8.1.78 || exit 1

# Step 5: AI models
echo ""
echo "Step 5: Installing AI model libraries..."
pip install groundingdino-py==0.4.0 segment-anything==1.0 controlnet-aux==0.4.0 || exit 1

# Step 6: Utilities
echo ""
echo "Step 6: Installing utilities..."
pip install numpy==1.24.3 requests==2.31.0 || exit 1

# Step 7: Optional xformers (may fail - that's OK)
echo ""
echo "Step 7: Installing xformers (optional, may fail)..."
if pip install xformers==0.0.22.post7 2>/dev/null; then
    echo "✓ xformers installed successfully"
else
    echo "⚠ xformers installation failed - this is OK, app works without it"
fi

echo ""
echo "=== Installation Complete ==="
echo ""
echo "To verify installation, run:"
echo "  python -c \"import fastapi; import torch; import transformers; print('All packages installed!')\""
echo ""
echo "To start the server, run:"
echo "  python main.py"
echo ""

