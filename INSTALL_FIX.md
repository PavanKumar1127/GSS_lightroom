# Fix for Installation Issues

## Problem
xformers requires torch to be installed first, causing a circular dependency during pip install.

## ⚡ Quick Fix (Do This Now!)

**Run these commands in order:**

```bash
# Make sure you're in ai-backend directory
cd ai-backend

# Step 1: Install core dependencies first
pip install fastapi==0.104.1 uvicorn[standard]==0.24.0 python-multipart==0.0.6 pillow==10.1.0 numpy==1.24.3 requests==2.31.0

# Step 2: Install PyTorch (required for other packages)
pip install torch==2.1.0 torchvision==0.16.0

# Step 3: Install transformers and related
pip install transformers==4.35.0 diffusers==0.21.4 accelerate==0.24.1 safetensors==0.4.1

# Step 4: Install computer vision
pip install opencv-python==4.8.1.78

# Step 5: Install AI models
pip install groundingdino-py==0.4.0 segment-anything==1.0 controlnet-aux==0.4.0

# Step 6 (Optional): Try xformers for memory efficiency
# This may fail - that's OK, the app works without it
pip install xformers==0.0.22.post7 || echo "xformers failed, but app will work without it"
```

**Or use the install script:**

```bash
chmod +x install.sh
./install.sh
```

## Solution

### Option 1: Install in Order (Recommended)

Install dependencies step by step to avoid circular dependencies:

```bash
# Navigate to ai-backend directory
cd ai-backend

# Step 1: Install core dependencies first
pip install fastapi==0.104.1 uvicorn[standard]==0.24.0 python-multipart==0.0.6 pillow==10.1.0

# Step 2: Install PyTorch (required for other packages)
pip install torch==2.1.0 torchvision==0.16.0

# Step 3: Install transformers and related
pip install transformers==4.35.0 diffusers==0.21.4 accelerate==0.24.1 safetensors==0.4.1

# Step 4: Install computer vision
pip install opencv-python==4.8.1.78

# Step 5: Install AI models
pip install groundingdino-py==0.4.0 segment-anything==1.0 controlnet-aux==0.4.0

# Step 6: Install remaining utilities
pip install numpy==1.24.3 requests==2.31.0

# Step 7 (Optional): Try xformers for memory efficiency
# This may fail - that's OK, the app works without it
pip install xformers==0.0.22.post7 || echo "xformers failed, but app will work without it"
```

### Option 2: Use Updated requirements.txt (Easier)

I've updated requirements.txt to order dependencies correctly. Just install normally:

```bash
cd ai-backend
pip install -r requirements.txt
```

**Note**: xformers is now commented out as it's optional and may fail on some systems. The app works fine without it.

### Option 3: Skip xformers Entirely (Simplest)

xformers is optional - it just provides memory optimization. You can skip it:

```bash
cd ai-backend
pip install -r requirements.txt
# This will install everything except xformers
```

The app will work without xformers, just using slightly more memory.

## Verify Installation

After installing, verify:

```bash
python -c "import fastapi; import torch; import transformers; print('All packages installed!')"
```

## Run Server

Once installed, start the server:

```bash
python main.py
```

## If xformers Installation Fails

**This is normal and OK!** xformers is optional. The app works without it, just using a bit more memory.

To disable xformers in code (if you want):
- The code already handles xformers failures gracefully
- It will use default attention if xformers is not available
- No code changes needed

## Alternative: Install Pre-built xformers

If you really want xformers, try installing a pre-built wheel:

```bash
# For macOS ARM (Apple Silicon)
pip install xformers --no-deps
# Then manually install dependencies if needed

# Or skip entirely - it's optional!
```

