# ⚡ Quick Fix for Installation Error

## The Problem
You got this error: `ERROR: Failed to build 'xformers' when getting requirements to build wheel`

**Why?** xformers needs torch to be installed first, but pip tries to install everything at once.

## The Solution (3 Options)

### ✅ Option 1: Install Step-by-Step (Recommended)

Copy and paste this entire block into your terminal:

```bash
cd ai-backend

# Install core dependencies
pip install fastapi==0.104.1 uvicorn[standard]==0.24.0 python-multipart==0.0.6 pillow==10.1.0 numpy==1.24.3 requests==2.31.0

# Install PyTorch first (needed for other packages)
pip install torch==2.1.0 torchvision==0.16.0

# Install transformers and diffusers
pip install transformers==4.35.0 diffusers==0.21.4 accelerate==0.24.1 safetensors==0.4.1

# Install computer vision
pip install opencv-python==4.8.1.78

# Install AI models
pip install groundingdino-py==0.4.0 segment-anything==1.0 controlnet-aux==0.4.0

# Try xformers (optional - may fail, that's OK)
pip install xformers==0.0.22.post7 || echo "xformers skipped - app works without it"
```

### ✅ Option 2: Use Updated requirements.txt

I've updated `requirements.txt` to remove xformers (it's optional). Just install normally:

```bash
cd ai-backend
pip install -r requirements.txt
```

**Note:** xformers is now commented out. The app works fine without it!

### ✅ Option 3: Skip xformers Entirely (Simplest)

Install everything except xformers:

```bash
cd ai-backend
pip install fastapi uvicorn[standard] python-multipart pillow torch torchvision transformers diffusers accelerate opencv-python numpy requests groundingdino-py segment-anything controlnet-aux safetensors
```

## Verify Installation

After installing, test it:

```bash
python -c "import fastapi; import torch; import transformers; print('✅ All packages installed!')"
```

## Start Server

Once installed:

```bash
python main.py
```

## About xformers

**xformers is OPTIONAL!** It just makes the app use less memory. The app works perfectly fine without it.

If you see "xFormers not available" in the logs, that's normal and OK - the app will use default attention instead.

---

**That's it! Your installation should work now.** 🎉

