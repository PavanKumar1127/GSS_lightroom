"""
Furniture AI Backend - FastAPI Server
Runs locally on Android device via Termux/Chaquopy
"""
import os
import base64
import io
import logging
import threading
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, validator
from PIL import Image
import torch

from models.detector import ObjectDetector
from models.segmenter import Segmenter
from models.inpainter import Inpainter

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Furniture AI Backend")

# CORS middleware for Android app
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model instances (loaded once)
detector: Optional[ObjectDetector] = None
segmenter: Optional[Segmenter] = None
inpainter: Optional[Inpainter] = None

# Request lock to prevent concurrent inference (OOM prevention)
inference_lock = threading.Lock()

# Model cache directory
MODEL_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".furniture_ai_models")
os.makedirs(MODEL_CACHE_DIR, exist_ok=True)

# Constants
MAX_IMAGE_SIZE = 2048
MAX_BASE64_SIZE = 50 * 1024 * 1024  # 50MB


@app.on_event("startup")
async def load_models():
    """Load AI models on startup"""
    global detector, segmenter, inpainter
    
    logger.info("Loading AI models...")
    logger.info(f"PyTorch version: {torch.__version__}")
    logger.info(f"CUDA available: {torch.cuda.is_available()}")
    
    try:
        # Load models in background thread to not block server
        def load_models_thread():
            global detector, segmenter, inpainter
            try:
                detector = ObjectDetector(cache_dir=MODEL_CACHE_DIR)
                logger.info("✓ GroundingDINO loaded")
                
                segmenter = Segmenter(cache_dir=MODEL_CACHE_DIR)
                logger.info("✓ SAM loaded")
                
                inpainter = Inpainter(cache_dir=MODEL_CACHE_DIR)
                logger.info("✓ Stable Diffusion loaded")
                
                logger.info("All models loaded successfully!")
            except Exception as e:
                logger.error(f"Error loading models: {e}", exc_info=True)
                raise
        
        # Start loading in background
        thread = threading.Thread(target=load_models_thread, daemon=True)
        thread.start()
        thread.join(timeout=300)  # Wait max 5 minutes
        
        if thread.is_alive():
            logger.warning("Model loading still in progress, server starting anyway")
        
    except Exception as e:
        logger.error(f"Critical error loading models: {e}", exc_info=True)
        # Don't raise - allow server to start, health check will show status


def validate_base64(base64_str: str) -> bool:
    """Validate base64 string"""
    if not base64_str or len(base64_str) == 0:
        return False
    
    if len(base64_str) > MAX_BASE64_SIZE:
        logger.warning(f"Base64 string too large: {len(base64_str)} bytes")
        return False
    
    try:
        decoded = base64.b64decode(base64_str, validate=True)
        if len(decoded) == 0:
            return False
        return True
    except Exception as e:
        logger.warning(f"Invalid base64: {e}")
        return False


def base64_to_image(base64_str: str) -> Image.Image:
    """Convert base64 string to PIL Image with validation"""
    if not validate_base64(base64_str):
        raise ValueError("Invalid base64 string")
    
    try:
        image_data = base64.b64decode(base64_str)
        image = Image.open(io.BytesIO(image_data))
        
        # Validate image format
        if image.format not in ['JPEG', 'PNG', 'WEBP']:
            raise ValueError(f"Unsupported image format: {image.format}")
        
        # Convert to RGB
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Validate and resize if too large
        width, height = image.size
        if width > MAX_IMAGE_SIZE or height > MAX_IMAGE_SIZE:
            logger.info(f"Resizing image from {width}x{height} to max {MAX_IMAGE_SIZE}")
            image.thumbnail((MAX_IMAGE_SIZE, MAX_IMAGE_SIZE), Image.Resampling.LANCZOS)
        
        return image
    except Exception as e:
        logger.error(f"Error decoding base64 image: {e}")
        raise ValueError(f"Failed to decode image: {str(e)}")


def image_to_base64(image: Image.Image) -> str:
    """Convert PIL Image to base64 string"""
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=95)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def validate_bbox(bbox: List[float]) -> bool:
    """Validate bounding box"""
    if len(bbox) != 4:
        return False
    
    x1, y1, x2, y2 = bbox
    
    # Check if normalized [0, 1]
    if not all(0 <= val <= 1 for val in bbox):
        return False
    
    # Check if valid box (x2 > x1, y2 > y1)
    if x2 <= x1 or y2 <= y1:
        return False
    
    return True


# Request/Response models
class DetectRequest(BaseModel):
    image: str  # base64 encoded
    text_prompt: str = "sofa . bed . chair"
    
    @validator('image')
    def validate_image(cls, v):
        if not validate_base64(v):
            raise ValueError("Invalid base64 image")
        return v


class DetectedObject(BaseModel):
    label: str
    bbox: List[float]  # [x1, y1, x2, y2]
    confidence: float


class DetectResponse(BaseModel):
    objects: List[DetectedObject]


class SegmentRequest(BaseModel):
    image: str  # base64 encoded
    bbox: List[float]  # [x1, y1, x2, y2]
    
    @validator('image')
    def validate_image(cls, v):
        if not validate_base64(v):
            raise ValueError("Invalid base64 image")
        return v
    
    @validator('bbox')
    def validate_bbox(cls, v):
        if not validate_bbox(v):
            raise ValueError("Invalid bounding box")
        return v


class SegmentResponse(BaseModel):
    mask: str  # base64 encoded mask image


class InpaintRequest(BaseModel):
    image: str  # base64 encoded
    mask: str  # base64 encoded
    prompt: str
    negative_prompt: str = "blurry, distorted, low quality, artifacts"
    num_inference_steps: int = 20
    
    @validator('image', 'mask')
    def validate_image(cls, v):
        if not validate_base64(v):
            raise ValueError("Invalid base64 image")
        return v
    
    @validator('num_inference_steps')
    def validate_steps(cls, v):
        if not 1 <= v <= 50:
            raise ValueError("num_inference_steps must be between 1 and 50")
        return v
    
    @validator('prompt')
    def validate_prompt(cls, v):
        if not v or len(v.strip()) == 0:
            raise ValueError("Prompt cannot be empty")
        if len(v) > 500:
            raise ValueError("Prompt too long (max 500 characters)")
        return v.strip()


class InpaintResponse(BaseModel):
    result_image: str  # base64 encoded


class TextureTransferRequest(BaseModel):
    image: str  # base64 encoded
    mask: str  # base64 encoded
    reference_texture: str  # base64 encoded
    
    @validator('image', 'mask', 'reference_texture')
    def validate_image(cls, v):
        if not validate_base64(v):
            raise ValueError("Invalid base64 image")
        return v


class TextureTransferResponse(BaseModel):
    result_image: str  # base64 encoded


@app.post("/detect", response_model=DetectResponse)
async def detect_objects(request: DetectRequest):
    """Detect objects in image using GroundingDINO"""
    if detector is None:
        raise HTTPException(status_code=503, detail="Detector not loaded. Please wait for models to load.")
    
    with inference_lock:
        try:
            image = base64_to_image(request.image)
            results = detector.detect(image, request.text_prompt)
            
            objects = [
                DetectedObject(
                    label=obj["label"],
                    bbox=obj["bbox"],
                    confidence=obj["confidence"]
                )
                for obj in results
            ]
            
            return DetectResponse(objects=objects)
        except ValueError as e:
            logger.error(f"Validation error in detect: {e}")
            raise HTTPException(status_code=400, detail=str(e))
        except torch.cuda.OutOfMemoryError:
            logger.error("CUDA OOM in detection")
            torch.cuda.empty_cache()
            raise HTTPException(status_code=507, detail="Out of memory. Please try a smaller image.")
        except Exception as e:
            logger.error(f"Error in detect: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=f"Detection failed: {str(e)}")


@app.post("/segment", response_model=SegmentResponse)
async def segment_object(request: SegmentRequest):
    """Generate segmentation mask using SAM"""
    if segmenter is None:
        raise HTTPException(status_code=503, detail="Segmenter not loaded. Please wait for models to load.")
    
    with inference_lock:
        try:
            image = base64_to_image(request.image)
            bbox = request.bbox
            
            mask = segmenter.segment(image, bbox)
            mask_base64 = image_to_base64(mask)
            
            return SegmentResponse(mask=mask_base64)
        except ValueError as e:
            logger.error(f"Validation error in segment: {e}")
            raise HTTPException(status_code=400, detail=str(e))
        except torch.cuda.OutOfMemoryError:
            logger.error("CUDA OOM in segmentation")
            torch.cuda.empty_cache()
            raise HTTPException(status_code=507, detail="Out of memory. Please try a smaller image.")
        except Exception as e:
            logger.error(f"Error in segment: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=f"Segmentation failed: {str(e)}")


@app.post("/inpaint", response_model=InpaintResponse)
async def inpaint_image(request: InpaintRequest):
    """Apply inpainting with Stable Diffusion"""
    if inpainter is None:
        raise HTTPException(status_code=503, detail="Inpainter not loaded. Please wait for models to load.")
    
    with inference_lock:
        try:
            image = base64_to_image(request.image)
            mask = base64_to_image(request.mask)
            
            result = inpainter.inpaint(
                image=image,
                mask=mask,
                prompt=request.prompt,
                negative_prompt=request.negative_prompt,
                num_inference_steps=request.num_inference_steps
            )
            
            result_base64 = image_to_base64(result)
            return InpaintResponse(result_image=result_base64)
        except ValueError as e:
            logger.error(f"Validation error in inpaint: {e}")
            raise HTTPException(status_code=400, detail=str(e))
        except torch.cuda.OutOfMemoryError:
            logger.error("CUDA OOM in inpainting")
            torch.cuda.empty_cache()
            raise HTTPException(status_code=507, detail="Out of memory. Please try a smaller image or fewer steps.")
        except Exception as e:
            logger.error(f"Error in inpaint: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=f"Inpainting failed: {str(e)}")


@app.post("/texture-transfer", response_model=TextureTransferResponse)
async def transfer_texture(request: TextureTransferRequest):
    """Apply texture from reference image"""
    if inpainter is None:
        raise HTTPException(status_code=503, detail="Inpainter not loaded. Please wait for models to load.")
    
    with inference_lock:
        try:
            image = base64_to_image(request.image)
            mask = base64_to_image(request.mask)
            reference = base64_to_image(request.reference_texture)
            
            result = inpainter.transfer_texture(
                image=image,
                mask=mask,
                reference_texture=reference
            )
            
            result_base64 = image_to_base64(result)
            return TextureTransferResponse(result_image=result_base64)
        except ValueError as e:
            logger.error(f"Validation error in texture-transfer: {e}")
            raise HTTPException(status_code=400, detail=str(e))
        except torch.cuda.OutOfMemoryError:
            logger.error("CUDA OOM in texture transfer")
            torch.cuda.empty_cache()
            raise HTTPException(status_code=507, detail="Out of memory. Please try smaller images.")
        except Exception as e:
            logger.error(f"Error in texture-transfer: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=f"Texture transfer failed: {str(e)}")


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "ok",
        "models_loaded": {
            "detector": detector is not None,
            "segmenter": segmenter is not None,
            "inpainter": inpainter is not None
        },
        "all_models_ready": all([detector is not None, segmenter is not None, inpainter is not None])
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
