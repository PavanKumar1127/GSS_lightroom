"""
GroundingDINO Object Detector
Zero-shot object detection for furniture
"""
import os
import torch
from PIL import Image
import numpy as np
from typing import List, Dict
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection


class ObjectDetector:
    def __init__(self, cache_dir: str = None):
        # Support MPS (Apple Silicon), CUDA (NVIDIA), or CPU
        if torch.cuda.is_available():
            self.device = "cuda"
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            self.device = "mps"  # Apple Silicon (M1/M2/M3)
        else:
            self.device = "cpu"
        self.cache_dir = cache_dir or os.path.join(os.path.expanduser("~"), ".cache")
        
        print(f"Loading GroundingDINO on {self.device}...")
        
        model_id = "IDEA-Research/grounding-dino-base"
        
        self.processor = AutoProcessor.from_pretrained(
            model_id,
            cache_dir=self.cache_dir
        )
        
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            model_id,
            cache_dir=self.cache_dir
        ).to(self.device)
        
        self.model.eval()
        
        # Use FP16 for efficiency (CUDA and MPS)
        if self.device in ["cuda", "mps"]:
            self.model = self.model.half()
    
    def detect(self, image: Image.Image, text_prompt: str) -> List[Dict]:
        """
        Detect objects in image
        
        Args:
            image: PIL Image
            text_prompt: Text description (e.g., "sofa . bed . chair")
        
        Returns:
            List of detected objects with bbox and confidence
        """
        import logging
        logger = logging.getLogger(__name__)
        
        try:
            # Validate input
            if image is None:
                raise ValueError("Image cannot be None")
            
            if not text_prompt or len(text_prompt.strip()) == 0:
                raise ValueError("Text prompt cannot be empty")
            
            inputs = self.processor(images=image, text=text_prompt, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs)
            
            results = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs["input_ids"],
                box_threshold=0.3,
                text_threshold=0.3
            )[0]
            
            detected_objects = []
            if len(results["scores"]) > 0:
                for score, label, box in zip(
                    results["scores"],
                    results["labels"],
                    results["boxes"]
                ):
                    # Convert box from [cx, cy, w, h] to [x1, y1, x2, y2]
                    cx, cy, w, h = box.tolist()
                    x1 = cx - w / 2
                    y1 = cy - h / 2
                    x2 = cx + w / 2
                    y2 = cy + h / 2
                    
                    # Normalize to [0, 1]
                    width, height = image.size
                    bbox = [
                        max(0.0, min(1.0, x1 / width)),
                        max(0.0, min(1.0, y1 / height)),
                        max(0.0, min(1.0, x2 / width)),
                        max(0.0, min(1.0, y2 / height))
                    ]
                    
                    # Only add if confidence is reasonable and bbox is valid
                    if float(score) > 0.1 and bbox[2] > bbox[0] and bbox[3] > bbox[1]:
                        detected_objects.append({
                            "label": str(label),
                            "bbox": bbox,
                            "confidence": float(score)
                        })
            
            # Clear CUDA cache
            if self.device == "cuda":
                torch.cuda.empty_cache()
            
            return detected_objects
        except Exception as e:
            logger.error(f"Error in detection: {e}", exc_info=True)
            if self.device == "cuda":
                torch.cuda.empty_cache()
            raise

