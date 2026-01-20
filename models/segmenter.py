"""
SAM (Segment Anything Model) for precise segmentation
"""
import os
import torch
from PIL import Image
import numpy as np
from typing import List
from segment_anything import sam_model_registry, SamPredictor


class Segmenter:
    def __init__(self, cache_dir: str = None):
        # Support MPS (Apple Silicon), CUDA (NVIDIA), or CPU
        if torch.cuda.is_available():
            self.device = "cuda"
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            self.device = "mps"  # Apple Silicon (M1/M2/M3)
        else:
            self.device = "cpu"
        self.cache_dir = cache_dir or os.path.join(os.path.expanduser("~"), ".cache")
        
        print(f"Loading SAM on {self.device}...")
        
        # Use SAM base model (smaller, faster)
        model_type = "vit_b"
        checkpoint_url = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
        checkpoint_path = os.path.join(self.cache_dir, "sam_vit_b_01ec64.pth")
        
        # Download checkpoint if not exists
        if not os.path.exists(checkpoint_path):
            print(f"Downloading SAM checkpoint to {checkpoint_path}...")
            import urllib.request
            urllib.request.urlretrieve(checkpoint_url, checkpoint_path)
        
        sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
        sam.to(device=self.device)
        
        self.predictor = SamPredictor(sam)
        
        # Use FP16 if CUDA or MPS available
        if self.device in ["cuda", "mps"]:
            try:
                self.predictor.model = self.predictor.model.half()
            except Exception as e:
                print(f"Note: FP16 not available for SAM: {e}, using FP32")
    
    def segment(self, image: Image.Image, bbox: List[float]) -> Image.Image:
        """
        Generate segmentation mask for object in bounding box
        
        Args:
            image: PIL Image
            bbox: Normalized bounding box [x1, y1, x2, y2] in [0, 1]
        
        Returns:
            PIL Image mask (binary)
        """
        # Convert PIL to numpy
        image_np = np.array(image)
        
        # Set image in predictor
        self.predictor.set_image(image_np)
        
        # Convert normalized bbox to pixel coordinates
        width, height = image.size
        x1 = int(bbox[0] * width)
        y1 = int(bbox[1] * height)
        x2 = int(bbox[2] * width)
        y2 = int(bbox[3] * height)
        
        # Convert to center format for SAM
        box = np.array([x1, y1, x2, y2])
        
        # Predict mask
        masks, scores, logits = self.predictor.predict(
            point_coords=None,
            point_labels=None,
            box=box[None, :],
            multimask_output=False,
        )
        
        # Get best mask
        mask = masks[0]
        
        # Convert to PIL Image
        mask_image = Image.fromarray((mask * 255).astype(np.uint8))
        
        return mask_image

