"""
Stable Diffusion Inpainting Pipeline
For photorealistic furniture editing
"""
import os
import torch
from PIL import Image
import numpy as np
from typing import Optional
from diffusers import StableDiffusionInpaintPipeline, ControlNetModel, StableDiffusionControlNetInpaintPipeline
from diffusers.utils import load_image
import cv2


class Inpainter:
    def __init__(self, cache_dir: str = None):
        # Support MPS (Apple Silicon), CUDA (NVIDIA), or CPU
        if torch.cuda.is_available():
            self.device = "cuda"
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            self.device = "mps"  # Apple Silicon (M1/M2/M3)
        else:
            self.device = "cpu"
        self.cache_dir = cache_dir or os.path.join(os.path.expanduser("~"), ".cache")
        
        print(f"Loading Stable Diffusion on {self.device}...")
        
        # Load base inpainting pipeline
        model_id = "runwayml/stable-diffusion-inpainting"
        
        # Use FP16 for CUDA/MPS, FP32 for CPU
        use_fp16 = self.device in ["cuda", "mps"]
        self.pipe = StableDiffusionInpaintPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if use_fp16 else torch.float32,
            cache_dir=self.cache_dir
        )
        
        # Enable xFormers for memory efficiency
        try:
            self.pipe.enable_xformers_memory_efficient_attention()
        except:
            print("xFormers not available, using default attention")
        
        self.pipe = self.pipe.to(self.device)
        
        # Load ControlNet for texture transfer
        try:
            controlnet_id = "lllyasviel/control_v11p_sd15_inpaint"
            # Use FP16 for CUDA/MPS, FP32 for CPU
            use_fp16 = self.device in ["cuda", "mps"]
            controlnet = ControlNetModel.from_pretrained(
                controlnet_id,
                torch_dtype=torch.float16 if use_fp16 else torch.float32,
                cache_dir=self.cache_dir
            )
            
            self.controlnet_pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
                model_id,
                controlnet=controlnet,
                torch_dtype=torch.float16 if use_fp16 else torch.float32,
                cache_dir=self.cache_dir
            )
            
            try:
                self.controlnet_pipe.enable_xformers_memory_efficient_attention()
            except:
                pass
            
            self.controlnet_pipe = self.controlnet_pipe.to(self.device)
            self.has_controlnet = True
        except Exception as e:
            print(f"ControlNet not available: {e}")
            self.has_controlnet = False
    
    def inpaint(
        self,
        image: Image.Image,
        mask: Image.Image,
        prompt: str,
        negative_prompt: str = "blurry, distorted, low quality, artifacts",
        num_inference_steps: int = 20,
        guidance_scale: float = 7.5
    ) -> Image.Image:
        """
        Apply inpainting to image using mask and prompt
        
        Args:
            image: Original PIL Image
            mask: Binary mask PIL Image
            prompt: Text prompt describing desired result
            negative_prompt: What to avoid
            num_inference_steps: Number of diffusion steps
            guidance_scale: How closely to follow prompt
        
        Returns:
            PIL Image with inpainting applied
        """
        # Resize images to 512x512 for SD
        image = image.resize((512, 512), Image.Resampling.LANCZOS)
        mask = mask.resize((512, 512), Image.Resampling.LANCZOS)
        
        # Convert mask to binary (0 or 255)
        mask_array = np.array(mask)
        if len(mask_array.shape) == 3:
            mask_array = mask_array[:, :, 0]
        mask_binary = (mask_array > 128).astype(np.uint8) * 255
        mask_image = Image.fromarray(mask_binary)
        
        # Generate - MPS doesn't support autocast, but FP16 dtype works fine
        if self.device == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                result = self.pipe(
                    prompt=prompt,
                    image=image,
                    mask_image=mask_image,
                    negative_prompt=negative_prompt,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    strength=0.9  # How much to change
                ).images[0]
        else:
            # For MPS or CPU, use pipe directly (FP16 already set for MPS)
            result = self.pipe(
                prompt=prompt,
                image=image,
                mask_image=mask_image,
                negative_prompt=negative_prompt,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                strength=0.9
            ).images[0]
                prompt=prompt,
                image=image,
                mask_image=mask_image,
                negative_prompt=negative_prompt,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                strength=0.9  # How much to change
            ).images[0]
        
        # Resize back to original size
        original_size = image.size
        result = result.resize(original_size, Image.Resampling.LANCZOS)
        
        return result
    
    def transfer_texture(
        self,
        image: Image.Image,
        mask: Image.Image,
        reference_texture: Image.Image
    ) -> Image.Image:
        """
        Transfer texture from reference image to masked region
        
        Args:
            image: Original PIL Image
            mask: Binary mask PIL Image
            reference_texture: Reference texture image
        
        Returns:
            PIL Image with texture transferred
        """
        if not self.has_controlnet:
            # Fallback: use regular inpainting with texture description
            # Extract texture features (simplified)
            prompt = "furniture with realistic fabric texture, photorealistic, high quality"
            return self.inpaint(image, mask, prompt)
        
        # Resize to 512x512
        image = image.resize((512, 512), Image.Resampling.LANCZOS)
        mask = mask.resize((512, 512), Image.Resampling.LANCZOS)
        reference_texture = reference_texture.resize((512, 512), Image.Resampling.LANCZOS)
        
        # Convert mask to binary
        mask_array = np.array(mask)
        if len(mask_array.shape) == 3:
            mask_array = mask_array[:, :, 0]
        mask_binary = (mask_array > 128).astype(np.uint8) * 255
        mask_image = Image.fromarray(mask_binary)
        
        # Use reference texture as control image
        # Convert to depth map or canny edge for ControlNet
        reference_np = np.array(reference_texture.convert("RGB"))
        reference_gray = cv2.cvtColor(reference_np, cv2.COLOR_RGB2GRAY)
        control_image = Image.fromarray(reference_gray)
        
        prompt = "furniture with realistic fabric texture matching reference, photorealistic, high quality"
        
        # Generate - MPS doesn't support autocast, but FP16 dtype works fine
        if self.device == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                result = self.controlnet_pipe(
                    prompt=prompt,
                    image=image,
                    mask_image=mask_image,
                    control_image=control_image,
                    num_inference_steps=25,
                    guidance_scale=7.5,
                    strength=0.9
                ).images[0]
        else:
            # For MPS or CPU, use pipe directly
            result = self.controlnet_pipe(
                prompt=prompt,
                image=image,
                mask_image=mask_image,
                control_image=control_image,
                num_inference_steps=25,
                guidance_scale=7.5,
                strength=0.9
            ).images[0]
        
        # Resize back
        original_size = image.size
        result = result.resize(original_size, Image.Resampling.LANCZOS)
        
        return result

