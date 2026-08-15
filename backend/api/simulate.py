from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
import base64
import io
import torch
import gc
import cv2
import numpy as np
from PIL import Image

from backend.models.controlnet_prog import get_prognosis_pipeline
from backend.services.abcde_math import dilate_mask

router = APIRouter()

class SimulateRequest(BaseModel):
    image_base64: str
    mask_base64: str

def parse_image(base64_str: str) -> np.ndarray:
    if ',' in base64_str:
        base64_str = base64_str.split(',')[1]
    img_data = base64.b64decode(base64_str)
    image = Image.open(io.BytesIO(img_data)).convert('RGB')
    return np.array(image)

def image_to_base64(img_np: np.ndarray) -> str:
    img_pil = Image.fromarray(img_np)
    buffer = io.BytesIO()
    img_pil.save(buffer, format="PNG")
    b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"

def flush_mps_memory():
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

@router.post("/api/simulate")
async def simulate(req: SimulateRequest):
    pipeline = None
    try:
        image_np = parse_image(req.image_base64)
        mask_np = parse_image(req.mask_base64)
        
        if len(mask_np.shape) == 3:
            mask_np = cv2.cvtColor(mask_np, cv2.COLOR_RGB2GRAY)
        
        # Binarize properly, dealing with jet colormaps from frontend if necessary
        # We assume frontend sends the raw mask or we threshold it.
        mask_binary = (mask_np > 50).astype(np.uint8)
        
        mask_6mo = dilate_mask(mask_binary, 6)
        mask_12mo = dilate_mask(mask_binary, 12)
        
        init_image = Image.fromarray(image_np).resize((512, 512))
        ip_image = init_image.copy()

        # Dynamic Lazy Load
        pipeline = get_prognosis_pipeline()
        
        prompt = "photorealistic dermoscopic image of a skin lesion, exact match to segmentation mask boundaries, high quality medical imaging"
        negative_prompt = "healthy skin, distorted, blurry, artifacts, artificial, poorly drawn"
        
        def run_simulation(dilated_mask):
            mask_pil = Image.fromarray(dilated_mask * 255).resize((512, 512))
            
            # Standard inpaint inference
            res = pipeline(
                prompt=prompt,
                negative_prompt=negative_prompt,
                image=init_image,
                mask_image=mask_pil,
                control_image=init_image,
                ip_adapter_image=ip_image,
                num_inference_steps=20,
                guidance_scale=7.5
            ).images[0]
            
            res = res.resize((image_np.shape[1], image_np.shape[0]))
            return np.array(res)
        
        img_6mo = run_simulation(mask_6mo)
        img_12mo = run_simulation(mask_12mo)
        
        b64_6mo = image_to_base64(img_6mo)
        b64_12mo = image_to_base64(img_12mo)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # CRITICAL MEMORY FLUSH
        if pipeline is not None:
            del pipeline
        flush_mps_memory()

    return {
        "status": "success",
        "prognosis": {
            "month_6_base64": b64_6mo,
            "month_12_base64": b64_12mo
        }
    }
