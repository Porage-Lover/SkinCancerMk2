import base64
import io
import torch
import cv2
import numpy as np
from PIL import Image
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.core.dependencies import get_registry
from backend.services.abcde_math import compute_asymmetry_index, compute_fractal_dimension, compute_color_clusters
from backend.models.medsam_xai import get_medsam_mask

router = APIRouter()

class MetadataSchema(BaseModel):
    age: float
    sex: str
    anatomical_site: str
    fitzpatrick_skin_type: int

class AnalyzeRequest(BaseModel):
    image_base64: str
    metadata: MetadataSchema

def flush_mps_memory():
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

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

def map_metadata(meta: MetadataSchema):
    sex_map = {"male": 0, "female": 1}
    site_map = {"torso": 0, "head": 1, "arm": 2, "leg": 3, "other": 4}
    
    age = torch.tensor([meta.age], dtype=torch.float32)
    sex = torch.tensor([sex_map.get(meta.sex.lower(), 0)], dtype=torch.long)
    site = torch.tensor([site_map.get(meta.anatomical_site.lower(), 4)], dtype=torch.long)
    fitz = torch.tensor([max(0, meta.fitzpatrick_skin_type - 1)], dtype=torch.long)
    return {"age": age, "sex": sex, "site": site, "fitzpatrick": fitz}

@router.post("/api/analyze")
async def analyze(req: AnalyzeRequest):
    try:
        registry = get_registry()
        if registry.dual_stream is None:
            raise HTTPException(status_code=500, detail="Models not loaded")

        image_np = parse_image(req.image_base64)
        image_resized = cv2.resize(image_np, (224, 224))
        
        image_tensor = torch.from_numpy(image_resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        image_tensor = (image_tensor - mean) / std
        image_tensor = image_tensor.to(registry.device)

        metadata_tensors = map_metadata(req.metadata)
        for k, v in metadata_tensors.items():
            metadata_tensors[k] = v.to(registry.device)

        # 1. Dual Stream
        logits, _ = registry.dual_stream(image_tensor, metadata_tensors)
        probs = torch.softmax(logits, dim=1)[0].tolist()
        pred_class_idx = np.argmax(probs)
        confidence = probs[pred_class_idx]
        pred_class = "Melanoma" if pred_class_idx == 1 else "Benign"

        # 2. MedSAM XAI
        mask, heatmap = get_medsam_mask(
            image_tensor, image_resized, registry.dual_stream.dinov2, registry.medsam, registry.device
        )
        
        # 3. ABCDE Math
        asymmetry = compute_asymmetry_index(mask)
        fractal_dim = compute_fractal_dimension(mask)
        color_clusters = compute_color_clusters(image_resized, mask)

        # Ensure all float values are strictly finite JSON compliant numbers
        asym_clean = round(float(asymmetry), 2) if np.isfinite(asymmetry) else 0.0
        frac_clean = round(float(fractal_dim), 2) if np.isfinite(fractal_dim) else 1.0
        conf_clean = round(float(confidence), 3) if np.isfinite(confidence) else 0.5
        probs_clean = [round(float(p), 3) if np.isfinite(p) else 0.0 for p in probs]

        # 4. Visuals
        mask_vis = (mask * 255).astype(np.uint8)
        heatmap_vis = (heatmap * 255).astype(np.uint8)
        heatmap_color = cv2.applyColorMap(heatmap_vis, cv2.COLORMAP_JET)

        flush_mps_memory()

        return {
            "status": "success",
            "classification": {
                "predicted_class": pred_class,
                "confidence_score": conf_clean,
                "logits": probs_clean
            },
            "quantitative_xai": {
                "asymmetry_index": asym_clean,
                "fractal_dimension": frac_clean,
                "color_clusters": color_clusters
            },
            "visuals": {
                "medsam_mask_base64": image_to_base64(mask_vis),
                "attention_rollout_heatmap_base64": image_to_base64(heatmap_color)
            }
        }
    except Exception as e:
        flush_mps_memory()
        raise HTTPException(status_code=500, detail=str(e))
