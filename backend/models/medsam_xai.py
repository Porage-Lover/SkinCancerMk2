import torch
import numpy as np
import cv2

def extract_attention_rollout(dinov2_model, image_tensor):
    """
    Extracts attention rollout heatmap from DINOv2 [CLS] token to patches.
    """
    with torch.no_grad():
        x = dinov2_model.patch_embed(image_tensor)
        x = dinov2_model._pos_embed(x)
        x = dinov2_model.norm_pre(x)
        
        for blk in dinov2_model.blocks[:-1]:
            x = blk(x)
            
        last_block = dinov2_model.blocks[-1]
        
        B, N, C = x.shape
        qkv = last_block.attn.qkv(last_block.norm1(x)).reshape(B, N, 3, last_block.attn.num_heads, C // last_block.attn.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        
        attn = (q @ k.transpose(-2, -1)) * last_block.attn.scale
        attn = attn.softmax(dim=-1)
        
        attn_avg = attn.mean(dim=1) # (B, N, N)
        cls_attn = attn_avg[:, 0, 1:] # (B, N-1)
        
        num_patches = cls_attn.shape[1]
        grid_size = int(np.sqrt(num_patches))
        heatmap = cls_attn.reshape(B, 1, grid_size, grid_size)
        
        return heatmap

def get_medsam_mask(image_tensor, image_np, dinov2_model, medsam_model, device):
    """
    Extracts attention rollout, generates bounding box, and prompts MedSAM.
    """
    heatmap_tensor = extract_attention_rollout(dinov2_model, image_tensor)
    heatmap = heatmap_tensor[0, 0].cpu().numpy()
    
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    heatmap_resized = cv2.resize(heatmap, (image_np.shape[1], image_np.shape[0]))
    
    thresh = (heatmap_resized > 0.5).astype(np.uint8) * 255
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        bbox = np.array([[x, y, x+w, y+h]])
    else:
        h_img, w_img = image_np.shape[:2]
        bbox = np.array([[w_img//4, h_img//4, 3*w_img//4, 3*h_img//4]])
        
    try:
        from segment_anything import SamPredictor
        predictor = SamPredictor(medsam_model)
        predictor.set_image(image_np)
        
        masks, _, _ = predictor.predict(
            box=bbox,
            multimask_output=False
        )
        mask = masks[0]
    except Exception as e:
        print(f"MedSAM inference failed, falling back to threshold: {e}")
        mask = (heatmap_resized > 0.5)

    return mask, heatmap_resized
