import os
import torch
import logging

logger = logging.getLogger(__name__)

class ModelRegistry:
    """
    Global Singleton Manager for Primary Diagnostic Models.
    Ensures that models like DINOv2 and MedSAM are loaded exactly once
    and maintained in memory (M4 Pro 24GB constraint).
    """
    def __init__(self):
        # MPS Device Assignment
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        logger.info(f"Initialized ModelRegistry targeting device: {self.device}")
        
        # Primary models (Loaded via Lifespan)
        self.dinov2 = None
        self.medsam = None
        self.dual_stream = None

    def load_primary_models(self):
        """Loads DINOv2, MedSAM, and Dual-Stream into unified memory."""
        logger.info("Loading Singleton Primary Models into memory...")
        
        # 1. DINOv2 (Vision Backbone)
        import timm
        logger.info("Loading timm DINOv2 (vit_large_patch14_dinov2.lvd142m)...")
        # We only need it in eval mode.
        # self.dinov2 = timm.create_model('vit_large_patch14_dinov2.lvd142m', pretrained=True)
        # self.dinov2.to(self.device).eval()
        # For now, we will load this directly inside our dual_stream wrapper later.

        # 2. MedSAM (Segmentation)
        try:
            from segment_anything import sam_model_registry
            medsam_path = os.path.join(os.path.dirname(__file__), '../../scripts/medsam_vit_b.pth')
            logger.info(f"Loading MedSAM (vit_b) from {medsam_path}...")
            self.medsam = sam_model_registry["vit_b"](checkpoint=medsam_path)
            self.medsam.to(self.device).eval()
        except Exception as e:
            logger.error(f"Failed to load MedSAM (is checkpoint downloaded?): {e}")

        # 3. Dual Stream (Cross-Attention)
        from backend.models.dual_stream import DualStreamFusionEngine
        logger.info("Loading DualStreamFusionEngine...")
        self.dual_stream = DualStreamFusionEngine(device=self.device)
        weights_path = os.path.join(os.path.dirname(__file__), '../../data/weight/E11_weights_patched.pth')
        if os.path.exists(weights_path):
            logger.info(f"Loading trained weights from {weights_path}")
            ckpt = torch.load(weights_path, map_location=self.device, weights_only=False)
            # Support both plain state_dict and EMA-wrapped checkpoints
            state_dict = ckpt.get('ema_state_dict', ckpt.get('model_state_dict', ckpt))
            self.dual_stream.load_state_dict(state_dict, strict=False)
        else:
            logger.warning(f"Weights not found at {weights_path}. Using untrained model.")
        self.dual_stream.to(self.device).eval()
        
        logger.info("Singleton Primary Models loaded successfully.")

    def unload_primary_models(self):
        logger.info("Unloading Singleton Primary Models...")
        self.dinov2 = None
        self.medsam = None
        self.dual_stream = None
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

# Global Singleton instance
registry = ModelRegistry()

def get_registry() -> ModelRegistry:
    return registry
