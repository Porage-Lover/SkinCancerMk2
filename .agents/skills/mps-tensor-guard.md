---
name: mps-tensor-guard
description: Enforces Apple Silicon (MPS) memory management and prevents CUDA hallucinations.
---
# MPS Tensor Guard Instructions
Whenever you are asked to write or refactor PyTorch code for this project, you MUST adhere to the following constraints:
1. **Device Assignment:** Never use `device = "cuda"`. Always use `torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")`.
2. **Garbage Collection:** After any model inference step, you must explicitly invoke `gc.collect()` and `torch.mps.empty_cache()` to free unified memory.
3. **Singleton Loading:** Ensure models (DINOv2, MedSAM) are loaded once during the FastAPI `lifespan` startup, NOT inside the route handlers.
4. If you see `flash-attn` in any imports, remove it immediately.