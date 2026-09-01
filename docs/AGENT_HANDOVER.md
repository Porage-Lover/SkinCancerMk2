# 🤖 AI Agent Handover Brief: SkinCancerMk2

**ATTENTION NEXT AI AGENT:** If you are reading this, you are taking over the development of **SkinCancerMk2**. The user's previous AI agent prepared this document to ensure a seamless context transfer. Please read this entirely before executing commands.

## 1. Project Overview
SkinCancerMk2 is a State-of-the-Art (SOTA) multimodal diagnostic AI for dermatological lesions. It goes beyond simple classification by providing quantitative Explainable AI (XAI), Neural RAG-backed clinical prognosis, and generative visual simulations.

**Primary Tech Stack:**
*   **Backend:** FastAPI, PyTorch
*   **Frontend:** React (Vite)
*   **Vector DB:** ChromaDB

## 2. Hardware Constraints (CRITICAL)
*   **Target Hardware:** Apple Silicon M4 Pro (24GB Unified Memory). 
*   **Device Routing:** All PyTorch code uses `device = "mps"`.
*   **Memory Management Rule:** 24GB is not enough to hold DINOv2, MedSAM, Stable Diffusion, and Llama-3 simultaneously. **All generative pipelines (MedSAM, SD Inpainting, Llama) MUST be lazy-loaded.** You must aggressively flush memory after inference using:
    ```python
    del model
    import gc; gc.collect()
    import torch; torch.mps.empty_cache()
    ```

## 3. The "Magnum Opus" Architecture
We have finalized and trained a highly advanced custom multimodal network (`backend/models/dual_stream.py`):
1.  **Vision Stream:** DINOv2 (ViT-Large, 142M params) initialized via `timm` with native forward passing (`num_classes=0, global_pool=' '`).
2.  **Tabular Stream:** FT-Transformer. Converts Age, Sex, Anatomical Site, and Fitzpatrick Skin Type into high-dimensional embeddings.
3.  **Fusion:** 2-Layer Cross-Attention. Tabular tokens act as Queries (Q); DINOv2 patch tokens act as Keys (K) and Values (V).
4.  **Loss Function:** `WeightedFocalLoss` with pre-registered alpha buffers and label smoothing.

## 4. Current State (Where we left off)
*   **Training is Complete:** The model was trained on Colab (A100) using 5-Fold CV, EMA, Mixup/CutMix on the ISIC 2019/2020 dataset.
*   **Weights:** The SOTA weights are downloaded and located at `data/weights/best_fusion_model.pth`. *(Note: This 1.2GB file is explicitly `.gitignore`d to prevent GitHub pushes from failing).*
*   **API Wired:** `backend/core/dependencies.py` has been updated to automatically load the `best_fusion_model.pth` weights when the FastAPI server starts.
*   **Training Script:** The production training pipeline is secured in `scripts/MAGNUM_OPUS_Training.ipynb` featuring zero-extraction HDF5 streaming to prevent inode exhaustion.

## 5. Next Steps for the New Agent
The user is entering **Phase 5**. The heavy lifting of the ML architecture is complete. Your tasks are likely to focus on:
1.  **UI/UX Finalization:** Testing the React dashboard and ensuring the diagnostic results (Logits, ABCDE Math, MedSAM masks, ViT Attention Rollout heatmaps) render beautifully.
2.  **Ablation Studies:** Generating final benchmarking charts or ablation metrics.
3.  **RAG/Generative Polish:** Testing the Llama-3.1 clinical prognosis scribe and the Stable Diffusion prognosis simulator (`backend/api/simulate.py`).

Good luck, Agent. The foundation is rock solid. Keep the code clean, respect the MPS memory limits, and help the user finish this masterpiece.
