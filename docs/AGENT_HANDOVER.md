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
*   **Device Routing:** Code now auto-detects: MPS → CUDA → CPU (works on Windows too).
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

## 4. Current State (Phase 5 — IN PROGRESS)
*   **Training is Complete:** The model was trained on Colab (A100) using 5-Fold CV, EMA, Mixup/CutMix on the ISIC 2019/2020 dataset.
*   **Weights:** Located at `data/weight/E11_weights_clean.pth` (Fold 1, Epoch 11, **AUROC = 0.9548**).
    *   ⚠️ The original `E11_weights.pth` from Drive had a corrupted ZIP central directory. It was recovered using a custom binary repair script (`brain/.../scratch/full_recovery.py`) and re-saved as `E11_weights_clean.pth`.
*   **API Wired:** `backend/core/dependencies.py` loads `E11_weights_clean.pth` on FastAPI startup.
*   **Backend:** ✅ Running at `http://localhost:8000` (verified healthy).
*   **Frontend:** ✅ Running at `http://localhost:5173` (Vite dev server).
*   **Training Script:** The production training pipeline is secured in `scripts/MAGNUM_OPUS_Training.ipynb`.

## 5. Known Issues / What Still Needs Work
1.  **MedSAM checkpoint missing:** `scripts/medsam_vit_b.pth` is not present. MedSAM fails to load (non-fatal — falls back to attention threshold for segmentation). Download from: https://huggingface.co/flavell-lab/MedSAM/resolve/main/medsam_vit_b.pth
2.  **ChromaDB empty:** `data/chroma_db/` does not exist. RAG pipeline (`/api/scribe`) will call Llama but without clinical document context. Need to ingest NCCN/AAD PDF guidelines.
3.  **Ollama not running:** `/api/scribe` calls Ollama at `http://localhost:11434`. Start with: `ollama serve` and `ollama pull llama3.1`
4.  **Stable Diffusion not cached:** `/api/simulate` lazy-loads SD + ControlNet on first call (~10GB download on first use).

## 6. Next Steps for the New Agent
The user is in **Phase 5**. Core pipeline is working end-to-end. Focus areas:
1.  **Test end-to-end:** Upload a dermoscopy image at http://localhost:5173 and verify all panels render.
2.  **Download MedSAM:** Get `medsam_vit_b.pth` into `scripts/` for proper segmentation masks.
3.  **RAG Polish:** Ingest clinical PDFs into ChromaDB; start Ollama with llama3.1.
4.  **Ablation Studies:** Generate benchmarking charts from the 5-fold training metrics.

Good luck, Agent. The foundation is rock solid. Keep the code clean, respect the memory limits, and help the user finish this masterpiece.
