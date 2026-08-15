# MAGNUM OPUS: AI-Powered Multi-Modal Framework for Skin Cancer Diagnosis & Prognosis

> **Project Type:** Academic Research / Proof-of-Concept Appliance
> **Hardware Target:** Apple Silicon (M4 Pro, 24GB Unified Memory)
> **Core Architecture:** Dual-Stream Cross-Attention (DINOv2 + FT-Transformer)
> **Key Innovations:** PEFT-MedSAM Segmentation, Neural RAG Clinical Scribe, ControlNet + IP-Adapter Inpainting Prognosis

---

## 1. AGENT DIRECTIVES (CRITICAL INSTRUCTIONS FOR AI CODERS)
*   **Hardware Constraint:** All PyTorch code MUST dynamically map to Apple Metal. Use `device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")`.
*   **No CUDA:** Do not import `flash-attn` or any CUDA-specific libraries. PyTorch `sdpa` (Scaled Dot-Product Attention) natively falls back to MPS.
*   **Typing & CORS:** All FastAPI endpoints MUST use strict Pydantic `BaseModel` schemas. FastAPI MUST be configured with `CORSMiddleware` allowing `allow_origins=["*"]` so the React Vite frontend can communicate without CORS errors.
*   **Memory Management:** M4 Pro Unified Memory is 24GB. You MUST load the primary diagnostic models (DINOv2, FT-Transformer, MedSAM) as **Global Singletons** during the FastAPI `lifespan` startup event. Conversely, the Generative models (Stable Diffusion, ControlNet, IP-Adapter) MUST be **lazy-loaded** only when the `/api/simulate` endpoint is invoked, and explicitly deleted (`del pipe; torch.mps.empty_cache()`) to free VRAM for the local LLM.

---

## 2. PROJECT DIRECTORY SCALED ARCHITECTURE
Agents must scaffold the monorepo exactly as follows:

```text
skin-cancer-magnum-opus/
├── frontend/                        # React + Vite + Tailwind UI
│   ├── src/
│   │   ├── components/              # Uploaders, ABCDE Gauges, Heatmap Viewers
│   │   ├── api/                     # Axios clients mapped to FastAPI
│   │   └── types/                   # TypeScript interfaces matching Pydantic
├── backend/                         # FastAPI Application
│   ├── core/
│   │   └── dependencies.py          # Global Singleton Loaders for DINOv2 & MedSAM
│   ├── models/                      # PyTorch Architectures
│   │   ├── dual_stream.py           # DINOv2 + FT-Transformer + Cross-Attention
│   │   ├── medsam_xai.py            # MedSAM mask inference
│   │   └── controlnet_prog.py       # Diffusers StableDiffusionControlNetInpaintPipeline
│   ├── services/                    # Business Logic
│   │   ├── abcde_math.py            # OpenCV Geometric/Fractal calculations
│   │   └── rag_scribe.py            # ChromaDB + BGE Reranker + Ollama
│   ├── api/                         # FastAPI Routers
│   │   ├── analyze.py               # POST /api/analyze (Triggers Dual-Stream + MedSAM)
│   │   ├── scribe.py                # POST /api/scribe (Triggers RAG)
│   │   └── simulate.py              # POST /api/simulate (Triggers ControlNet Inpaint)
│   └── requirements.txt             # Strict dependency matrix
├── scripts/                         
│   └── download_weights.py          # Python script to wget/curl medsam_vit_b.pth
└── data/                            # Local storage (Git-ignored)
    ├── chroma_db/                   # Persistent vector store
    └── reference_docs/              # NCCN/AAD PDF guidelines
## 3. STRICT DEPENDENCY MATRIX
Agents must install these exact versions to ensure MPS compatibility and reproducibility:

```plaintext
torch>=2.4.0
torchvision>=0.19.0
timm==1.0.9
transformers>=4.40.0
diffusers>=0.27.0
accelerate>=0.28.0          # CRITICAL for Diffusers MPS memory management
peft                        # Required for IP-Adapter and LoRA
git+https://github.com/facebookresearch/segment-anything.git  # CRITICAL: Use GitHub, not PyPI
chromadb==0.5.0
langchain>=0.2.0
langchain-chroma
sentence-transformers       # For BAAI/bge-reranker-v2-m3 (MPS safe)
opencv-python-headless
scikit-image
fastapi>=0.110.0
uvicorn[standard]
pydantic>=2.0
```

## 4. MODULE SPECIFICATIONS & MATHEMATICAL CONTRACTS

### Phase 1: Dual-Stream Fusion Engine (Loaded via Singleton)
* **Vision Stream:** Use `timm.create_model('vit_large_patch14_dinov2.lvd142m', pretrained=True)`. Extract the `[CLS]` token embedding and patch embeddings.
* **Tabular Stream:** Implement an FT-Transformer (Feature Tokenizer + Transformer). Continuous variables (Age) are passed through an MLP to match embedding dimensions. Categorical variables (Sex, Site, Fitzpatrick) use `nn.Embedding`.
* **Fusion Mechanism:** Implement a Cross-Attention block where Tabular tokens act as Queries ($Q$) and Vision patch tokens act as Keys ($K$) and Values ($V$).
* **Loss Function:** Implement Weighted Focal Loss to penalize false negatives for Melanoma.
$$ \text{FL}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t) $$

### Phase 2: Quantitative XAI (Explainable AI) & MedSAM (Loaded via Singleton)
* **Visual Attention:** Extract ViT Attention Rollout from the DINOv2 `[CLS]` token to the patch tokens.
* **Segmentation Contract:** Import `sam_model_registry` from `segment_anything`. Initialize `sam_model_registry["vit_b"](checkpoint="medsam_vit_b.pth")`. Use the binarized Attention Rollout heatmap to automatically generate the bounding box prompt for MedSAM.
* **ABCDE Algorithmic Math (in `abcde_math.py`):**
  * **Asymmetry (A):** Compute the major and minor axes of inertia of the mask using `cv2.moments`. Fold the mask along these axes and compute the non-overlapping area ratio.
    $$ \text{Asymmetry Index} = \frac{\text{Area}(\text{Non-Overlap})}{\text{Area}(\text{Total Lesion})} $$
  * **Border (B):** Extract the contour using `cv2.findContours`. Calculate the Fractal Dimension ($D$) using the Box-Counting algorithm:
    $$ D = \lim_{\epsilon \to 0} \frac{\log(N(\epsilon))}{\log(1/\epsilon)} $$
  * **Color (C):** Convert the masked image region to CIELAB color space. Run K-Means clustering ($k=4$).

### Phase 3: Evidence-Based Scribe (Two-Stage Neural RAG)
* **Dense Retrieval:** Embed the diagnostic output using `BAAI/bge-m3`. Retrieve the top $K=20$ chunks from ChromaDB.
* **Neural Reranking (MPS Safe):** Pass the $K=20$ chunks through `BAAI/bge-reranker-v2-m3` using the SentenceTransformer CrossEncoder API. Keep the top $K=3$.
* **LLM Synthesis Prompt Contract:** Send an HTTP POST to local Ollama (`http://localhost:11434/api/generate`) requesting `Llama-3.1-8B-Instruct`.
* **Payload Requirement:** You MUST include `"format": "json"` in the JSON payload to prevent Markdown hallucination.
* **System Prompt:** "You are an expert dermatological scribe. You will be provided with deterministic diagnostic metrics (Class, Confidence, Asymmetry Index, Fractal Border Score) and context retrieved from NCCN guidelines. Write a structured clinical referral letter. You MUST ground every clinical claim in the provided guidelines. Output valid JSON with keys: summary, abcde_analysis, guideline_citations."

### Phase 4: Edge-Guided Prognosis Simulator (ControlNet + IP-Adapter Inpainting)
* **ControlNet Setup:** You MUST use the inpainting specific pipeline. Load `runwayml/stable-diffusion-v1-5` and `lllyasviel/control_v11p_sd15_inpaint` via `diffusers.StableDiffusionControlNetInpaintPipeline`. Load IP-Adapter into the pipeline.
* **Morphological Dilation (The Trigger):** Apply `cv2.dilate` to the MedSAM mask with a $15 \times 15$ kernel to computationally expand the borders, representing $+6$ months of unchecked growth.
* **Inpainting Execution:** Pass the original image (as the IP-Adapter prompt to enforce subject texture consistency), the original image as the base, the expanded mask as the inpaint mask, and the ControlNet inpaint condition into the pipeline.
* **Memory Contract:** This pipeline MUST be lazy-loaded on request and destroyed from memory immediately after execution.5. API PAYLOAD CONTRACTS (FASTAPI & REACT)POST /api/analyze Request Schema:JSON{
  "image_base64": "data:image/jpeg;base64,...",
  "metadata": {
    "age": 45,
    "sex": "male",
    "anatomical_site": "torso",
    "fitzpatrick_skin_type": 2
  }
}
POST /api/analyze Response Schema:JSON{
  "status": "success",
  "classification": {
    "predicted_class": "Melanoma",
    "confidence_score": 0.941,
    "logits": [0.941, 0.021, ...]
  },
  "quantitative_xai": {
    "asymmetry_index": 0.78,
    "fractal_dimension": 1.45,
    "color_clusters": 4
  },
  "visuals": {
    "medsam_mask_base64": "...",
    "attention_rollout_heatmap_base64": "..."
  }
}
