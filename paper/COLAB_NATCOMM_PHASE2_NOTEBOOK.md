# Nature Communications Phase 2 — Colab Pro H100/A100-80GB Notebook (Option 2)

**Hardware:** Select **Runtime → Change runtime type → H100** (recommended, ~3.25 hrs total) or **A100 (80 GB)** (~5 hrs total).

### One-Time Upload to Google Drive (`MyDrive/SkinCancerMk2/`)
You ALREADY uploaded `colab_code_v3.tar.gz`, `colab_dataset_256.tar`, `vlm500_images_768.tar`, `vlm500_paired_clin_139.tar`, and `vlm500_pool_colab.parquet`.
Just upload these **2 tiny scripts (~25 KB total)** from your Mac into `MyDrive/SkinCancerMk2/`:
- `scripts/colab_run_natcomm_vlm_suite.py`
- `scripts/colab_train_lora_medgemma4b.py`

*(All results checkpoint every 25 rows directly into `MyDrive/SkinCancerMk2/natcomm_phase2_outputs/` so disconnects lose zero work!)*

---

## Cell 1 — Mount Drive, Verify H100/A100-80GB, Unpack & Install Dependencies

```python
import os
import shutil
import subprocess
from pathlib import Path
import torch
from google.colab import drive

drive.mount('/content/drive')
DRIVE_DIR = Path('/content/drive/MyDrive/SkinCancerMk2')
OUT_DIR = DRIVE_DIR / 'natcomm_phase2_outputs'
OUT_DIR.mkdir(parents=True, exist_ok=True)

assert torch.cuda.is_available(), 'No CUDA GPU detected!'
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
cc = torch.cuda.get_device_capability(0)
print(f'GPU: {torch.cuda.get_device_name(0)} | VRAM: {vram_gb:.1f} GiB | sm_{cc[0]}{cc[1]}')
assert vram_gb >= 68.0 and cc[0] >= 8, 'Select H100 or A100-80GB for native bfloat16 27B/32B!'

# Install/upgrade required packages cleanly
subprocess.check_call([
    'pip', 'install', '-q', '--upgrade',
    'transformers>=4.51.0', 'accelerate', 'peft', 'qwen-vl-utils', 'open_clip_torch', 'timm'
])

WORK = Path('/content/skin_natcomm')
WORK.mkdir(parents=True, exist_ok=True)

# Unpack code + VLM-500 images + paired-139 images + full 256px training dataset (for Run 2 LoRA)
for tar_name, dest in [
    ('colab_code_v3.tar.gz', WORK),
    ('vlm500_images_768.tar', Path('/content')),
    ('vlm500_paired_clin_139.tar', Path('/content')),
    ('colab_dataset_256.tar', WORK),
]:
    src = DRIVE_DIR / tar_name
    assert src.exists(), f'Missing {src} in Google Drive!'
    flag = '-xzf' if tar_name.endswith('.gz') else '-xf'
    subprocess.check_call(['tar', flag, str(src), '-C', str(dest)])

# Copy the two new Phase 2 scripts & vlm500 pool into workspace
(WORK / 'scripts').mkdir(exist_ok=True)
(WORK / 'data' / 'processed').mkdir(parents=True, exist_ok=True)
shutil.copy2(DRIVE_DIR / 'colab_run_natcomm_vlm_suite.py', WORK / 'scripts' / 'colab_run_natcomm_vlm_suite.py')
shutil.copy2(DRIVE_DIR / 'colab_train_lora_medgemma4b.py', WORK / 'scripts' / 'colab_train_lora_medgemma4b.py')
shutil.copy2(DRIVE_DIR / 'vlm500_pool_colab.parquet', WORK / 'data' / 'processed' / 'vlm500_pool.parquet')

# Set your Hugging Face token (paste your token or set Colab Secret HF_TOKEN)
try:
    from google.colab import userdata
    os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
except Exception:
    os.environ['HF_TOKEN'] = os.environ.get('HF_TOKEN', 'PASTE_YOUR_HF_TOKEN_HERE')
assert os.environ['HF_TOKEN'].startswith('hf_'), 'Please set HF_TOKEN!'
print('Setup complete! Outputs will checkpoint directly to:', OUT_DIR)
```

---

## Cell 2 — 5-Image Smoke Test (Verifies 0 NaNs, 6-Variant CUDA bf16, CoT & Zero-Shot Encoders)

```python
import subprocess, sys

cmd_smoke = [
    sys.executable, '/content/skin_natcomm/scripts/colab_run_natcomm_vlm_suite.py',
    '--project-root', '/content/skin_natcomm',
    '--pool-parquet', '/content/skin_natcomm/data/processed/vlm500_pool.parquet',
    '--out-dir', '/tmp/smoke_natcomm_out',
    '--tasks', '2d', '2a', '2b', '2c',
    '--models-2a', 'google/medgemma-4b-it', 'meta-llama/Llama-3.2-11B-Vision-Instruct',
    '--models-2b', 'google/medgemma-4b-it',
    '--models-2c', 'google/medgemma-4b-it',
    '--limit', '5',
]
subprocess.check_call(cmd_smoke)
print('\nSMOKE TEST PASSED FOR ALL 4 TASKS (2D, 2A, 2B, 2C)!')
```

---

## Cell 3 — Run 1a: Zero-Shot Encoders (2D) + 6-Model 4-Prompt Construct Audit (2A) + 27B/32B Dual-View (2B) (~85 min H100)

```python
import subprocess, sys

cmd_1a = [
    sys.executable, '/content/skin_natcomm/scripts/colab_run_natcomm_vlm_suite.py',
    '--project-root', '/content/skin_natcomm',
    '--pool-parquet', '/content/skin_natcomm/data/processed/vlm500_pool.parquet',
    '--out-dir', '/content/drive/MyDrive/SkinCancerMk2/natcomm_phase2_outputs',
    '--tasks', '2d', '2a', '2b',
]
subprocess.check_call(cmd_1a)
print('\nRUN 1a COMPLETE! Checkpoints & final parquets saved to Google Drive.')
```

---

## Cell 4 — Run 1b: Full VLM-500 Controlled CoT → Forced Malignancy Log-Odds (2C) (~65–80 min H100)

```python
import subprocess, sys

cmd_1b = [
    sys.executable, '/content/skin_natcomm/scripts/colab_run_natcomm_vlm_suite.py',
    '--project-root', '/content/skin_natcomm',
    '--pool-parquet', '/content/skin_natcomm/data/processed/vlm500_pool.parquet',
    '--out-dir', '/content/drive/MyDrive/SkinCancerMk2/natcomm_phase2_outputs',
    '--tasks', '2c',
]
subprocess.check_call(cmd_1b)
print('\nRUN 1b (CoT-500) COMPLETE! Saved to Google Drive.')
```

---

## Cell 5 — Run 2: Matched-Budget Tier-A Rank-16 LoRA `MedGemma-4B-IT` (~45 min H100, Zero Tier-B Leakage)

```python
import subprocess, sys

cmd_lora = [
    sys.executable, '/content/skin_natcomm/scripts/colab_train_lora_medgemma4b.py',
    '--project-root', '/content/skin_natcomm',
    '--master-parquet', '/content/skin_natcomm/data/processed/master_index_clean_eval.parquet',
    '--pool-parquet', '/content/skin_natcomm/data/processed/vlm500_pool.parquet',
    '--out-dir', '/content/drive/MyDrive/SkinCancerMk2/natcomm_phase2_outputs',
    '--epochs', '2',
    '--grad-accum', '16',
    '--lr', '1e-4',
    '--lora-r', '16',
]
subprocess.check_call(cmd_lora)
print('\nRUN 2 (LoRA MedGemma-4B) COMPLETE! Download the 5 parquets from MyDrive/SkinCancerMk2/natcomm_phase2_outputs/ into data/processed/natcomm_phase2/ on your Mac!')
```
