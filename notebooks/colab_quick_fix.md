# Colab Quick Fix — Live-Streaming Cells (No Restart Needed)

Copy-paste these cells directly into your running Colab notebook.

## Fix Cell 3 — Symlink `/content/vlm500_imgs` + Live-Streaming 5-Image Smoke Test

```python
import subprocess
import sys
from pathlib import Path

WORK = Path('/content/skin_vlm500')
link_src = WORK / 'vlm500_imgs'
link_dst = Path('/content/vlm500_imgs')
if link_src.exists() and not link_dst.exists():
    link_dst.symlink_to(link_src)
print('Symlink ready:', link_dst.exists(), '-> count:', len(list(link_dst.glob('*.jpg'))))


def run_stream(cmd):
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end='', flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f'Command failed with exit code {rc}: {cmd}')


for mid in ['google/medgemma-27b-it', 'Qwen/Qwen2.5-VL-32B-Instruct']:
    print(f'\n--- Smoke testing 5 images on {mid} ---')
    run_stream([
        sys.executable, str(WORK / 'scripts' / 'colab_run_vlm500.py'),
        '--project-root', str(WORK),
        '--pool-parquet', str(WORK / 'data' / 'processed' / 'vlm500_pool.parquet'),
        '--out-parquet', str(WORK / 'data' / 'processed' / 'smoke_tmp.parquet'),
        '--models', mid,
        '--limit', '5',
    ])

print('\nSmoke test passed for BOTH 27B/32B models!')
```

## Optional Live-Streaming Cell 4 — Full 500/500 `google/medgemma-27b-it`

```python
import subprocess
import sys
from pathlib import Path

WORK = Path('/content/skin_vlm500')
OUT_DIR = Path('/content/drive/MyDrive/SkinCancerMk2/vlm500_frontier_outputs')
out_mg27 = OUT_DIR / 'vlm500_medgemma_27b_bf16.parquet'

cmd = [
    sys.executable, str(WORK / 'scripts' / 'colab_run_vlm500.py'),
    '--project-root', str(WORK),
    '--pool-parquet', str(WORK / 'data' / 'processed' / 'vlm500_pool.parquet'),
    '--out-parquet', str(out_mg27),
    '--models', 'google/medgemma-27b-it',
]
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end='', flush=True)
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f'Command failed with exit code {rc}: {cmd}')
print(f'Saved MedGemma-27B outputs -> {out_mg27}')
```

## Optional Live-Streaming Cell 5 — Full 500/500 `Qwen/Qwen2.5-VL-32B-Instruct`

```python
import subprocess
import sys
from pathlib import Path

WORK = Path('/content/skin_vlm500')
OUT_DIR = Path('/content/drive/MyDrive/SkinCancerMk2/vlm500_frontier_outputs')
out_q32 = OUT_DIR / 'vlm500_qwen32b_bf16.parquet'

cmd = [
    sys.executable, str(WORK / 'scripts' / 'colab_run_vlm500.py'),
    '--project-root', str(WORK),
    '--pool-parquet', str(WORK / 'data' / 'processed' / 'vlm500_pool.parquet'),
    '--out-parquet', str(out_q32),
    '--models', 'Qwen/Qwen2.5-VL-32B-Instruct',
]
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end='', flush=True)
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f'Command failed with exit code {rc}: {cmd}')
print(f'Saved Qwen2.5-VL-32B outputs -> {out_q32}')
```
