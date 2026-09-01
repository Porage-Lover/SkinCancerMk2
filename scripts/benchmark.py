"""
ISIC 2024 OOD Benchmark Script
Loads trained DualStreamFusionEngine weights and evaluates on ISIC 2024.
Uses zero-extraction HDF5 streaming for efficient I/O.
"""
import os
import sys
import torch
import pandas as pd
import numpy as np
import h5py
import io
import glob
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from tqdm.auto import tqdm
import kagglehub

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from backend.models.dual_stream import DualStreamFusionEngine


class ISIC2024HDF5Dataset(Dataset):
    """Zero-extraction HDF5 streaming dataset for ISIC 2024."""
    def __init__(self, dataframe, hdf5_path, img_size=518):
        self.df = dataframe.reset_index(drop=True)
        self.hdf5_path = hdf5_path
        self.img_size = img_size
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        self.sex_map = {'male': 0, 'female': 1}
        self.site_map = {
            'anterior torso': 1, 'head/neck': 2, 'lateral torso': 3,
            'lower extremity': 4, 'oral/genital': 5, 'palms/soles': 6,
            'posterior torso': 7, 'torso': 8, 'upper extremity': 9
        }

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        if not hasattr(self, 'h5_file') or getattr(self, 'current_h5_path', '') != self.hdf5_path:
            if hasattr(self, 'h5_file') and self.h5_file is not None:
                self.h5_file.close()
            self.h5_file = h5py.File(self.hdf5_path, 'r')
            self.current_h5_path = self.hdf5_path

        isic_id = str(row.get('isic_id', ''))
        try:
            img_bytes = self.h5_file[isic_id][()]
            image = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        except Exception:
            image = Image.new('RGB', (self.img_size, self.img_size), (0, 0, 0))

        image = self.transform(image)
        age = float(row.get('age_approx', 45.0)) if not pd.isna(row.get('age_approx')) else 45.0
        sex_idx = self.sex_map.get(str(row.get('sex', 'unknown')).lower(), 0)
        site_idx = self.site_map.get(str(row.get('anatom_site_general_challenge', 'unknown')).lower(), 0)
        try:
            fitz = int(row.get('fitzpatrick_skin_type', 2))
        except (ValueError, TypeError):
            fitz = 2

        meta = {
            'age': torch.tensor([age / 100.0], dtype=torch.float32),
            'sex': torch.tensor(sex_idx, dtype=torch.long),
            'site': torch.tensor(site_idx, dtype=torch.long),
            'fitzpatrick': torch.tensor(max(0, min(fitz - 1, 5)), dtype=torch.long)
        }
        try:
            target = int(row.get('target', 0))
        except (ValueError, TypeError):
            target = 0

        return image, meta, torch.tensor(target, dtype=torch.long)


@torch.no_grad()
def evaluate_model():
    weights_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'weights', 'best_fusion_model.pth')
    weights_path = os.path.abspath(weights_path)
    if not os.path.exists(weights_path):
        print(f"❌ Weights not found at {weights_path}")
        return

    device = torch.device(
        'mps' if torch.backends.mps.is_available()
        else 'cuda' if torch.cuda.is_available()
        else 'cpu'
    )
    print(f"💻 Device: {device}")

    # 1. Load Model
    print("🚀 Loading DualStreamFusionEngine...")
    model = DualStreamFusionEngine(num_classes=2, embed_dim=1024, device=device).to(device)
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    state_dict = ckpt.get('model_state_dict', ckpt)
    model.load_state_dict(state_dict)
    model.eval()
    print("✅ Weights loaded!")

    # 2. Get ISIC 2024
    print("\n📥 Downloading/Locating ISIC 2024...")
    try:
        isic_2024_path = kagglehub.competition_download('isic-2024-challenge')
    except Exception as e:
        print(f"❌ Kaggle Auth Error: {e}")
        print("Set KAGGLE_USERNAME and KAGGLE_KEY env vars.")
        return

    csv_24 = glob.glob(os.path.join(isic_2024_path, '**', 'train-metadata.csv'), recursive=True)
    hdf5_24 = glob.glob(os.path.join(isic_2024_path, '**', 'train-image.hdf5'), recursive=True)
    if not hdf5_24:
        hdf5_24 = glob.glob(os.path.join(isic_2024_path, '**', 'train-image.h5'), recursive=True)

    if not csv_24 or not hdf5_24:
        print("❌ Could not find CSV or HDF5 in ISIC 2024 dataset.")
        return
    csv_24, hdf5_24 = csv_24[0], hdf5_24[0]

    # 3. Build OOD Test Set
    df24 = pd.read_csv(csv_24, low_memory=False)
    pos = df24[df24['target'] == 1]
    neg = df24[df24['target'] == 0].sample(
        n=min(len(df24[df24['target'] == 0]), max(len(pos) * 5, 3000)),
        random_state=42
    )
    df_ood = pd.concat([pos, neg]).sample(frac=1.0, random_state=42)
    print(f"📊 OOD Set: {len(df_ood):,} images (Pos: {len(pos):,})")

    dataset = ISIC2024HDF5Dataset(df_ood, hdf5_24)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)

    # 4. Inference
    all_probs, all_targets = [], []
    print("\n⚡ Running inference...")
    for images, meta, targets in tqdm(loader, desc="Benchmarking"):
        images = images.to(device)
        meta = {k: v.to(device) for k, v in meta.items()}
        logits, _ = model(images, meta)
        probs = torch.softmax(logits.float(), dim=1)[:, 1]
        all_probs.extend(probs.cpu().numpy())
        all_targets.extend(targets.numpy())

    p, t = np.array(all_probs), np.array(all_targets)
    preds = (p > 0.5).astype(int)
    acc = accuracy_score(t, preds)
    f1 = f1_score(t, preds, average='macro')
    try:
        auroc = roc_auc_score(t, p)
    except ValueError:
        auroc = 0.5

    print(f"\n{'=' * 50}")
    print("🏆 BENCHMARK RESULTS (ISIC 2024 OOD)")
    print(f"{'=' * 50}")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  F1 Score: {f1:.4f}")
    print(f"  AUROC:    {auroc:.4f}")
    print(f"{'=' * 50}")


if __name__ == '__main__':
    evaluate_model()
