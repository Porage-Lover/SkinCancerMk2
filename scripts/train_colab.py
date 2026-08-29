"""
MAGNUM OPUS - Production Training Script for Google Colab (A100/V100)
=====================================================================
Upload this script to Colab and run it. It will:
1. Install dependencies
2. Upload your dataset from Google Drive
3. Train DualStreamFusionEngine at full power (518x518, full dataset, unfrozen backbone)
4. Save the best model checkpoint to Google Drive

INSTRUCTIONS:
1. Upload your ISIC datasets to Google Drive under: MyDrive/SkinCancerMk2/data/
2. Open a new Colab notebook, set Runtime -> GPU (A100 or V100)
3. Paste each section below into separate cells and run them in order
"""

# ============================================================================
# CELL 1: SETUP & INSTALLATION
# ============================================================================
# !pip install -q torch torchvision timm scikit-learn pandas pillow tqdm

# from google.colab import drive
# drive.mount('/content/drive')

# ============================================================================
# CELL 2: PASTE EVERYTHING BELOW INTO A SINGLE COLAB CELL
# ============================================================================

import os
import sys
import gc
import time
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler
from torchvision import transforms
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from tqdm.auto import tqdm
import timm

# ============================================================================
# CONFIG
# ============================================================================
class Config:
    # Paths (Google Drive mounted at /content/drive)
    DRIVE_BASE = "/content/drive/MyDrive/SkinCancerMk2"
    DATA_DIR = f"{DRIVE_BASE}/data"
    ISIC_2019_DIR = f"{DATA_DIR}/ISIC_2019_Dataset"
    ISIC_2020_DIR = f"{DATA_DIR}/ISIC_2020_Dataset"
    ISIC_2024_DIR = f"{DATA_DIR}/ISIC_2024_Dataset"
    WEIGHTS_DIR = f"{DATA_DIR}/weights"

    # Training Hyperparameters
    IMG_SIZE = 518           # Native DINOv2 resolution (no interpolation needed!)
    BATCH_SIZE = 16          # A100 80GB can handle 16 at 518x518
    NUM_WORKERS = 4          # Multi-threaded data loading
    EPOCHS = 30
    LR_BACKBONE = 1e-5       # Lower LR for pretrained backbone
    LR_HEAD = 3e-4           # Higher LR for fusion/classification heads
    WEIGHT_DECAY = 0.01
    FOCAL_ALPHA = 0.75       # Weighted Focal Loss alpha
    FOCAL_GAMMA = 2.0
    UNFREEZE_LAST_N = 4     # Unfreeze last N DINOv2 transformer blocks
    GRAD_ACCUM_STEPS = 2     # Effective batch size = 16 * 2 = 32
    USE_AMP = True           # Mixed precision (fp16) for speed
    SEED = 42

    # Device
    DEVICE = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available()
                          else "cpu")

def seed_everything(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# ============================================================================
# MODEL ARCHITECTURE (Identical to backend/models/dual_stream.py)
# ============================================================================
class FTTransformer(nn.Module):
    def __init__(self, embed_dim=1024, num_categories=None):
        super().__init__()
        self.embed_dim = embed_dim
        if num_categories is None:
            num_categories = {'sex': 2, 'site': 10, 'fitzpatrick': 6}
        self.age_mlp = nn.Sequential(
            nn.Linear(1, 128), nn.ReLU(), nn.Linear(128, embed_dim)
        )
        self.sex_embed = nn.Embedding(num_categories['sex'], embed_dim)
        self.site_embed = nn.Embedding(num_categories['site'], embed_dim)
        self.fitzpatrick_embed = nn.Embedding(num_categories['fitzpatrick'], embed_dim)

    def forward(self, age, sex, site, fitzpatrick):
        age_t = self.age_mlp(age.view(-1, 1))
        sex_t = self.sex_embed(sex)
        site_t = self.site_embed(site)
        fitz_t = self.fitzpatrick_embed(fitzpatrick)
        return torch.stack([age_t, sex_t, site_t, fitz_t], dim=1)


class DualStreamFusionEngine(nn.Module):
    def __init__(self, num_classes=2, embed_dim=1024, device="cpu"):
        super().__init__()
        self.device = device
        self.embed_dim = embed_dim

        self.dinov2 = timm.create_model(
            'vit_large_patch14_dinov2.lvd142m', pretrained=True, dynamic_img_size=True
        )
        self.dinov2.reset_classifier(0)

        self.tabular_stream = FTTransformer(embed_dim=self.embed_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=self.embed_dim, num_heads=16, batch_first=True, dropout=0.1
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Dropout(0.3),
            nn.Linear(self.embed_dim, 512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )

    def forward_vision(self, images):
        x = self.dinov2.patch_embed(images)
        x = self.dinov2._pos_embed(x)
        x = self.dinov2.norm_pre(x)
        x = self.dinov2.blocks(x)
        x = self.dinov2.norm(x)
        return x

    def forward(self, images, metadata):
        vision_tokens = self.forward_vision(images)
        cls_token = vision_tokens[:, 0:1, :]
        patch_tokens = vision_tokens[:, 1:, :]

        tabular_tokens = self.tabular_stream(
            age=metadata['age'], sex=metadata['sex'],
            site=metadata['site'], fitzpatrick=metadata['fitzpatrick']
        )

        attn_output, attn_weights = self.cross_attn(
            query=tabular_tokens, key=patch_tokens, value=patch_tokens
        )

        pooled_tabular = attn_output.mean(dim=1)
        fused_features = cls_token.squeeze(1) + pooled_tabular
        logits = self.classifier(fused_features)
        return logits, attn_weights


class WeightedFocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


# ============================================================================
# DATASET (Production-grade with heavy augmentation)
# ============================================================================
class SkinCancerMultimodalDataset(Dataset):
    def __init__(self, dataframe, is_train=True, img_size=518):
        self.data_frame = dataframe.reset_index(drop=True)
        self.is_train = is_train

        if is_train:
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(30),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
                transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                transforms.RandomErasing(p=0.1),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

        self.sex_map = {'male': 0, 'female': 1}
        self.site_map = {
            'anterior torso': 1, 'head/neck': 2, 'lateral torso': 3,
            'lower extremity': 4, 'oral/genital': 5, 'palms/soles': 6,
            'posterior torso': 7, 'torso': 8, 'upper extremity': 9
        }

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        row = self.data_frame.iloc[idx]

        img_path = str(row.get('image_path', ''))
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception:
            image = Image.new('RGB', (518, 518), (0, 0, 0))
        image = self.transform(image)

        age = row.get('age_approx', 45.0)
        age = float(age) if not pd.isna(age) else 45.0
        age_tensor = torch.tensor([age / 100.0], dtype=torch.float32)

        sex_str = str(row.get('sex', 'unknown')).lower()
        sex_idx = self.sex_map.get(sex_str, 0)

        site_str = str(row.get('anatom_site_general_challenge', 'unknown')).lower()
        site_idx = self.site_map.get(site_str, 0)

        fitz = row.get('fitzpatrick_skin_type', 2)
        try:
            fitz = int(fitz)
        except (ValueError, TypeError):
            fitz = 2
        fitz_idx = max(0, min(fitz - 1, 5))

        metadata = {
            'age': age_tensor,
            'sex': torch.tensor(sex_idx, dtype=torch.long),
            'site': torch.tensor(site_idx, dtype=torch.long),
            'fitzpatrick': torch.tensor(fitz_idx, dtype=torch.long)
        }

        target = row.get('target', 0)
        try:
            target = int(target)
        except (ValueError, TypeError):
            target = 0
        target = torch.tensor(target, dtype=torch.long)

        return image, metadata, target


# ============================================================================
# DATA PREPARATION (Build train/val splits from ISIC 2019+2020 / 2024)
# ============================================================================
def find_images(base_dir):
    img_map = {}
    for root, _, files in os.walk(base_dir):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                img_name = os.path.splitext(file)[0]
                img_map[img_name] = os.path.join(root, file)
    return img_map


def prepare_splits(cfg):
    print("=" * 60)
    print("PREPARING DATASET SPLITS")
    print("=" * 60)

    # ISIC 2019
    print("Mapping ISIC 2019...")
    img_map_19 = find_images(cfg.ISIC_2019_DIR)
    df19_meta = pd.read_csv(f"{cfg.ISIC_2019_DIR}/ISIC_2019_Training_Metadata.csv")
    df19_gt = pd.read_csv(f"{cfg.ISIC_2019_DIR}/ISIC_2019_Training_GroundTruth.csv")
    df19 = pd.merge(df19_meta, df19_gt, on='image')

    rows_19 = []
    for _, row in tqdm(df19.iterrows(), total=len(df19), desc="ISIC 2019"):
        img_name = row['image']
        if img_name in img_map_19:
            rows_19.append({
                'image_path': img_map_19[img_name],
                'target': int(row['MEL']),
                'age_approx': row.get('age_approx', 45.0),
                'sex': row.get('sex', 'unknown'),
                'anatom_site_general_challenge': row.get('anatom_site_general_challenge', 'unknown')
            })
    print(f"  -> {len(rows_19)} images matched")

    # ISIC 2020
    print("Mapping ISIC 2020...")
    img_map_20 = find_images(cfg.ISIC_2020_DIR)
    df20 = pd.read_csv(f"{cfg.ISIC_2020_DIR}/ISIC_2020_Train_Metadata.csv")

    rows_20 = []
    for _, row in tqdm(df20.iterrows(), total=len(df20), desc="ISIC 2020"):
        img_name = row['image_name']
        if img_name in img_map_20:
            rows_20.append({
                'image_path': img_map_20[img_name],
                'target': int(row['target']),
                'age_approx': row.get('age_approx', 45.0),
                'sex': row.get('sex', 'unknown'),
                'anatom_site_general_challenge': row.get('anatom_site_general_challenge', 'unknown')
            })
    print(f"  -> {len(rows_20)} images matched")

    # ISIC 2024 (Validation / OOD Benchmark)
    print("Mapping ISIC 2024...")
    img_map_24 = find_images(f"{cfg.ISIC_2024_DIR}/train-image")
    df24 = pd.read_csv(f"{cfg.ISIC_2024_DIR}/train-metadata.csv", low_memory=False)

    rows_24 = []
    for _, row in tqdm(df24.iterrows(), total=len(df24), desc="ISIC 2024"):
        img_name = row['isic_id']
        if img_name in img_map_24:
            rows_24.append({
                'image_path': img_map_24[img_name],
                'target': int(row['target']),
                'age_approx': row.get('age_approx', 45.0),
                'sex': row.get('sex', 'unknown'),
                'anatom_site_general_challenge': row.get('anatom_site_general_challenge', 'unknown')
            })
    print(f"  -> {len(rows_24)} images matched")

    # Build DataFrames
    df_train = pd.DataFrame(rows_19 + rows_20)
    df_val = pd.DataFrame(rows_24)

    # Balance training set: Use ALL positive cases, oversample if needed
    pos_train = df_train[df_train['target'] == 1]
    neg_train = df_train[df_train['target'] == 0]

    # Use all positives + equal number of negatives (1:1 balance)
    neg_sampled = neg_train.sample(n=min(len(neg_train), len(pos_train) * 3), random_state=cfg.SEED)
    df_train_balanced = pd.concat([pos_train, neg_sampled]).sample(frac=1.0, random_state=cfg.SEED)

    # Validation: stratified subsample (keep all positives, sample negatives 1:4)
    pos_val = df_val[df_val['target'] == 1]
    neg_val = df_val[df_val['target'] == 0].sample(
        n=min(len(df_val[df_val['target'] == 0]), max(len(pos_val) * 4, 2000)),
        random_state=cfg.SEED
    )
    df_val_balanced = pd.concat([pos_val, neg_val]).sample(frac=1.0, random_state=cfg.SEED)

    print(f"\nFinal Train: {len(df_train_balanced)} (Pos: {df_train_balanced['target'].sum()}, "
          f"Neg: {len(df_train_balanced) - df_train_balanced['target'].sum()})")
    print(f"Final Val:   {len(df_val_balanced)} (Pos: {df_val_balanced['target'].sum()}, "
          f"Neg: {len(df_val_balanced) - df_val_balanced['target'].sum()})")

    return df_train_balanced, df_val_balanced


# ============================================================================
# TRAINING ENGINE
# ============================================================================
def train_one_epoch(model, loader, criterion, optimizer, scaler, device, cfg):
    model.train()
    running_loss = 0.0
    optimizer.zero_grad()

    pbar = tqdm(loader, desc="Training", leave=False)
    for batch_idx, (images, metadata, targets) in enumerate(pbar):
        images = images.to(device, non_blocking=True)
        metadata = {k: v.to(device, non_blocking=True) for k, v in metadata.items()}
        targets = targets.to(device, non_blocking=True)

        with autocast('cuda', enabled=cfg.USE_AMP and device.type == 'cuda'):
            logits, _ = model(images, metadata)
            loss = criterion(logits, targets) / cfg.GRAD_ACCUM_STEPS

        scaler.scale(loss).backward()

        if (batch_idx + 1) % cfg.GRAD_ACCUM_STEPS == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        running_loss += loss.item() * cfg.GRAD_ACCUM_STEPS
        pbar.set_postfix({'loss': f'{loss.item() * cfg.GRAD_ACCUM_STEPS:.4f}'})

    return running_loss / len(loader)


@torch.no_grad()
def validate(model, loader, device, cfg):
    model.eval()
    all_preds, all_targets, all_probs = [], [], []

    pbar = tqdm(loader, desc="Validating", leave=False)
    for images, metadata, targets in pbar:
        images = images.to(device, non_blocking=True)
        metadata = {k: v.to(device, non_blocking=True) for k, v in metadata.items()}

        with autocast('cuda', enabled=cfg.USE_AMP and device.type == 'cuda'):
            logits, _ = model(images, metadata)

        probs = torch.softmax(logits.float(), dim=1)[:, 1]
        preds = torch.argmax(logits, dim=1)

        all_probs.extend(probs.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
        all_targets.extend(targets.cpu().numpy())

    acc = accuracy_score(all_targets, all_preds)
    f1 = f1_score(all_targets, all_preds, average='macro')
    try:
        auroc = roc_auc_score(all_targets, all_probs)
    except ValueError:
        auroc = 0.5

    return {'accuracy': acc, 'f1': f1, 'auroc': auroc}


# ============================================================================
# MAIN
# ============================================================================
def main():
    cfg = Config()
    seed_everything(cfg.SEED)

    print(f"Device: {cfg.DEVICE}")
    print(f"Image Size: {cfg.IMG_SIZE}")
    print(f"Batch Size: {cfg.BATCH_SIZE} x {cfg.GRAD_ACCUM_STEPS} accum = {cfg.BATCH_SIZE * cfg.GRAD_ACCUM_STEPS} effective")
    print(f"Epochs: {cfg.EPOCHS}")
    print(f"Unfreezing last {cfg.UNFREEZE_LAST_N} DINOv2 blocks")
    print()

    # 1. Prepare Data
    df_train, df_val = prepare_splits(cfg)

    train_dataset = SkinCancerMultimodalDataset(df_train, is_train=True, img_size=cfg.IMG_SIZE)
    val_dataset = SkinCancerMultimodalDataset(df_val, is_train=False, img_size=cfg.IMG_SIZE)

    train_loader = DataLoader(
        train_dataset, batch_size=cfg.BATCH_SIZE, shuffle=True,
        num_workers=cfg.NUM_WORKERS, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=cfg.BATCH_SIZE, shuffle=False,
        num_workers=cfg.NUM_WORKERS, pin_memory=True
    )

    # 2. Build Model
    model = DualStreamFusionEngine(num_classes=2, embed_dim=1024, device=cfg.DEVICE)
    model.to(cfg.DEVICE)

    # 3. Parameter Freezing: Freeze all DINOv2, then unfreeze last N blocks
    print("Freezing DINOv2 backbone...")
    for param in model.dinov2.parameters():
        param.requires_grad = False

    print(f"Unfreezing last {cfg.UNFREEZE_LAST_N} DINOv2 transformer blocks...")
    total_blocks = len(model.dinov2.blocks)
    for block in model.dinov2.blocks[total_blocks - cfg.UNFREEZE_LAST_N:]:
        for param in block.parameters():
            param.requires_grad = True
    # Also unfreeze the final norm
    for param in model.dinov2.norm.parameters():
        param.requires_grad = True

    # Count trainable parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total Parameters:     {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,} ({trainable_params/total_params*100:.1f}%)")
    print()

    # 4. Differential Learning Rates
    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if 'dinov2' in name:
            backbone_params.append(param)
        else:
            head_params.append(param)

    optimizer = optim.AdamW([
        {'params': backbone_params, 'lr': cfg.LR_BACKBONE},
        {'params': head_params, 'lr': cfg.LR_HEAD},
    ], weight_decay=cfg.WEIGHT_DECAY)

    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    criterion = WeightedFocalLoss(alpha=cfg.FOCAL_ALPHA, gamma=cfg.FOCAL_GAMMA)
    scaler = GradScaler(enabled=cfg.USE_AMP and cfg.DEVICE.type == 'cuda')

    # 5. Training Loop
    os.makedirs(cfg.WEIGHTS_DIR, exist_ok=True)
    best_auroc = 0.0

    print("=" * 60)
    print("STARTING TRAINING")
    print("=" * 60)

    for epoch in range(cfg.EPOCHS):
        t0 = time.time()

        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, cfg.DEVICE, cfg)
        metrics = validate(model, val_loader, cfg.DEVICE, cfg)
        scheduler.step()

        elapsed = time.time() - t0
        current_lr_bb = optimizer.param_groups[0]['lr']
        current_lr_hd = optimizer.param_groups[1]['lr']

        print(f"Epoch {epoch+1:02d}/{cfg.EPOCHS} | "
              f"Loss: {train_loss:.4f} | "
              f"Acc: {metrics['accuracy']:.4f} | "
              f"F1: {metrics['f1']:.4f} | "
              f"AUROC: {metrics['auroc']:.4f} | "
              f"LR(bb): {current_lr_bb:.2e} | "
              f"LR(hd): {current_lr_hd:.2e} | "
              f"Time: {elapsed:.0f}s")

        if metrics['auroc'] > best_auroc:
            best_auroc = metrics['auroc']
            save_path = f"{cfg.WEIGHTS_DIR}/best_fusion_model.pth"
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_auroc': best_auroc,
                'metrics': metrics,
                'config': {
                    'img_size': cfg.IMG_SIZE,
                    'unfreeze_last_n': cfg.UNFREEZE_LAST_N,
                    'batch_size': cfg.BATCH_SIZE,
                    'lr_backbone': cfg.LR_BACKBONE,
                    'lr_head': cfg.LR_HEAD,
                }
            }, save_path)
            print(f"  --> NEW BEST! Saved with AUROC: {best_auroc:.4f}")

    print()
    print("=" * 60)
    print(f"TRAINING COMPLETE. Best AUROC: {best_auroc:.4f}")
    print(f"Weights saved to: {cfg.WEIGHTS_DIR}/best_fusion_model.pth")
    print("=" * 60)


if __name__ == "__main__":
    main()
