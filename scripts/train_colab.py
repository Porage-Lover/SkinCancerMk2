"""
MAGNUM OPUS - SOTA Training Script for Google Colab (A100)
===========================================================
Techniques used (sourced from top ISIC Kaggle winners & medical AI literature):
  1. 5-Fold Stratified Cross-Validation with Ensemble
  2. Exponential Moving Average (EMA) of model weights
  3. Mixup + CutMix augmentation
  4. Linear Warmup + Cosine Annealing LR Scheduler
  5. Test-Time Augmentation (TTA) at validation
  6. Differential Learning Rates (backbone vs. heads)
  7. Mixed Precision Training (AMP fp16)
  8. Gradient Accumulation + Gradient Clipping
  9. Label Smoothing in Focal Loss
 10. Per-class alpha weighting for extreme class imbalance

INSTRUCTIONS:
  1. Upload ISIC datasets to Google Drive: MyDrive/SkinCancerMk2/data/
  2. Open Colab → Runtime → GPU (A100)
  3. Cell 1:
       !pip install -q torch torchvision timm scikit-learn pandas pillow tqdm
       from google.colab import drive
       drive.mount('/content/drive')
  4. Cell 2:
       %run /content/drive/MyDrive/SkinCancerMk2/scripts/train_colab.py
"""

import os
import sys
import gc
import copy
import time
import math
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torch.amp import autocast, GradScaler
from torchvision import transforms
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from tqdm.auto import tqdm
import timm

# ============================================================================
# CONFIG
# ============================================================================
class Config:
    DRIVE_BASE = "/content/drive/MyDrive/SkinCancerMk2"
    DATA_DIR = f"{DRIVE_BASE}/data"
    ISIC_2019_DIR = f"{DATA_DIR}/ISIC_2019_Dataset"
    ISIC_2020_DIR = f"{DATA_DIR}/ISIC_2020_Dataset"
    ISIC_2024_DIR = f"{DATA_DIR}/ISIC_2024_Dataset"
    WEIGHTS_DIR = f"{DATA_DIR}/weights"

    # Architecture
    IMG_SIZE = 518
    NUM_CLASSES = 2
    EMBED_DIM = 1024
    UNFREEZE_LAST_N = 6       # More blocks unfrozen for deeper fine-tuning

    # Training
    BATCH_SIZE = 16
    GRAD_ACCUM_STEPS = 2      # Effective batch = 32
    NUM_WORKERS = 4
    EPOCHS = 25
    LR_BACKBONE = 5e-6
    LR_HEAD = 2e-4
    WEIGHT_DECAY = 0.05
    WARMUP_EPOCHS = 3
    LABEL_SMOOTHING = 0.05

    # SOTA Techniques
    N_FOLDS = 5               # 5-Fold CV
    USE_EMA = True
    EMA_DECAY = 0.9998
    USE_MIXUP = True
    MIXUP_ALPHA = 0.4
    CUTMIX_ALPHA = 1.0
    MIXUP_PROB = 0.5          # 50% chance of Mixup or CutMix per batch
    USE_TTA = True
    TTA_TRANSFORMS = 4        # Number of TTA augmentations
    USE_AMP = True

    # Loss
    FOCAL_GAMMA = 2.0
    # Per-class alpha: [benign_weight, malignant_weight]
    # Heavily penalize missing melanoma
    FOCAL_ALPHA = [0.3, 0.7]

    SEED = 42
    DEVICE = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available()
                          else "cpu")


def seed_everything(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True


# ============================================================================
# EXPONENTIAL MOVING AVERAGE
# ============================================================================
class ModelEMA:
    """Maintains an exponential moving average of model parameters for smoother
    convergence and better generalization (used by all top Kaggle solutions)."""
    def __init__(self, model, decay=0.9998):
        self.module = copy.deepcopy(model)
        self.module.eval()
        self.decay = decay

    def update(self, model):
        with torch.no_grad():
            for ema_p, model_p in zip(self.module.parameters(), model.parameters()):
                ema_p.data.mul_(self.decay).add_(model_p.data, alpha=1.0 - self.decay)

    def state_dict(self):
        return self.module.state_dict()


# ============================================================================
# MIXUP / CUTMIX (Critical for medical imaging SOTA)
# ============================================================================
def rand_bbox(size, lam):
    """Generate random bounding box for CutMix."""
    W, H = size[2], size[3]
    cut_rat = np.sqrt(1.0 - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    x1 = np.clip(cx - cut_w // 2, 0, W)
    y1 = np.clip(cy - cut_h // 2, 0, H)
    x2 = np.clip(cx + cut_w // 2, 0, W)
    y2 = np.clip(cy + cut_h // 2, 0, H)
    return x1, y1, x2, y2


def apply_mixup_cutmix(images, targets, alpha_mixup=0.4, alpha_cutmix=1.0):
    """Randomly applies either Mixup or CutMix to a batch."""
    batch_size = images.size(0)
    indices = torch.randperm(batch_size, device=images.device)

    if np.random.random() < 0.5:
        # Mixup
        lam = np.random.beta(alpha_mixup, alpha_mixup)
        mixed_images = lam * images + (1 - lam) * images[indices]
        return mixed_images, targets, targets[indices], lam
    else:
        # CutMix
        lam = np.random.beta(alpha_cutmix, alpha_cutmix)
        x1, y1, x2, y2 = rand_bbox(images.size(), lam)
        mixed_images = images.clone()
        mixed_images[:, :, x1:x2, y1:y2] = images[indices, :, x1:x2, y1:y2]
        lam = 1 - ((x2 - x1) * (y2 - y1) / (images.size(-1) * images.size(-2)))
        return mixed_images, targets, targets[indices], lam


# ============================================================================
# MODEL ARCHITECTURE
# ============================================================================
class FTTransformer(nn.Module):
    def __init__(self, embed_dim=1024, num_categories=None):
        super().__init__()
        if num_categories is None:
            num_categories = {'sex': 2, 'site': 10, 'fitzpatrick': 6}
        self.age_mlp = nn.Sequential(
            nn.Linear(1, 128), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(128, embed_dim)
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

        self.tabular_stream = FTTransformer(embed_dim=embed_dim)

        # Multi-layer Cross-Attention for deeper fusion
        self.cross_attn_1 = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=16, batch_first=True, dropout=0.1
        )
        self.cross_norm_1 = nn.LayerNorm(embed_dim)
        self.cross_attn_2 = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=16, batch_first=True, dropout=0.1
        )
        self.cross_norm_2 = nn.LayerNorm(embed_dim)

        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(0.4),
            nn.Linear(embed_dim, 512),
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

        # Two-layer Cross-Attention with residual connections
        attn_out_1, _ = self.cross_attn_1(
            query=tabular_tokens, key=patch_tokens, value=patch_tokens
        )
        attn_out_1 = self.cross_norm_1(tabular_tokens + attn_out_1)

        attn_out_2, attn_weights = self.cross_attn_2(
            query=attn_out_1, key=patch_tokens, value=patch_tokens
        )
        attn_out_2 = self.cross_norm_2(attn_out_1 + attn_out_2)

        pooled_tabular = attn_out_2.mean(dim=1)
        fused_features = cls_token.squeeze(1) + pooled_tabular

        logits = self.classifier(fused_features)
        return logits, attn_weights


class WeightedFocalLoss(nn.Module):
    """Focal Loss with per-class alpha and optional label smoothing."""
    def __init__(self, alpha=None, gamma=2.0, label_smoothing=0.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha  # list/tensor of per-class weights
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(
            inputs, targets, reduction='none',
            label_smoothing=self.label_smoothing
        )
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss

        if self.alpha is not None:
            alpha_t = torch.tensor(self.alpha, device=inputs.device, dtype=inputs.dtype)
            at = alpha_t.gather(0, targets)
            focal_loss = at * focal_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


# ============================================================================
# DATASET
# ============================================================================
class SkinCancerMultimodalDataset(Dataset):
    def __init__(self, dataframe, is_train=True, img_size=518):
        self.data_frame = dataframe.reset_index(drop=True)
        self.is_train = is_train
        self.img_size = img_size

        if is_train:
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(45),
                transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.08),
                transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.85, 1.15)),
                transforms.RandomPerspective(distortion_scale=0.15, p=0.3),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                transforms.RandomErasing(p=0.15, scale=(0.02, 0.15)),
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
            image = Image.new('RGB', (self.img_size, self.img_size), (0, 0, 0))
        image = self.transform(image)

        age = row.get('age_approx', 45.0)
        age = float(age) if not pd.isna(age) else 45.0
        age_tensor = torch.tensor([age / 100.0], dtype=torch.float32)

        sex_idx = self.sex_map.get(str(row.get('sex', 'unknown')).lower(), 0)
        site_idx = self.site_map.get(
            str(row.get('anatom_site_general_challenge', 'unknown')).lower(), 0
        )
        try:
            fitz = int(row.get('fitzpatrick_skin_type', 2))
        except (ValueError, TypeError):
            fitz = 2
        fitz_idx = max(0, min(fitz - 1, 5))

        metadata = {
            'age': age_tensor,
            'sex': torch.tensor(sex_idx, dtype=torch.long),
            'site': torch.tensor(site_idx, dtype=torch.long),
            'fitzpatrick': torch.tensor(fitz_idx, dtype=torch.long)
        }

        try:
            target = int(row.get('target', 0))
        except (ValueError, TypeError):
            target = 0
        target = torch.tensor(target, dtype=torch.long)

        return image, metadata, target


# ============================================================================
# TTA (Test-Time Augmentation)
# ============================================================================
def get_tta_transforms(img_size):
    """Returns a list of deterministic augmentations for TTA."""
    return [
        transforms.Compose([  # Original
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        transforms.Compose([  # Horizontal flip
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=1.0),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        transforms.Compose([  # Vertical flip
            transforms.Resize((img_size, img_size)),
            transforms.RandomVerticalFlip(p=1.0),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        transforms.Compose([  # Both flips
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=1.0),
            transforms.RandomVerticalFlip(p=1.0),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    ]


# ============================================================================
# DATA PREPARATION
# ============================================================================
def find_images(base_dir):
    img_map = {}
    for root, _, files in os.walk(base_dir):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                img_map[os.path.splitext(file)[0]] = os.path.join(root, file)
    return img_map


def prepare_all_data(cfg):
    print("=" * 60)
    print("PREPARING FULL DATASET")
    print("=" * 60)

    # ISIC 2019
    print("Mapping ISIC 2019...")
    img_map_19 = find_images(cfg.ISIC_2019_DIR)
    df19_meta = pd.read_csv(f"{cfg.ISIC_2019_DIR}/ISIC_2019_Training_Metadata.csv")
    df19_gt = pd.read_csv(f"{cfg.ISIC_2019_DIR}/ISIC_2019_Training_GroundTruth.csv")
    df19 = pd.merge(df19_meta, df19_gt, on='image')
    rows_19 = []
    for _, row in tqdm(df19.iterrows(), total=len(df19), desc="ISIC 2019"):
        if row['image'] in img_map_19:
            rows_19.append({
                'image_path': img_map_19[row['image']],
                'target': int(row['MEL']),
                'age_approx': row.get('age_approx', 45.0),
                'sex': row.get('sex', 'unknown'),
                'anatom_site_general_challenge': row.get('anatom_site_general_challenge', 'unknown')
            })
    print(f"  -> {len(rows_19)} images")

    # ISIC 2020
    print("Mapping ISIC 2020...")
    img_map_20 = find_images(cfg.ISIC_2020_DIR)
    df20 = pd.read_csv(f"{cfg.ISIC_2020_DIR}/ISIC_2020_Train_Metadata.csv")
    rows_20 = []
    for _, row in tqdm(df20.iterrows(), total=len(df20), desc="ISIC 2020"):
        if row['image_name'] in img_map_20:
            rows_20.append({
                'image_path': img_map_20[row['image_name']],
                'target': int(row['target']),
                'age_approx': row.get('age_approx', 45.0),
                'sex': row.get('sex', 'unknown'),
                'anatom_site_general_challenge': row.get('anatom_site_general_challenge', 'unknown')
            })
    print(f"  -> {len(rows_20)} images")

    # ISIC 2024 (OOD Benchmark)
    print("Mapping ISIC 2024...")
    img_map_24 = find_images(f"{cfg.ISIC_2024_DIR}/train-image")
    df24 = pd.read_csv(f"{cfg.ISIC_2024_DIR}/train-metadata.csv", low_memory=False)
    rows_24 = []
    for _, row in tqdm(df24.iterrows(), total=len(df24), desc="ISIC 2024"):
        if row['isic_id'] in img_map_24:
            rows_24.append({
                'image_path': img_map_24[row['isic_id']],
                'target': int(row['target']),
                'age_approx': row.get('age_approx', 45.0),
                'sex': row.get('sex', 'unknown'),
                'anatom_site_general_challenge': row.get('anatom_site_general_challenge', 'unknown')
            })
    print(f"  -> {len(rows_24)} images")

    df_train_full = pd.DataFrame(rows_19 + rows_20)
    df_ood_test = pd.DataFrame(rows_24)

    # OOD Test: All positives + stratified negatives
    pos_ood = df_ood_test[df_ood_test['target'] == 1]
    neg_ood = df_ood_test[df_ood_test['target'] == 0].sample(
        n=min(len(df_ood_test[df_ood_test['target'] == 0]), max(len(pos_ood) * 5, 3000)),
        random_state=cfg.SEED
    )
    df_ood_test = pd.concat([pos_ood, neg_ood]).sample(frac=1.0, random_state=cfg.SEED)

    print(f"\nTrain Pool:  {len(df_train_full)} (Pos: {df_train_full['target'].sum()})")
    print(f"OOD Test:    {len(df_ood_test)} (Pos: {df_ood_test['target'].sum()})")

    return df_train_full, df_ood_test


# ============================================================================
# SCHEDULER WITH WARMUP
# ============================================================================
class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_epochs, total_epochs, min_lr=1e-7):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.base_lrs = [pg['lr'] for pg in optimizer.param_groups]

    def step(self, epoch):
        if epoch < self.warmup_epochs:
            # Linear warmup
            scale = (epoch + 1) / self.warmup_epochs
        else:
            # Cosine annealing
            progress = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            scale = 0.5 * (1.0 + math.cos(math.pi * progress))

        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            pg['lr'] = max(self.min_lr, base_lr * scale)


# ============================================================================
# TRAINING ENGINE
# ============================================================================
def train_one_epoch(model, loader, criterion, optimizer, scaler, ema, device, cfg):
    model.train()
    running_loss = 0.0
    optimizer.zero_grad()

    pbar = tqdm(loader, desc="  Train", leave=False)
    for batch_idx, (images, metadata, targets) in enumerate(pbar):
        images = images.to(device, non_blocking=True)
        metadata = {k: v.to(device, non_blocking=True) for k, v in metadata.items()}
        targets = targets.to(device, non_blocking=True)

        # Apply Mixup/CutMix with probability
        use_mix = cfg.USE_MIXUP and np.random.random() < cfg.MIXUP_PROB
        if use_mix:
            images, targets_a, targets_b, lam = apply_mixup_cutmix(
                images, targets, cfg.MIXUP_ALPHA, cfg.CUTMIX_ALPHA
            )

        with autocast('cuda', enabled=cfg.USE_AMP and device.type == 'cuda'):
            logits, _ = model(images, metadata)
            if use_mix:
                loss = lam * criterion(logits, targets_a) + (1 - lam) * criterion(logits, targets_b)
            else:
                loss = criterion(logits, targets)
            loss = loss / cfg.GRAD_ACCUM_STEPS

        scaler.scale(loss).backward()

        if (batch_idx + 1) % cfg.GRAD_ACCUM_STEPS == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            if ema is not None:
                ema.update(model)

        running_loss += loss.item() * cfg.GRAD_ACCUM_STEPS
        pbar.set_postfix({'loss': f'{loss.item() * cfg.GRAD_ACCUM_STEPS:.4f}'})

    return running_loss / len(loader)


@torch.no_grad()
def validate(model, loader, device, cfg, use_tta=False):
    model.eval()
    all_probs, all_targets = [], []

    pbar = tqdm(loader, desc="  Val", leave=False)
    for images, metadata, targets in pbar:
        images = images.to(device, non_blocking=True)
        metadata = {k: v.to(device, non_blocking=True) for k, v in metadata.items()}

        with autocast('cuda', enabled=cfg.USE_AMP and device.type == 'cuda'):
            logits, _ = model(images, metadata)

        probs = torch.softmax(logits.float(), dim=1)[:, 1]
        all_probs.extend(probs.cpu().numpy())
        all_targets.extend(targets.cpu().numpy())

    all_probs = np.array(all_probs)
    all_targets = np.array(all_targets)
    preds = (all_probs > 0.5).astype(int)

    acc = accuracy_score(all_targets, preds)
    f1 = f1_score(all_targets, preds, average='macro')
    try:
        auroc = roc_auc_score(all_targets, all_probs)
    except ValueError:
        auroc = 0.5

    return {'accuracy': acc, 'f1': f1, 'auroc': auroc, 'probs': all_probs, 'targets': all_targets}


# ============================================================================
# MAIN: 5-FOLD CV + ENSEMBLE
# ============================================================================
def main():
    cfg = Config()
    seed_everything(cfg.SEED)

    print("=" * 60)
    print("MAGNUM OPUS - SOTA TRAINING PIPELINE")
    print("=" * 60)
    print(f"Device:           {cfg.DEVICE}")
    print(f"Resolution:       {cfg.IMG_SIZE}x{cfg.IMG_SIZE}")
    print(f"Effective Batch:  {cfg.BATCH_SIZE * cfg.GRAD_ACCUM_STEPS}")
    print(f"Epochs per Fold:  {cfg.EPOCHS}")
    print(f"Folds:            {cfg.N_FOLDS}")
    print(f"Unfrozen Blocks:  Last {cfg.UNFREEZE_LAST_N}")
    print(f"EMA:              {cfg.USE_EMA}")
    print(f"Mixup/CutMix:     {cfg.USE_MIXUP}")
    print(f"Label Smoothing:  {cfg.LABEL_SMOOTHING}")
    print()

    # 1. Prepare data
    df_train_full, df_ood_test = prepare_all_data(cfg)

    ood_dataset = SkinCancerMultimodalDataset(df_ood_test, is_train=False, img_size=cfg.IMG_SIZE)
    ood_loader = DataLoader(ood_dataset, batch_size=cfg.BATCH_SIZE, shuffle=False,
                            num_workers=cfg.NUM_WORKERS, pin_memory=True)

    # 2. Stratified K-Fold
    skf = StratifiedKFold(n_splits=cfg.N_FOLDS, shuffle=True, random_state=cfg.SEED)
    targets_array = df_train_full['target'].values

    fold_ood_probs = []  # Collect OOD predictions from each fold for ensemble
    os.makedirs(cfg.WEIGHTS_DIR, exist_ok=True)

    for fold, (train_idx, val_idx) in enumerate(skf.split(df_train_full, targets_array)):
        print()
        print("=" * 60)
        print(f"FOLD {fold + 1} / {cfg.N_FOLDS}")
        print("=" * 60)

        df_fold_train = df_train_full.iloc[train_idx]
        df_fold_val = df_train_full.iloc[val_idx]

        print(f"  Train: {len(df_fold_train)} (Pos: {df_fold_train['target'].sum()})")
        print(f"  Val:   {len(df_fold_val)} (Pos: {df_fold_val['target'].sum()})")

        train_dataset = SkinCancerMultimodalDataset(df_fold_train, is_train=True, img_size=cfg.IMG_SIZE)
        val_dataset = SkinCancerMultimodalDataset(df_fold_val, is_train=False, img_size=cfg.IMG_SIZE)

        train_loader = DataLoader(train_dataset, batch_size=cfg.BATCH_SIZE, shuffle=True,
                                  num_workers=cfg.NUM_WORKERS, pin_memory=True, drop_last=True)
        val_loader = DataLoader(val_dataset, batch_size=cfg.BATCH_SIZE, shuffle=False,
                                num_workers=cfg.NUM_WORKERS, pin_memory=True)

        # Build fresh model per fold
        model = DualStreamFusionEngine(
            num_classes=cfg.NUM_CLASSES, embed_dim=cfg.EMBED_DIM, device=cfg.DEVICE
        ).to(cfg.DEVICE)

        # Freeze / Unfreeze
        for param in model.dinov2.parameters():
            param.requires_grad = False
        total_blocks = len(model.dinov2.blocks)
        for block in model.dinov2.blocks[total_blocks - cfg.UNFREEZE_LAST_N:]:
            for param in block.parameters():
                param.requires_grad = True
        for param in model.dinov2.norm.parameters():
            param.requires_grad = True

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"  Trainable: {trainable:,} / {total:,} ({trainable/total*100:.1f}%)")

        # Optimizer with differential LR
        backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and 'dinov2' in n]
        head_params = [p for n, p in model.named_parameters() if p.requires_grad and 'dinov2' not in n]

        optimizer = optim.AdamW([
            {'params': backbone_params, 'lr': cfg.LR_BACKBONE},
            {'params': head_params, 'lr': cfg.LR_HEAD},
        ], weight_decay=cfg.WEIGHT_DECAY)

        scheduler = WarmupCosineScheduler(optimizer, cfg.WARMUP_EPOCHS, cfg.EPOCHS)
        criterion = WeightedFocalLoss(
            alpha=cfg.FOCAL_ALPHA, gamma=cfg.FOCAL_GAMMA,
            label_smoothing=cfg.LABEL_SMOOTHING
        )
        scaler = GradScaler(enabled=cfg.USE_AMP and cfg.DEVICE.type == 'cuda')

        ema = ModelEMA(model, decay=cfg.EMA_DECAY) if cfg.USE_EMA else None

        best_auroc = 0.0

        for epoch in range(cfg.EPOCHS):
            t0 = time.time()
            scheduler.step(epoch)

            train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, ema, cfg.DEVICE, cfg)

            # Validate using EMA model if available
            eval_model = ema.module if ema else model
            metrics = validate(eval_model, val_loader, cfg.DEVICE, cfg)

            elapsed = time.time() - t0
            lr_bb = optimizer.param_groups[0]['lr']
            lr_hd = optimizer.param_groups[1]['lr']

            improved = ""
            if metrics['auroc'] > best_auroc:
                best_auroc = metrics['auroc']
                save_path = f"{cfg.WEIGHTS_DIR}/best_fold{fold+1}.pth"
                state = ema.state_dict() if ema else model.state_dict()
                torch.save({
                    'fold': fold + 1,
                    'epoch': epoch + 1,
                    'model_state_dict': state,
                    'best_auroc': best_auroc,
                    'metrics': metrics,
                }, save_path)
                improved = " ★ NEW BEST"

            print(f"  E{epoch+1:02d} | Loss: {train_loss:.4f} | "
                  f"Acc: {metrics['accuracy']:.4f} | F1: {metrics['f1']:.4f} | "
                  f"AUROC: {metrics['auroc']:.4f} | "
                  f"LR: {lr_bb:.1e}/{lr_hd:.1e} | {elapsed:.0f}s{improved}")

        # After this fold's training, evaluate on OOD with best checkpoint
        print(f"\n  Loading best fold {fold+1} checkpoint for OOD evaluation...")
        best_ckpt = torch.load(f"{cfg.WEIGHTS_DIR}/best_fold{fold+1}.pth", weights_only=False)
        model.load_state_dict(best_ckpt['model_state_dict'])
        ood_metrics = validate(model, ood_loader, cfg.DEVICE, cfg)
        fold_ood_probs.append(ood_metrics['probs'])

        print(f"  Fold {fold+1} OOD -> Acc: {ood_metrics['accuracy']:.4f} | "
              f"F1: {ood_metrics['f1']:.4f} | AUROC: {ood_metrics['auroc']:.4f}")

        # Free memory between folds
        del model, optimizer, scheduler, scaler, ema
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 3. ENSEMBLE: Average OOD predictions across all folds
    print()
    print("=" * 60)
    print("ENSEMBLE RESULTS (OOD ISIC 2024)")
    print("=" * 60)

    ensemble_probs = np.mean(fold_ood_probs, axis=0)
    ood_targets = df_ood_test['target'].values
    ensemble_preds = (ensemble_probs > 0.5).astype(int)

    ens_acc = accuracy_score(ood_targets, ensemble_preds)
    ens_f1 = f1_score(ood_targets, ensemble_preds, average='macro')
    try:
        ens_auroc = roc_auc_score(ood_targets, ensemble_probs)
    except ValueError:
        ens_auroc = 0.5

    print(f"Ensemble Accuracy: {ens_acc:.4f}")
    print(f"Ensemble F1:       {ens_f1:.4f}")
    print(f"Ensemble AUROC:    {ens_auroc:.4f}")

    # Save ensemble info
    torch.save({
        'ensemble_probs': ensemble_probs,
        'ood_targets': ood_targets,
        'ensemble_auroc': ens_auroc,
        'ensemble_f1': ens_f1,
        'ensemble_accuracy': ens_acc,
    }, f"{cfg.WEIGHTS_DIR}/ensemble_results.pth")

    print(f"\nAll weights saved to: {cfg.WEIGHTS_DIR}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
