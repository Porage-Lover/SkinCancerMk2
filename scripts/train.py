import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import numpy as np

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.models.dual_stream import DualStreamFusionEngine, WeightedFocalLoss
from scripts.dataset import SkinCancerMultimodalDataset

def train_model():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Instantiate the DualStreamFusionEngine
    model = DualStreamFusionEngine(num_classes=2, embed_dim=1024, device=device)
    model.to(device)

    # 2. Parameter Freezing Strategy
    print("Freezing DINOv2 backbone...")
    for param in model.dinov2.parameters():
        param.requires_grad = False

    # Unfreeze the final transformer block of DINOv2
    print("Unfreezing final DINOv2 transformer block, Tabular Stream, and Cross-Attention Fusion...")
    if hasattr(model.dinov2, 'blocks'):
        for param in model.dinov2.blocks[-1].parameters():
            param.requires_grad = True

    # Ensure Tabular, Fusion, and Classifier are strictly unfrozen
    for param in model.tabular_stream.parameters():
        param.requires_grad = True
    for param in model.cross_attn.parameters():
        param.requires_grad = True
    for param in model.classifier.parameters():
        param.requires_grad = True

    # 3. Optimizers & Loss
    # Only pass parameters that require gradients to the optimizer
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4, weight_decay=1e-2)
    criterion = WeightedFocalLoss(alpha=0.75, gamma=2.0)

    # 4. Data Loaders (Awaiting user confirmation on paths)
    train_csv = 'data/train_split.csv'
    val_csv = 'data/val_split.csv'
    img_dir = 'data/images/'

    if not os.path.exists(train_csv):
        print(f"Error: {train_csv} not found. Awaiting dataset consolidation.")
        return

    train_dataset = SkinCancerMultimodalDataset(train_csv, img_dir, is_train=True)
    val_dataset = SkinCancerMultimodalDataset(val_csv, img_dir, is_train=False)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    epochs = 10
    best_auroc = 0.0
    os.makedirs('data/weights', exist_ok=True)

    print("Starting Training Loop...")
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        
        for batch_idx, (images, metadata, targets) in enumerate(train_loader):
            images = images.to(device)
            metadata = {k: v.to(device) for k, v in metadata.items()}
            targets = targets.to(device)
            
            optimizer.zero_grad()
            logits, _ = model(images, metadata)
            
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
            if batch_idx % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs} | Batch {batch_idx}/{len(train_loader)} | Loss: {loss.item():.4f}")
            
        # 5. Validation & Metrics Loop
        model.eval()
        all_preds, all_targets, all_probs = [], [], []
        
        with torch.no_grad():
            for images, metadata, targets in val_loader:
                images = images.to(device)
                metadata = {k: v.to(device) for k, v in metadata.items()}
                
                logits, _ = model(images, metadata)
                probs = torch.softmax(logits, dim=1)[:, 1] # Probability of Malignant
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
            
        print(f"Epoch {epoch+1} Results - Loss: {train_loss/len(train_loader):.4f} | Acc: {acc:.4f} | F1: {f1:.4f} | AUROC: {auroc:.4f}")
        
        # Save Checkpoint
        if auroc > best_auroc:
            best_auroc = auroc
            torch.save(model.state_dict(), 'data/weights/best_fusion_model.pth')
            print(f"--> Saved best model with AUROC: {best_auroc:.4f}")

if __name__ == "__main__":
    train_model()
