import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

class FTTransformer(nn.Module):
    """
    Feature Tokenizer + Transformer (Tabular Stream).
    Processes structured EHR data (Age, Sex, Site, Fitzpatrick).
    """
    def __init__(self, embed_dim=1024, num_categories=None):
        super().__init__()
        self.embed_dim = embed_dim
        
        if num_categories is None:
            num_categories = {
                'sex': 2,
                'site': 10, # arbitrary, depends on dataset mapping
                'fitzpatrick': 6 # Skin types 1-6
            }

        # Continuous Variables
        self.age_mlp = nn.Sequential(
            nn.Linear(1, 128),
            nn.ReLU(),
            nn.Linear(128, embed_dim)
        )

        # Categorical Variables
        self.sex_embed = nn.Embedding(num_categories['sex'], embed_dim)
        self.site_embed = nn.Embedding(num_categories['site'], embed_dim)
        self.fitzpatrick_embed = nn.Embedding(num_categories['fitzpatrick'], embed_dim)

        # We can add an FT-Transformer block here if we want deep tabular processing,
        # but passing the tokens to Cross-Attention fulfills the spec.
        # Let's stack them as 4 distinct tokens per patient.

    def forward(self, age, sex, site, fitzpatrick):
        """
        Inputs:
            age: (B, 1) float
            sex: (B,) int
            site: (B,) int
            fitzpatrick: (B,) int
        Returns:
            tabular_tokens: (B, 4, embed_dim)
        """
        age_t = self.age_mlp(age.view(-1, 1))           # (B, embed_dim)
        sex_t = self.sex_embed(sex)                     # (B, embed_dim)
        site_t = self.site_embed(site)                  # (B, embed_dim)
        fitz_t = self.fitzpatrick_embed(fitzpatrick)    # (B, embed_dim)
        
        # Stack tokens -> Sequence length of 4
        tabular_tokens = torch.stack([age_t, sex_t, site_t, fitz_t], dim=1) # (B, 4, embed_dim)
        return tabular_tokens

class DualStreamFusionEngine(nn.Module):
    """
    DINOv2 + FT-Transformer + Cross-Attention Fusion.
    """
    def __init__(self, num_classes=2, embed_dim=1024, device="cpu"):
        super().__init__()
        self.device = device
        self.embed_dim = embed_dim
        
        # Vision Stream — use num_classes=0 and global_pool='' to get unpooled
        # (B, 1+N, C) token sequence directly from timm's native forward pass.
        # This avoids fragile reliance on timm's private internal methods.
        self.dinov2 = timm.create_model(
            'vit_large_patch14_dinov2.lvd142m',
            pretrained=True,
            dynamic_img_size=True,
            num_classes=0,
            global_pool=''
        )

        # Tabular Stream
        self.tabular_stream = FTTransformer(embed_dim=self.embed_dim)

        # Two-layer Cross Attention with residual connections
        self.cross_attn_1 = nn.MultiheadAttention(embed_dim=self.embed_dim, num_heads=16, batch_first=True, dropout=0.1)
        self.cross_norm_1 = nn.LayerNorm(self.embed_dim)
        self.cross_attn_2 = nn.MultiheadAttention(embed_dim=self.embed_dim, num_heads=16, batch_first=True, dropout=0.1)
        self.cross_norm_2 = nn.LayerNorm(self.embed_dim)
        
        # Final Classification Head
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Dropout(0.4),
            nn.Linear(self.embed_dim, 512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )

    def forward_vision(self, images):
        """
        Extracts [CLS] token and Patch tokens from DINOv2 via timm's native forward.
        Returns: (B, 1 + num_patches, embed_dim)
        """
        return self.dinov2(images)

    def forward(self, images, metadata):
        """
        metadata expected as dict of tensors:
        {'age': tensor, 'sex': tensor, 'site': tensor, 'fitzpatrick': tensor}
        """
        # 1. Vision Stream
        vision_tokens = self.forward_vision(images) # (B, 1+N, 1024)
        cls_token = vision_tokens[:, 0:1, :]        # (B, 1, 1024)
        patch_tokens = vision_tokens[:, 1:, :]      # (B, N, 1024)

        # 2. Tabular Stream
        tabular_tokens = self.tabular_stream(
            age=metadata['age'],
            sex=metadata['sex'],
            site=metadata['site'],
            fitzpatrick=metadata['fitzpatrick']
        ) # (B, 4, 1024)

        # 3. Two-layer Cross Attention Fusion with residual connections
        attn_out_1, _ = self.cross_attn_1(
            query=tabular_tokens, key=patch_tokens, value=patch_tokens
        )
        attn_out_1 = self.cross_norm_1(tabular_tokens + attn_out_1)

        attn_out_2, attn_weights = self.cross_attn_2(
            query=attn_out_1, key=patch_tokens, value=patch_tokens
        )
        attn_out_2 = self.cross_norm_2(attn_out_1 + attn_out_2)
        
        # Aggregate the context aware tabular tokens and vision cls token
        pooled_tabular = attn_out_2.mean(dim=1) # (B, 1024)
        
        # Combine
        fused_features = cls_token.squeeze(1) + pooled_tabular # (B, 1024)

        # 4. Classification
        logits = self.classifier(fused_features)
        
        return logits, attn_weights

class WeightedFocalLoss(nn.Module):
    """
    Weighted Focal Loss to penalize false negatives for minority classes like Melanoma.
    Alpha is registered once in __init__ to avoid per-batch GPU tensor allocation overhead.
    """
    def __init__(self, alpha=None, gamma=2.0, label_smoothing=0.0, reduction='mean'):
        super().__init__()
        if alpha is not None:
            if isinstance(alpha, (list, tuple)):
                self.register_buffer('alpha', torch.tensor(alpha, dtype=torch.float32))
            elif isinstance(alpha, (int, float)):
                self.register_buffer('alpha', torch.tensor([alpha], dtype=torch.float32))
            else:
                self.register_buffer('alpha', alpha)
        else:
            self.alpha = None
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.reduction = reduction

    def forward(self, inputs, targets):
        """
        Inputs: logits (B, C)
        Targets: class indices (B,)
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none',
                                  label_smoothing=self.label_smoothing)
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        
        if self.alpha is not None:
            at = self.alpha.gather(0, targets)
            focal_loss = at * focal_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss

