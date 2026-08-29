import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

class SkinCancerMultimodalDataset(Dataset):
    def __init__(self, csv_file, img_dir, is_train=True):
        self.data_frame = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.is_train = is_train
        
        # DINOv2 uses standard ImageNet mean and std
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip() if is_train else transforms.Lambda(lambda x: x),
            transforms.RandomVerticalFlip() if is_train else transforms.Lambda(lambda x: x),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # Basic mapping dicts
        self.sex_map = {'male': 0, 'female': 1}
        # Top anatomical sites map
        self.site_map = {
            'anterior torso': 1, 'head/neck': 2, 'lateral torso': 3, 
            'lower extremity': 4, 'oral/genital': 5, 'palms/soles': 6, 
            'posterior torso': 7, 'torso': 8, 'upper extremity': 9
        }

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        row = self.data_frame.iloc[idx]
        
        # Load image
        img_path = row.get('image_path')
        if pd.isna(img_path) or not os.path.exists(str(img_path)):
            img_name = row.get('isic_id', row.get('image_name', str(idx)))
            if not str(img_name).endswith('.jpg'):
                img_name = f"{img_name}.jpg"
            img_path = os.path.join(self.img_dir, img_name)

        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception:
            # Fallback for missing images to prevent crash during dataloading
            image = Image.new('RGB', (224, 224), (0, 0, 0))
            
        image = self.transform(image)
        
        # 1. Encode Age
        age = row.get('age_approx', 45.0)
        age = float(age) if not pd.isna(age) else 45.0
        # Normalize age roughly (0 to 1)
        age_tensor = torch.tensor([age / 100.0], dtype=torch.float32)
        
        # 2. Encode Sex
        sex_str = str(row.get('sex', 'unknown')).lower()
        sex_idx = self.sex_map.get(sex_str, 0)
        
        # 3. Encode Anatomical Site
        site_str = str(row.get('anatom_site_general_challenge', 'unknown')).lower()
        site_idx = self.site_map.get(site_str, 0)
        
        # 4. Encode Fitzpatrick
        fitz = int(row.get('fitzpatrick_skin_type', 2))
        fitz_idx = max(0, min(fitz - 1, 5)) 

        metadata = {
            'age': age_tensor,
            'sex': torch.tensor(sex_idx, dtype=torch.long),
            'site': torch.tensor(site_idx, dtype=torch.long),
            'fitzpatrick': torch.tensor(fitz_idx, dtype=torch.long)
        }
        
        # Target (binary: 0 benign, 1 malignant/melanoma)
        target = row.get('target', 0)
        target = torch.tensor(int(target), dtype=torch.long)

        return image, metadata, target
