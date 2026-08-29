import os
import pandas as pd
import glob

def find_images(base_dir):
    img_map = {}
    for root, _, files in os.walk(base_dir):
        for file in files:
            if file.endswith('.jpg') or file.endswith('.jpeg'):
                img_name = os.path.splitext(file)[0]
                img_map[img_name] = os.path.join(root, file)
    return img_map

def main():
    print("Mapping ISIC 2019...")
    img_map_19 = find_images('data/ISIC_2019_Dataset')
    df19_meta = pd.read_csv('data/ISIC_2019_Dataset/ISIC_2019_Training_Metadata.csv')
    df19_gt = pd.read_csv('data/ISIC_2019_Dataset/ISIC_2019_Training_GroundTruth.csv')
    df19 = pd.merge(df19_meta, df19_gt, on='image')
    
    rows_19 = []
    for _, row in df19.iterrows():
        img_name = row['image']
        if img_name in img_map_19:
            rows_19.append({
                'image_path': img_map_19[img_name],
                'target': int(row['MEL']),
                'age_approx': row.get('age_approx', 45.0),
                'sex': row.get('sex', 'unknown'),
                'anatom_site_general_challenge': row.get('anatom_site_general_challenge', 'unknown')
            })
    print(f"Found {len(rows_19)} images for ISIC 2019.")
    
    print("Mapping ISIC 2020...")
    img_map_20 = find_images('data/ISIC_2020_Dataset')
    df20_meta = pd.read_csv('data/ISIC_2020_Dataset/ISIC_2020_Train_Metadata.csv')
    rows_20 = []
    for _, row in df20_meta.iterrows():
        img_name = row['image_name']
        if img_name in img_map_20:
            rows_20.append({
                'image_path': img_map_20[img_name],
                'target': int(row['target']),
                'age_approx': row.get('age_approx', 45.0),
                'sex': row.get('sex', 'unknown'),
                'anatom_site_general_challenge': row.get('anatom_site_general_challenge', 'unknown')
            })
    print(f"Found {len(rows_20)} images for ISIC 2020.")

    print("Mapping ISIC 2024 (Validation)...")
    img_map_24 = find_images('data/ISIC_2024_Dataset/train-image')
    df24_meta = pd.read_csv('data/ISIC_2024_Dataset/train-metadata.csv')
    rows_24 = []
    for _, row in df24_meta.iterrows():
        img_name = row['isic_id']
        if img_name in img_map_24:
            rows_24.append({
                'image_path': img_map_24[img_name],
                'target': int(row['target']),
                'age_approx': row.get('age_approx', 45.0),
                'sex': row.get('sex', 'unknown'),
                'anatom_site_general_challenge': row.get('anatom_site_general_challenge', 'unknown')
            })
    print(f"Found {len(rows_24)} images for ISIC 2024.")

    df_train = pd.DataFrame(rows_19 + rows_20)
    df_val = pd.DataFrame(rows_24)

    # Subsample to balance the dataset (Medical datasets are highly imbalanced)
    # Train: 1:1 ratio
    pos_train = df_train[df_train['target'] == 1]
    neg_train = df_train[df_train['target'] == 0].sample(n=min(len(df_train[df_train['target'] == 0]), len(pos_train)), random_state=42)
    df_train = pd.concat([pos_train, neg_train]).sample(frac=1.0)
    
    # Val: 1:2 ratio (to test on more negatives and evaluate specificity)
    pos_val = df_val[df_val['target'] == 1]
    neg_val = df_val[df_val['target'] == 0].sample(n=min(len(df_val[df_val['target'] == 0]), len(pos_val) * 2), random_state=42)
    df_val = pd.concat([pos_val, neg_val]).sample(frac=1.0)

    print(f"Final Train split size: {len(df_train)} (Positives: {df_train['target'].sum()})")
    print(f"Final Val split size: {len(df_val)} (Positives: {df_val['target'].sum()})")

    df_train.to_csv('data/train_split.csv', index=False)
    df_val.to_csv('data/val_split.csv', index=False)
    print("Splits created successfully!")

if __name__ == '__main__':
    main()
