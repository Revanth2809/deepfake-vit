import os
import torch
import cv2
import numpy as np
from torchvision import transforms
from tqdm import tqdm

# Set paths
dataset_path = "../Dataset"
real_images_path = os.path.join(dataset_path, "real_frames")
fake_images_path = os.path.join(dataset_path, "fake_frames")
output_path = os.path.join(dataset_path, "processed")

os.makedirs(output_path, exist_ok=True)

# Set max images to load from each category
max_samples = 2000  # Change this as needed

# Image transformation pipeline
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),  # Resize for ViT
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # Normalize
])

def load_images(image_dir, label, max_samples):
    images, labels = [], []
    image_files = sorted(os.listdir(image_dir))[:max_samples]  # Limit dataset

    for img_name in tqdm(image_files, desc=f"Processing {image_dir} ({max_samples} samples)"):
        img_path = os.path.join(image_dir, img_name)
        img = cv2.imread(img_path)

        if img is None:
            continue  # Skip if image can't be loaded

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB
        img = transform(img)
        
        images.append(img)
        labels.append(label)

    return torch.stack(images), torch.tensor(labels)

# Load and process images
print("🚀 Loading Real Images...")
real_images, real_labels = load_images(real_images_path, label=0, max_samples=max_samples)

print("🚀 Loading Fake Images...")
fake_images, fake_labels = load_images(fake_images_path, label=1, max_samples=max_samples)

# Combine datasets
all_images = torch.cat([real_images, fake_images])
all_labels = torch.cat([real_labels, fake_labels])

# Shuffle dataset
indices = torch.randperm(len(all_images))
all_images, all_labels = all_images[indices], all_labels[indices]

# Split dataset (80% train, 20% val)
split_idx = int(0.8 * len(all_images))
train_images, val_images = all_images[:split_idx], all_images[split_idx:]
train_labels, val_labels = all_labels[:split_idx], all_labels[split_idx:]

# Save datasets
torch.save((train_images, train_labels), os.path.join(output_path, "train.pt"))
torch.save((val_images, val_labels), os.path.join(output_path, "val.pt"))

print(f"✅ Image preprocessing complete! {max_samples} real + {max_samples} fake images processed.")
