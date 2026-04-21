import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms
from tqdm import tqdm
import os
from vision_transformer import VisionTransformer

# Ensure the models directory exists
models_dir = "../models"
os.makedirs(models_dir, exist_ok=True)

# Paths
dataset_path = "../dataset/processed"

# Load dataset
print("🚀 Loading dataset...")
train_data, train_labels = torch.load(f"{dataset_path}/train.pt")
val_data, val_labels = torch.load(f"{dataset_path}/val.pt")
print("✅ Dataset loaded successfully!")

# DataLoader
train_dataset = TensorDataset(train_data, train_labels)
val_dataset = TensorDataset(val_data, val_labels)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

# Initialize Model
print("🚀 Initializing Vision Transformer...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = VisionTransformer().to(device)
print("✅ Model initialized!")

# Loss and Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training Loop
epochs = 10  # Updated from 5 to 10
print("🚀 Starting training...")

for epoch in range(epochs):
    print(f"\n🚀 Training Epoch {epoch + 1}/{epochs}")
    model.train()
    running_loss = 0.0
    correct, total = 0, 0
    
    for images, labels in tqdm(train_loader, desc="Training Progress"):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    train_acc = 100 * correct / total
    print(f"Epoch {epoch + 1}/{epochs} - Loss: {running_loss / len(train_loader):.4f} - Accuracy: {train_acc:.2f}%")
    
    # Validation Step
    model.eval()
    val_loss, correct, total = 0.0, 0, 0
    
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    val_acc = 100 * correct / total
    print(f"Validation - Loss: {val_loss / len(val_loader):.4f} - Accuracy: {val_acc:.2f}%")
    
    # ✅ Save Model After Every Epoch
    checkpoint_path = f"{models_dir}/vit_model_epoch_{epoch+1}.pth"
    torch.save(model.state_dict(), checkpoint_path)
    print(f"💾 Model saved at {checkpoint_path}")

# ✅ Save Final Model
final_model_path = f"{models_dir}/vit_model.pth"
torch.save(model.state_dict(), final_model_path)
print(f"🎉 Training Complete! Final model saved at {final_model_path}")
