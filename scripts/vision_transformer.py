import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision.models.vision_transformer import vit_b_16

class VisionTransformer(nn.Module):
    def __init__(self, num_classes=2):
        super(VisionTransformer, self).__init__()
        
        # Load Vision Transformer model
        self.vit = vit_b_16(weights=None)  # No pre-trained weights
        
        # Modify the classifier head for 2 classes (real vs fake)
        in_features = self.vit.heads.head.in_features
        self.vit.heads.head = nn.Linear(in_features, num_classes)
    
    def forward(self, x):
        return self.vit(x)

# Test model initialization
if __name__ == "__main__":
    model = VisionTransformer()
    x = torch.randn(1, 3, 224, 224)  # Example input image
    output = model(x)
    print("Model Output Shape:", output.shape)  # Should be [1, 2]
