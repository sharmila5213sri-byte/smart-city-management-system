import torch
import torch.nn as nn
from torchvision import models

class ResNetBackbone(nn.Module):
    def __init__(self, pretrained=True):
        super(ResNetBackbone, self).__init__()
        # Using ResNet18 as it is efficient for few-shot learning
        try:
            self.resnet = models.resnet18(pretrained=pretrained)
        except Exception as e:
            print(f"Warning: Could not load pretrained weights ({e}). Falling back to random initialization.")
            self.resnet = models.resnet18(pretrained=False)
        
        # Remove the final fully connected layer to use as a feature extractor
        self.feature_extractor = nn.Sequential(*list(self.resnet.children())[:-1])
        
        # Output dimension for ResNet18 is 512
        self.output_dim = 512

    def forward(self, x):
        # x shape: (batch_size, 3, H, W)
        features = self.feature_extractor(x)
        features = features.view(features.size(0), -1)
        return features

def get_backbone(name="resnet18", pretrained=True):
    if name == "resnet18":
        return ResNetBackbone(pretrained=pretrained)
    else:
        raise ValueError(f"Backbone {name} not supported.")

if __name__ == "__main__":
    print("\n🧠 Testing Backbone Feature Extractor...")
    model = get_backbone("resnet18", pretrained=False)
    
    # Simulate a batch of 4 medical images (3 channels, 224x224)
    dummy_input = torch.randn(4, 3, 224, 224)
    features = model(dummy_input)
    
    print(f"✅ Input Shape:    {dummy_input.shape}")
    print(f"✅ Features Shape: {features.shape} (512 features per image)")
    print("\n🎉 Backbone is working perfectly!")
