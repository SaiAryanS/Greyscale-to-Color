"""
Perceptual loss using VGG16 features for better colorization quality.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class PerceptualLoss(nn.Module):
    """
    Perceptual loss using VGG16 features.
    Compares high-level features instead of raw pixels.
    """
    
    def __init__(self, layers=['relu1_2', 'relu2_2', 'relu3_3'], weights=[1.0, 1.0, 1.0]):
        super(PerceptualLoss, self).__init__()
        
        # Load pretrained VGG16
        vgg = models.vgg16(pretrained=True).features
        
        # Extract specific layers
        self.layer_name_mapping = {
            'relu1_2': 3,
            'relu2_2': 8,
            'relu3_3': 15,
            'relu4_3': 22,
        }
        
        self.slices = nn.ModuleList()
        for layer in layers:
            layer_idx = self.layer_name_mapping[layer]
            self.slices.append(vgg[:layer_idx + 1])
        
        # Freeze VGG parameters
        for slice in self.slices:
            for param in slice.parameters():
                param.requires_grad = False
            slice.eval()
        
        self.weights = weights
        
    def forward(self, pred, target):
        """
        Compute perceptual loss.
        
        Args:
            pred: Predicted RGB (B, 3, H, W)
            target: Target RGB (B, 3, H, W)
        
        Returns:
            Perceptual loss value
        """
        loss = 0.0
        
        for i, slice in enumerate(self.slices):
            # Extract features
            pred_features = slice(pred)
            target_features = slice(target)
            
            # Compute L2 loss on features
            loss += self.weights[i] * F.mse_loss(pred_features, target_features)
        
        return loss


class CombinedLoss(nn.Module):
    """
    Combined L1 + Perceptual loss for best quality.
    """
    
    def __init__(self, l1_weight=0.5, perceptual_weight=0.5):
        super(CombinedLoss, self).__init__()
        self.l1_loss = nn.L1Loss()
        self.perceptual_loss = PerceptualLoss()
        self.l1_weight = l1_weight
        self.perceptual_weight = perceptual_weight
    
    def forward(self, pred, target):
        """
        Compute combined loss.
        
        Args:
            pred: Predicted RGB (B, 3, H, W)
            target: Target RGB (B, 3, H, W)
        
        Returns:
            Combined loss value
        """
        l1 = self.l1_loss(pred, target)
        perceptual = self.perceptual_loss(pred, target)
        
        return self.l1_weight * l1 + self.perceptual_weight * perceptual


def test_losses():
    """Test the loss functions."""
    # Dummy data
    pred = torch.randn(2, 3, 256, 256)
    target = torch.randn(2, 3, 256, 256)
    
    # L1 Loss
    l1_loss = nn.L1Loss()
    l1_value = l1_loss(pred, target)
    print(f"L1 Loss: {l1_value.item():.4f}")
    
    # Perceptual Loss
    perceptual_loss = PerceptualLoss()
    perceptual_value = perceptual_loss(pred, target)
    print(f"Perceptual Loss: {perceptual_value.item():.4f}")
    
    # Combined Loss
    combined_loss = CombinedLoss(l1_weight=0.5, perceptual_weight=0.5)
    combined_value = combined_loss(pred, target)
    print(f"Combined Loss: {combined_value.item():.4f}")
    
    print("\nLoss functions work correctly!")


if __name__ == "__main__":
    test_losses()
