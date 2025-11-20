"""
Utility functions for image processing and visualization.
"""

import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt


def tensor_to_image(tensor):
    """
    Convert a tensor to PIL Image.
    
    Args:
        tensor: Torch tensor (C, H, W) or (B, C, H, W)
    
    Returns:
        PIL Image
    """
    if tensor.dim() == 4:
        tensor = tensor[0]  # Take first image from batch
    
    # Move to CPU and convert to numpy
    img_np = tensor.detach().cpu().numpy()
    
    # Transpose to (H, W, C) if needed
    if img_np.shape[0] in [1, 3]:
        img_np = img_np.transpose(1, 2, 0)
    
    # Squeeze if grayscale
    if img_np.shape[-1] == 1:
        img_np = img_np.squeeze(-1)
    
    # Clip and convert to uint8
    img_np = np.clip(img_np, 0, 1)
    img_np = (img_np * 255).astype(np.uint8)
    
    # Convert to PIL
    if len(img_np.shape) == 2:
        return Image.fromarray(img_np, mode='L')
    else:
        return Image.fromarray(img_np, mode='RGB')


def visualize_batch(gray, target, pred, n_samples=4):
    """
    Visualize a batch of images.
    
    Args:
        gray: Grayscale input (B, 1, H, W)
        target: Ground truth RGB (B, 3, H, W)
        pred: Predicted RGB (B, 3, H, W)
        n_samples: Number of samples to show
    """
    n_samples = min(n_samples, gray.size(0))
    
    fig, axes = plt.subplots(n_samples, 3, figsize=(12, 4 * n_samples))
    if n_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(n_samples):
        # Grayscale
        gray_img = gray[i].squeeze().cpu().numpy()
        axes[i, 0].imshow(gray_img, cmap='gray')
        axes[i, 0].set_title('Input (Grayscale)')
        axes[i, 0].axis('off')
        
        # Target
        target_img = target[i].cpu().numpy().transpose(1, 2, 0)
        axes[i, 1].imshow(target_img.clip(0, 1))
        axes[i, 1].set_title('Ground Truth')
        axes[i, 1].axis('off')
        
        # Prediction
        pred_img = pred[i].detach().cpu().numpy().transpose(1, 2, 0)
        axes[i, 2].imshow(pred_img.clip(0, 1))
        axes[i, 2].set_title('Prediction')
        axes[i, 2].axis('off')
    
    plt.tight_layout()
    return fig


def rgb_to_grayscale(rgb_tensor):
    """
    Convert RGB tensor to grayscale.
    
    Args:
        rgb_tensor: (B, 3, H, W) or (3, H, W)
    
    Returns:
        Grayscale tensor (B, 1, H, W) or (1, H, W)
    """
    weights = torch.tensor([0.299, 0.587, 0.114]).view(-1, 1, 1)
    
    if rgb_tensor.dim() == 4:
        weights = weights.unsqueeze(0)
    
    weights = weights.to(rgb_tensor.device)
    gray = torch.sum(rgb_tensor * weights, dim=-3, keepdim=True)
    
    return gray


def load_checkpoint(model, checkpoint_path, device='cuda'):
    """
    Load model from checkpoint.
    
    Args:
        model: Model instance
        checkpoint_path: Path to checkpoint file
        device: Device to load on
    
    Returns:
        model, epoch, train_loss, val_loss
    """
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    epoch = checkpoint.get('epoch', 0)
    train_loss = checkpoint.get('train_loss', 0)
    val_loss = checkpoint.get('val_loss', 0)
    
    return model, epoch, train_loss, val_loss


def count_parameters(model):
    """Count trainable parameters in model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_device_info():
    """Print device information."""
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"GPU: {device_name}")
        print(f"Memory: {memory:.2f} GB")
    else:
        print("Using CPU")


if __name__ == "__main__":
    # Test functions
    from model import ColorUNet
    
    print("Testing utilities...")
    
    model = ColorUNet(pretrained=False)
    n_params = count_parameters(model)
    print(f"Model parameters: {n_params:,}")
    
    get_device_info()
    
    print("All tests passed!")
