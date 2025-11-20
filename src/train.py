"""
Training script for image colorization model.
Includes mixed precision, checkpointing, and sample visualization.
"""

import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
import matplotlib.pyplot as plt
from pathlib import Path

from dataset import get_dataloaders
from model import ColorUNet


def save_sample_images(gray, target, pred, save_path, epoch):
    """
    Save a grid of sample images: grayscale, ground truth, prediction.
    
    Args:
        gray: Grayscale input (B, 1, H, W)
        target: Ground truth RGB (B, 3, H, W)
        pred: Predicted RGB (B, 3, H, W)
        save_path: Path to save image
        epoch: Current epoch number
    """
    # Take first 4 images from batch
    n_samples = min(4, gray.size(0))
    
    fig, axes = plt.subplots(n_samples, 3, figsize=(12, 4 * n_samples))
    if n_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(n_samples):
        # Grayscale (convert to 3-channel for display)
        gray_img = gray[i].squeeze().cpu().numpy()
        gray_3ch = torch.stack([gray[i], gray[i], gray[i]], dim=0).squeeze().cpu().numpy().transpose(1, 2, 0)
        
        # Ground truth
        target_img = target[i].cpu().numpy().transpose(1, 2, 0)
        
        # Prediction
        pred_img = pred[i].detach().cpu().numpy().transpose(1, 2, 0)
        
        # Plot
        axes[i, 0].imshow(gray_3ch, cmap='gray')
        axes[i, 0].set_title('Grayscale Input')
        axes[i, 0].axis('off')
        
        axes[i, 1].imshow(target_img.clip(0, 1))
        axes[i, 1].set_title('Ground Truth')
        axes[i, 1].axis('off')
        
        axes[i, 2].imshow(pred_img.clip(0, 1))
        axes[i, 2].set_title('Prediction')
        axes[i, 2].axis('off')
    
    plt.suptitle(f'Epoch {epoch}', fontsize=16)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved sample images to {save_path}")


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, epoch, freeze_encoder=False):
    """Train for one epoch."""
    model.train()
    
    # Freeze encoder if specified
    if freeze_encoder:
        for param in model.encoder1.parameters():
            param.requires_grad = False
        for param in model.encoder2.parameters():
            param.requires_grad = False
        for param in model.encoder3.parameters():
            param.requires_grad = False
        for param in model.encoder4.parameters():
            param.requires_grad = False
        for param in model.encoder5.parameters():
            param.requires_grad = False
    else:
        for param in model.parameters():
            param.requires_grad = True
    
    total_loss = 0
    pbar = tqdm(loader, desc=f"Epoch {epoch}")
    
    for batch_idx, (gray, rgb) in enumerate(pbar):
        gray = gray.to(device, non_blocking=True)
        rgb = rgb.to(device, non_blocking=True)
        
        optimizer.zero_grad(set_to_none=True)  # More efficient memory handling
        
        # Mixed precision forward pass
        with autocast():
            pred = model(gray)
            loss = criterion(pred, rgb)
        
        # Backward pass with gradient scaling
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': loss.item()})
        
        # Clear cache periodically to prevent memory fragmentation on ROCm
        if batch_idx % 50 == 0:
            torch.cuda.empty_cache()
    
    avg_loss = total_loss / len(loader)
    return avg_loss


def validate(model, loader, criterion, device):
    """Validate the model."""
    model.eval()
    total_loss = 0
    
    with torch.no_grad():
        for batch_idx, (gray, rgb) in enumerate(tqdm(loader, desc="Validation")):
            gray = gray.to(device, non_blocking=True)
            rgb = rgb.to(device, non_blocking=True)
            
            with autocast():
                pred = model(gray)
                loss = criterion(pred, rgb)
            
            total_loss += loss.item()
            
            # Clear cache periodically for ROCm stability
            if batch_idx % 20 == 0:
                torch.cuda.empty_cache()
    
    avg_loss = total_loss / len(loader)
    return avg_loss


def main(args):
    # Set random seed for reproducibility
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    
    # ROCm optimization - disable some features that cause hangs
    os.environ['PYTORCH_HIP_ALLOC_CONF'] = 'expandable_segments:True'
    torch.backends.cudnn.benchmark = False  # Disable for stability on ROCm
    torch.backends.cudnn.deterministic = True
    
    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Create output directories
    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)
    
    # Load data
    print("\nLoading data...")
    # Reduce workers to 2 for ROCm stability (prevents loader hangs)
    effective_workers = min(args.workers, 2)
    print(f"Using {effective_workers} data loading workers (ROCm optimized)")
    
    train_loader, val_loader = get_dataloaders(
        args.train_dir,
        args.val_dir,
        batch_size=args.batch,
        size=args.size,
        num_workers=effective_workers
    )
    
    # Create model
    print("\nCreating model...")
    model = ColorUNet(pretrained=True).to(device)
    
    # Loss function (L1 loss for colorization)
    criterion = nn.L1Loss()
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # Mixed precision scaler
    scaler = GradScaler()
    
    # Training loop
    print(f"\nStarting training for {args.epochs} epochs...")
    best_val_loss = float('inf')
    
    for epoch in range(1, args.epochs + 1):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{args.epochs}")
        print(f"{'='*60}")
        
        # Freeze encoder for first 2 epochs
        freeze_encoder = (epoch <= 2)
        if freeze_encoder:
            print("Encoder frozen for warmup")
        
        # Train
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, 
            device, epoch, freeze_encoder
        )
        print(f"Train Loss: {train_loss:.6f}")
        
        # Validate
        val_loss = validate(model, val_loader, criterion, device)
        print(f"Val Loss: {val_loss:.6f}")
        
        # Save checkpoint
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
        }
        
        ckpt_path = os.path.join(args.ckpt_dir, f'checkpoint_epoch_{epoch}.pth')
        torch.save(checkpoint, ckpt_path)
        print(f"Saved checkpoint: {ckpt_path}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_path = os.path.join(args.ckpt_dir, 'best.pth')
            torch.save(checkpoint, best_path)
            print(f"New best model saved! Val Loss: {val_loss:.6f}")
        
        # Save sample images
        model.eval()
        with torch.no_grad():
            gray, rgb = next(iter(val_loader))
            gray = gray.to(device, non_blocking=True)
            rgb = rgb.to(device, non_blocking=True)
            pred = model(gray)
            
            sample_path = os.path.join(args.results_dir, f'sample_ep{epoch}.png')
            save_sample_images(gray, rgb, pred, sample_path, epoch)
        
        # Force synchronization and clear cache after each epoch (ROCm stability)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    
    print("\nTraining completed!")
    print(f"Best validation loss: {best_val_loss:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train image colorization model")
    parser.add_argument('--train_dir', type=str, required=True, help='Training images directory')
    parser.add_argument('--val_dir', type=str, required=True, help='Validation images directory')
    parser.add_argument('--ckpt_dir', type=str, default='models/checkpoints', help='Checkpoint directory')
    parser.add_argument('--results_dir', type=str, default='results', help='Results directory')
    parser.add_argument('--batch', type=int, default=8, help='Batch size')
    parser.add_argument('--size', type=int, default=256, help='Image size')
    parser.add_argument('--epochs', type=int, default=8, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--workers', type=int, default=4, help='Number of data loading workers')
    
    args = parser.parse_args()
    main(args)
