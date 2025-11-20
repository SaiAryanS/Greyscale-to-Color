"""
Train with perceptual loss for better quality.
Modified version of train_continue.py with perceptual loss.
"""

import os
import argparse
import torch
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
import matplotlib.pyplot as plt

from dataset import get_dataloaders
from model import ColorUNet
from losses import CombinedLoss


def save_sample_images(gray, target, pred, save_path, epoch):
    """Save sample images."""
    n_samples = min(4, gray.size(0))
    fig, axes = plt.subplots(n_samples, 3, figsize=(12, 4 * n_samples))
    if n_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(n_samples):
        gray_3ch = torch.stack([gray[i], gray[i], gray[i]], dim=0).squeeze().cpu().numpy().transpose(1, 2, 0)
        target_img = target[i].cpu().numpy().transpose(1, 2, 0)
        pred_img = pred[i].detach().cpu().numpy().transpose(1, 2, 0)
        
        axes[i, 0].imshow(gray_3ch, cmap='gray')
        axes[i, 0].set_title('Grayscale')
        axes[i, 0].axis('off')
        
        axes[i, 1].imshow(target_img.clip(0, 1))
        axes[i, 1].set_title('Ground Truth')
        axes[i, 1].axis('off')
        
        axes[i, 2].imshow(pred_img.clip(0, 1))
        axes[i, 2].set_title('Prediction')
        axes[i, 2].axis('off')
    
    plt.suptitle(f'Epoch {epoch} (Perceptual Loss)', fontsize=16)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved sample images to {save_path}")


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, epoch):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    pbar = tqdm(loader, desc=f"Epoch {epoch}")
    
    for batch_idx, (gray, rgb) in enumerate(pbar):
        gray = gray.to(device, non_blocking=True)
        rgb = rgb.to(device, non_blocking=True)
        
        optimizer.zero_grad(set_to_none=True)
        
        # Note: Perceptual loss may not work well with AMP
        # Using without autocast for better stability
        pred = model(gray)
        loss = criterion(pred, rgb)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': loss.item()})
        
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
            
            pred = model(gray)
            loss = criterion(pred, rgb)
            
            total_loss += loss.item()
            
            if batch_idx % 20 == 0:
                torch.cuda.empty_cache()
    
    avg_loss = total_loss / len(loader)
    return avg_loss


def main(args):
    # ROCm optimizations
    os.environ['PYTORCH_HIP_ALLOC_CONF'] = 'expandable_segments:True'
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)
    
    # Load data
    print("\nLoading data...")
    effective_workers = min(args.workers, 2)
    train_loader, val_loader = get_dataloaders(
        args.train_dir,
        args.val_dir,
        batch_size=args.batch,
        size=args.size,
        num_workers=effective_workers
    )
    
    # Model
    print("\nCreating model...")
    model = ColorUNet(pretrained=True).to(device)
    
    # Load checkpoint
    if args.resume:
        print(f"\nLoading checkpoint from {args.resume}...")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        start_epoch = checkpoint.get('epoch', 0)
        best_val_loss = checkpoint.get('val_loss', float('inf'))
        print(f"Resuming from epoch {start_epoch}")
        print(f"Previous best val loss: {best_val_loss:.6f}")
    else:
        start_epoch = 0
        best_val_loss = float('inf')
    
    # Loss function - Combined L1 + Perceptual
    print(f"\nUsing Combined Loss: L1 weight={args.l1_weight}, Perceptual weight={args.perceptual_weight}")
    criterion = CombinedLoss(l1_weight=args.l1_weight, perceptual_weight=args.perceptual_weight).to(device)
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    if args.resume and 'optimizer_state_dict' in checkpoint:
        try:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            print("Optimizer state loaded")
        except:
            print("Could not load optimizer state")
    
    # Training loop
    print(f"\nTraining for {args.epochs} more epochs with perceptual loss...")
    
    for epoch in range(1, args.epochs + 1):
        actual_epoch = start_epoch + epoch
        print(f"\n{'='*60}")
        print(f"Epoch {actual_epoch} (perceptual epoch {epoch}/{args.epochs})")
        print(f"{'='*60}")
        
        # Train (no AMP for perceptual loss)
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, None,
            device, actual_epoch
        )
        print(f"Train Loss: {train_loss:.6f}")
        
        # Validate
        val_loss = validate(model, val_loader, criterion, device)
        print(f"Val Loss: {val_loss:.6f}")
        
        # Save checkpoint
        checkpoint = {
            'epoch': actual_epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
        }
        
        ckpt_path = os.path.join(args.ckpt_dir, f'checkpoint_perceptual_epoch_{actual_epoch}.pth')
        torch.save(checkpoint, ckpt_path)
        print(f"Saved checkpoint: {ckpt_path}")
        
        # Save best
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_path = os.path.join(args.ckpt_dir, 'best_perceptual.pth')
            torch.save(checkpoint, best_path)
            print(f"🌟 New best model! Val Loss: {val_loss:.6f}")
        
        # Save samples
        model.eval()
        with torch.no_grad():
            gray, rgb = next(iter(val_loader))
            gray = gray.to(device, non_blocking=True)
            rgb = rgb.to(device, non_blocking=True)
            pred = model(gray)
            
            sample_path = os.path.join(args.results_dir, f'sample_perceptual_ep{actual_epoch}.png')
            save_sample_images(gray, rgb, pred, sample_path, actual_epoch)
        
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    
    print("\n" + "="*60)
    print("Training with perceptual loss completed!")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Best model saved to: models/checkpoints/best_perceptual.pth")
    print("="*60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train with perceptual loss")
    parser.add_argument('--train_dir', type=str, required=True)
    parser.add_argument('--val_dir', type=str, required=True)
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--ckpt_dir', type=str, default='models/checkpoints')
    parser.add_argument('--results_dir', type=str, default='results')
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--size', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--l1_weight', type=float, default=0.5, help='Weight for L1 loss')
    parser.add_argument('--perceptual_weight', type=float, default=0.5, help='Weight for perceptual loss')
    
    args = parser.parse_args()
    main(args)
