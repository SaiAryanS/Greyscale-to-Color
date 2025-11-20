"""
Evaluation script to compute PSNR and SSIM metrics on validation set.
"""

import os
import argparse
import torch
import numpy as np
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

from dataset import ColorizeDataset
from model import ColorUNet


def compute_metrics(pred, target):
    """
    Compute PSNR and SSIM between predicted and target images.
    
    Args:
        pred: Predicted RGB image (3, H, W) in range [0, 1]
        target: Target RGB image (3, H, W) in range [0, 1]
    
    Returns:
        psnr_value, ssim_value
    """
    # Convert to numpy and transpose to (H, W, 3)
    pred_np = pred.cpu().numpy().transpose(1, 2, 0)
    target_np = target.cpu().numpy().transpose(1, 2, 0)
    
    # Clip values to [0, 1]
    pred_np = np.clip(pred_np, 0, 1)
    target_np = np.clip(target_np, 0, 1)
    
    # Compute PSNR
    psnr_value = psnr(target_np, pred_np, data_range=1.0)
    
    # Compute SSIM (multichannel for RGB)
    ssim_value = ssim(target_np, pred_np, data_range=1.0, channel_axis=2)
    
    return psnr_value, ssim_value


def evaluate(model, dataset, device, batch_size=8):
    """
    Evaluate model on dataset.
    
    Args:
        model: Trained model
        dataset: ColorizeDataset instance
        device: torch device
        batch_size: Batch size for evaluation
    
    Returns:
        mean_psnr, mean_ssim
    """
    model.eval()
    
    psnr_values = []
    ssim_values = []
    
    # Create dataloader
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    with torch.no_grad():
        for gray, rgb in tqdm(loader, desc="Evaluating"):
            gray = gray.to(device)
            rgb = rgb.to(device)
            
            # Predict
            pred = model(gray)
            
            # Compute metrics for each image in batch
            for i in range(pred.size(0)):
                psnr_val, ssim_val = compute_metrics(pred[i], rgb[i])
                psnr_values.append(psnr_val)
                ssim_values.append(ssim_val)
    
    mean_psnr = np.mean(psnr_values)
    mean_ssim = np.mean(ssim_values)
    std_psnr = np.std(psnr_values)
    std_ssim = np.std(ssim_values)
    
    return mean_psnr, std_psnr, mean_ssim, std_ssim


def main(args):
    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    print(f"\nLoading model from {args.model}...")
    model = ColorUNet(pretrained=False).to(device)
    
    checkpoint = torch.load(args.model, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    
    # Load validation dataset
    print(f"\nLoading validation dataset from {args.val_dir}...")
    val_dataset = ColorizeDataset(args.val_dir, size=args.size, augment=False)
    print(f"Found {len(val_dataset)} images")
    
    # Evaluate
    print("\nEvaluating...")
    mean_psnr, std_psnr, mean_ssim, std_ssim = evaluate(
        model, val_dataset, device, batch_size=args.batch
    )
    
    # Print results
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(f"PSNR: {mean_psnr:.4f} ± {std_psnr:.4f} dB")
    print(f"SSIM: {mean_ssim:.4f} ± {std_ssim:.4f}")
    print("="*60)
    
    # Save results to file
    results_file = os.path.join(os.path.dirname(args.model), 'eval_results.txt')
    with open(results_file, 'w') as f:
        f.write(f"Model: {args.model}\n")
        f.write(f"Validation set: {args.val_dir}\n")
        f.write(f"Number of images: {len(val_dataset)}\n")
        f.write(f"\nResults:\n")
        f.write(f"PSNR: {mean_psnr:.4f} ± {std_psnr:.4f} dB\n")
        f.write(f"SSIM: {mean_ssim:.4f} ± {std_ssim:.4f}\n")
    
    print(f"\nResults saved to {results_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate image colorization model")
    parser.add_argument('--model', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--val_dir', type=str, required=True, help='Validation images directory')
    parser.add_argument('--batch', type=int, default=8, help='Batch size')
    parser.add_argument('--size', type=int, default=256, help='Image size')
    
    args = parser.parse_args()
    main(args)
