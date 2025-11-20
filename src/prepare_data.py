"""
Script to prepare dataset by splitting images into train/val sets.
Copies images from source directory to data/train and data/val.
"""

import os
import shutil
import random
from pathlib import Path
from tqdm import tqdm


def prepare_dataset(source_dir, output_dir, train_ratio=0.9, max_images=None, seed=42):
    """
    Split images from source directory into train/val sets.
    
    Args:
        source_dir: Directory containing source images
        output_dir: Base output directory (will create train/ and val/ subdirs)
        train_ratio: Ratio of training images (default: 0.9)
        max_images: Maximum number of images to use (None for all)
        seed: Random seed for reproducibility
    """
    random.seed(seed)
    
    # Get all image files
    valid_extensions = ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')
    image_files = []
    
    print(f"Scanning {source_dir} for images...")
    for fname in os.listdir(source_dir):
        if fname.endswith(valid_extensions):
            image_files.append(os.path.join(source_dir, fname))
    
    print(f"Found {len(image_files)} images")
    
    # Limit number of images if specified
    if max_images is not None and max_images < len(image_files):
        print(f"Limiting to {max_images} images")
        image_files = random.sample(image_files, max_images)
    
    # Shuffle and split
    random.shuffle(image_files)
    n_train = int(len(image_files) * train_ratio)
    
    train_files = image_files[:n_train]
    val_files = image_files[n_train:]
    
    print(f"\nSplitting into:")
    print(f"  Train: {len(train_files)} images")
    print(f"  Val: {len(val_files)} images")
    
    # Create output directories
    train_dir = os.path.join(output_dir, 'train')
    val_dir = os.path.join(output_dir, 'val')
    
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)
    
    # Copy training images
    print("\nCopying training images...")
    for src_path in tqdm(train_files):
        fname = os.path.basename(src_path)
        dst_path = os.path.join(train_dir, fname)
        shutil.copy2(src_path, dst_path)
    
    # Copy validation images
    print("\nCopying validation images...")
    for src_path in tqdm(val_files):
        fname = os.path.basename(src_path)
        dst_path = os.path.join(val_dir, fname)
        shutil.copy2(src_path, dst_path)
    
    print("\nDataset preparation completed!")
    print(f"Train images: {train_dir}")
    print(f"Val images: {val_dir}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Prepare dataset for training")
    parser.add_argument('--source_dir', type=str, required=True, 
                        help='Source directory containing images')
    parser.add_argument('--output_dir', type=str, default='data',
                        help='Output directory (will create train/ and val/ subdirs)')
    parser.add_argument('--train_ratio', type=float, default=0.9,
                        help='Ratio of training images (default: 0.9)')
    parser.add_argument('--max_images', type=int, default=None,
                        help='Maximum number of images to use (default: all)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')
    
    args = parser.parse_args()
    
    prepare_dataset(
        args.source_dir,
        args.output_dir,
        args.train_ratio,
        args.max_images,
        args.seed
    )
