"""
Dataset loader for image colorization.
Loads RGB images and generates grayscale inputs on the fly.
"""

import os
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import numpy as np


class ColorizeDataset(Dataset):
    """
    Dataset for image colorization task.
    
    Args:
        root_dir: Directory containing images
        size: Image size (square)
        augment: Whether to apply data augmentation
    """
    
    def __init__(self, root_dir, size=256, augment=False):
        self.root_dir = root_dir
        self.size = size
        self.augment = augment
        
        # Get all image files
        self.image_files = []
        valid_extensions = ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')
        
        if os.path.isdir(root_dir):
            for fname in os.listdir(root_dir):
                if fname.endswith(valid_extensions):
                    self.image_files.append(os.path.join(root_dir, fname))
        else:
            raise ValueError(f"Directory not found: {root_dir}")
        
        if len(self.image_files) == 0:
            raise ValueError(f"No images found in {root_dir}")
        
        self.image_files.sort()
        
        # Basic transforms
        self.resize = transforms.Resize((size, size))
        self.to_tensor = transforms.ToTensor()
        
        # Augmentation transforms (only for training)
        if augment:
            self.augment_transform = transforms.RandomHorizontalFlip(p=0.5)
        else:
            self.augment_transform = None
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        """
        Returns:
            gray: Grayscale input (1, H, W) in range [0, 1]
            rgb: Target RGB image (3, H, W) in range [0, 1]
        """
        # Load image
        img_path = self.image_files[idx]
        try:
            img = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            # Return a black image in case of error
            img = Image.new('RGB', (self.size, self.size), (0, 0, 0))
        
        # Resize
        img = self.resize(img)
        
        # Apply augmentation
        if self.augment_transform is not None:
            img = self.augment_transform(img)
        
        # Convert to tensor [0, 1]
        rgb = self.to_tensor(img)
        
        # Generate grayscale version
        # Using standard RGB to grayscale conversion: 0.299*R + 0.587*G + 0.114*B
        gray = 0.299 * rgb[0:1] + 0.587 * rgb[1:2] + 0.114 * rgb[2:3]
        
        return gray, rgb


def get_dataloaders(train_dir, val_dir, batch_size=8, size=256, num_workers=4):
    """
    Create train and validation dataloaders.
    
    Args:
        train_dir: Training images directory
        val_dir: Validation images directory
        batch_size: Batch size
        size: Image size
        num_workers: Number of worker processes
    
    Returns:
        train_loader, val_loader
    """
    train_dataset = ColorizeDataset(train_dir, size=size, augment=True)
    val_dataset = ColorizeDataset(val_dir, size=size, augment=False)
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True if num_workers > 0 else False,  # Keep workers alive (ROCm stability)
        prefetch_factor=2 if num_workers > 0 else None  # Reduce prefetch to avoid memory issues
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=True if num_workers > 0 else False,
        prefetch_factor=2 if num_workers > 0 else None
    )
    
    print(f"Train dataset: {len(train_dataset)} images")
    print(f"Val dataset: {len(val_dataset)} images")
    
    return train_loader, val_loader
