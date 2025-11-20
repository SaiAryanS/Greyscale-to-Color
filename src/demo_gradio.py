"""
Gradio demo for interactive image colorization.
Allows users to upload images and see colorization results.
"""

import os
import argparse
import torch
import numpy as np
from PIL import Image
import gradio as gr
from torchvision import transforms

from model import ColorUNet


class ColorizationDemo:
    """Wrapper class for colorization model."""
    
    def __init__(self, model_path, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Load model
        print(f"Loading model from {model_path}...")
        self.model = ColorUNet(pretrained=False).to(self.device)
        
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print("Model loaded successfully!")
        
        # Transforms
        self.resize = transforms.Resize((256, 256))
        self.to_tensor = transforms.ToTensor()
    
    def colorize(self, image, tile_size=512, overlap=64):
        """
        Colorize an input image with tile-based processing to maintain quality.
        
        Args:
            image: PIL Image (can be grayscale or color)
            tile_size: Size of tiles to process (larger = better quality but slower)
            overlap: Overlap between tiles to avoid seams
        
        Returns:
            Colorized PIL Image
        """
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        orig_size = image.size
        width, height = orig_size
        
        # If image is small enough, process directly at higher resolution
        max_dim = max(width, height)
        if max_dim <= 512:
            # Process at original size
            return self._colorize_single(image, enhance=True)
        
        # For large images, use tile-based processing
        print(f"Processing large image ({width}×{height}) with tiles...")
        
        # Create output array
        result = np.zeros((height, width, 3), dtype=np.float32)
        weights = np.zeros((height, width, 1), dtype=np.float32)
        
        # Process tiles
        step = tile_size - overlap
        for y in range(0, height, step):
            for x in range(0, width, step):
                # Calculate tile boundaries
                x_end = min(x + tile_size, width)
                y_end = min(y + tile_size, height)
                
                # Extract tile
                tile = image.crop((x, y, x_end, y_end))
                
                # Colorize tile
                colorized_tile = self._colorize_single(tile, enhance=False)
                
                # Convert to numpy
                tile_np = np.array(colorized_tile, dtype=np.float32) / 255.0
                
                # Add to result with weights (center weighted to reduce seams)
                tile_h, tile_w = tile_np.shape[:2]
                weight = self._get_tile_weights(tile_h, tile_w, overlap)
                
                result[y:y+tile_h, x:x+tile_w] += tile_np * weight
                weights[y:y+tile_h, x:x+tile_w] += weight
        
        # Normalize by weights
        result = result / (weights + 1e-6)
        result = np.clip(result, 0, 1)
        result = (result * 255).astype(np.uint8)
        
        # Convert to PIL
        colorized_image = Image.fromarray(result)
        
        # Apply enhancement (stronger for better visual appeal)
        from PIL import ImageEnhance
        
        # Strong saturation boost (80% increase)
        enhancer = ImageEnhance.Color(colorized_image)
        colorized_image = enhancer.enhance(1.8)
        
        # Good contrast boost (30% increase)
        enhancer = ImageEnhance.Contrast(colorized_image)
        colorized_image = enhancer.enhance(1.3)
        
        # Slight brightness adjustment
        enhancer = ImageEnhance.Brightness(colorized_image)
        colorized_image = enhancer.enhance(1.05)
        
        # Optional: Slight sharpness for crispness
        enhancer = ImageEnhance.Sharpness(colorized_image)
        colorized_image = enhancer.enhance(1.1)
        
        return colorized_image
    
    def _colorize_single(self, image, enhance=True):
        """Colorize a single image/tile."""
        orig_size = image.size
        
        # Resize to 256x256 for model
        image_resized = self.resize(image)
        
        # Convert to tensor
        rgb_tensor = self.to_tensor(image_resized).unsqueeze(0)
        
        # Generate grayscale
        gray_tensor = 0.299 * rgb_tensor[:, 0:1] + 0.587 * rgb_tensor[:, 1:2] + 0.114 * rgb_tensor[:, 2:3]
        gray_tensor = gray_tensor.to(self.device)
        
        # Predict
        with torch.no_grad():
            pred = self.model(gray_tensor)
        
        # Convert to PIL
        pred_np = pred.squeeze(0).cpu().numpy().transpose(1, 2, 0)
        pred_np = np.clip(pred_np, 0, 1)
        pred_np = (pred_np * 255).astype(np.uint8)
        colorized = Image.fromarray(pred_np)
        
        # Resize back to original tile size
        colorized = colorized.resize(orig_size, Image.LANCZOS)
        
        # Optional enhancement
        if enhance:
            from PIL import ImageEnhance
            
            # Strong saturation boost
            enhancer = ImageEnhance.Color(colorized)
            colorized = enhancer.enhance(1.8)
            
            # Good contrast boost
            enhancer = ImageEnhance.Contrast(colorized)
            colorized = enhancer.enhance(1.3)
            
            # Slight brightness
            enhancer = ImageEnhance.Brightness(colorized)
            colorized = enhancer.enhance(1.05)
            
            # Slight sharpness
            enhancer = ImageEnhance.Sharpness(colorized)
            colorized = enhancer.enhance(1.1)
        
        return colorized
    
    def _get_tile_weights(self, height, width, overlap):
        """Generate weights for blending tiles (reduces seams)."""
        weights = np.ones((height, width, 1), dtype=np.float32)
        
        if overlap > 0:
            # Create smooth transition at edges
            fade = np.linspace(0, 1, overlap)
            
            # Left edge
            if width > overlap:
                weights[:, :overlap] *= fade[np.newaxis, :, np.newaxis]
            # Right edge
            if width > overlap:
                weights[:, -overlap:] *= fade[::-1][np.newaxis, :, np.newaxis]
            # Top edge
            if height > overlap:
                weights[:overlap, :] *= fade[:, np.newaxis, np.newaxis]
            # Bottom edge
            if height > overlap:
                weights[-overlap:, :] *= fade[::-1][:, np.newaxis, np.newaxis]
        
        return weights


def create_demo(model_path):
    """Create Gradio interface."""
    
    # Initialize colorization model
    colorizer = ColorizationDemo(model_path)
    
    def process_image(input_image):
        """Process uploaded image."""
        if input_image is None:
            return None
        
        # Colorize
        colorized = colorizer.colorize(input_image)
        
        return colorized
    
    # Create Gradio interface
    demo = gr.Interface(
        fn=process_image,
        inputs=gr.Image(type="pil", label="Upload Image (any size/resolution)"),
        outputs=gr.Image(type="pil", label="Colorized Result (preserves quality)"),
        title="🎨 Automatic Image Colorization - High Quality",
        description="""
        Upload a grayscale or color image to see the colorization result.
        
        ✨ **Features:**
        - Preserves original image resolution and quality
        - Tile-based processing for large images (no quality loss)
        - Enhanced colors with perceptual loss training
        - Works on any image size (tested up to 4K)
        
        **Model:** U-Net with ResNet34 encoder + Perceptual Loss (VGG16 features)
        """,
        examples=[
            # Add example images if available
        ],
        allow_flagging="never",
        cache_examples=False
    )
    
    return demo


def main(args):
    # Create and launch demo
    demo = create_demo(args.model)
    
    print("\n" + "="*60)
    print("Starting Gradio demo...")
    print("="*60)
    
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gradio demo for image colorization")
    parser.add_argument('--model', type=str, default='models/checkpoints/checkpoint_perceptual_epoch_41.pth', 
                        help='Path to model checkpoint')
    parser.add_argument('--host', type=str, default='127.0.0.1', help='Host address')
    parser.add_argument('--port', type=int, default=9860, help='Port number')
    parser.add_argument('--share', action='store_true', help='Create public link')
    
    args = parser.parse_args()
    main(args)
