# Quick Start Guide

Get up and running with Image Colorization in 5 minutes!

## Prerequisites

- Python 3.8+
- GPU with 6GB+ VRAM (recommended)
- 10GB+ disk space

## Installation (3 steps)

### 1. Clone and Setup

```bash
git clone https://github.com/yourusername/image-colorization.git
cd image-colorization
chmod +x setup.sh
./setup.sh
```

The setup script will:
- Create a virtual environment
- Install all dependencies
- Verify your installation
- Create necessary directories

### 2. Prepare Dataset

Option A: Use your own images
```bash
# Copy your RGB images to:
cp /path/to/your/images/* data/train/
cp /path/to/validation/images/* data/val/
```

Option B: Download a sample dataset
```bash
# Example: Download Places365 subset
# (Add download instructions for your preferred dataset)
```

### 3. Train!

```bash
# Activate environment
source venv/bin/activate

# Start training
python src/train.py --train_dir data/train --val_dir data/val --epochs 30
```

## What Happens During Training?

1. **Epochs 1-2**: Model learns basic color patterns (encoder frozen)
2. **Epochs 3+**: Full model training with fine-tuning
3. **Output**:
   - Checkpoints saved to `models/checkpoints/`
   - Best model saved as `best.pth`
   - Sample images saved to `results/`

## View Results

### During Training
Watch the `results/` folder for sample colorizations updated each epoch:
```bash
ls -lt results/
```

### After Training
Launch the interactive demo:
```bash
python src/demo_gradio.py --model models/checkpoints/best.pth
```

Then open http://localhost:9860 in your browser!

## Typical Training Times

| GPU | Batch Size | Time per Epoch | 30 Epochs |
|-----|------------|----------------|-----------|
| RTX 3090 | 16 | 2 min | ~1 hour |
| RTX 3060 | 8 | 5 min | ~2.5 hours |
| AMD RX 6900 XT | 8 | 3 min | ~1.5 hours |

## Troubleshooting

**Out of Memory?**
```bash
python src/train.py --train_dir data/train --val_dir data/val --batch 4
```

**Training too slow?**
- Use SSD for dataset storage
- Increase `--workers` parameter
- Reduce image size with `--size 128`

**Need help?**
- Check the full [README.md](README.md)
- Open an issue on GitHub
- Read [CONTRIBUTING.md](CONTRIBUTING.md)

## Next Steps

1. **Evaluate**: Test your model quantitatively
   ```bash
   python src/eval.py --model models/checkpoints/best.pth --val_dir data/val
   ```

2. **Fine-tune**: Apply perceptual loss for better quality
   ```bash
   python src/train_perceptual.py \
       --train_dir data/train \
       --val_dir data/val \
       --resume models/checkpoints/best.pth \
       --epochs 10
   ```

3. **Share**: Upload your colorized images and results!

## Tips for Best Results

✅ **Do:**
- Use 5000+ diverse training images
- Train for 30+ epochs
- Monitor validation loss
- Use GPU with 8GB+ VRAM

❌ **Don't:**
- Use only similar images (e.g., all landscapes)
- Stop training too early
- Ignore validation loss increases (overfitting)
- Skip the perceptual loss fine-tuning

Happy Colorizing! 🎨
