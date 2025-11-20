# Contributing to Image Colorization

Thank you for your interest in contributing! This document provides guidelines for contributing to the project.

## How to Contribute

### Reporting Bugs

If you find a bug, please create an issue with:
- Clear description of the problem
- Steps to reproduce
- Expected vs actual behavior
- System information (OS, GPU, PyTorch version)
- Error messages/logs if applicable

### Suggesting Enhancements

For feature requests or enhancements:
- Explain the use case
- Describe the proposed solution
- Consider alternative approaches
- Note any potential drawbacks

### Pull Requests

1. **Fork the repository**
2. **Create a feature branch**: `git checkout -b feature/your-feature-name`
3. **Make your changes**
4. **Test thoroughly**
5. **Commit with clear messages**: `git commit -m "Add feature: description"`
6. **Push to your fork**: `git push origin feature/your-feature-name`
7. **Create a Pull Request**

### Code Style

- Follow PEP 8 guidelines
- Use meaningful variable names
- Add docstrings to functions and classes
- Comment complex logic
- Keep functions focused and modular

### Testing

Before submitting a PR:
- Test training on a small dataset
- Verify evaluation metrics work
- Check demo functionality
- Ensure no new warnings/errors

## Development Setup

```bash
# Clone your fork
git clone https://github.com/yourusername/image-colorization.git
cd image-colorization

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Install development dependencies (optional)
pip install pytest black flake8
```

## Areas for Contribution

### High Priority
- [ ] Additional loss functions
- [ ] Learning rate schedulers
- [ ] More augmentation options
- [ ] Multi-GPU training support
- [ ] Tensorboard/WandB integration

### Medium Priority
- [ ] Video colorization support
- [ ] Different backbone networks (ResNet50, EfficientNet)
- [ ] Model quantization for deployment
- [ ] ONNX export support
- [ ] Docker containerization

### Documentation
- [ ] Tutorial notebooks
- [ ] API documentation
- [ ] More code examples
- [ ] Troubleshooting guide expansion

## Questions?

Feel free to:
- Open an issue for discussion
- Ask in pull request comments
- Contact maintainers directly

## Code of Conduct

- Be respectful and constructive
- Welcome newcomers
- Focus on the technical merit
- Help others learn and grow

Thank you for contributing! 🎉
